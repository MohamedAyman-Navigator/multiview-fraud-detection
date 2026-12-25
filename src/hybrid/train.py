"""Train v3 fraud classifiers, selecting and calibrating only on validation logits."""

import argparse
import json
import logging
import math
import platform
import random
import statistics
import subprocess
import sys
import time
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch import nn

from .checkpoint import (
    cpu_state, load_checkpoint, predict_logits, reload_parity, save_checkpoint, tf32_mode,
)
from .data import SEQUENCE_KEYS, DeviceTable, iter_batches
from .metrics import evaluate, fit_platt, log_loss, ranking_metrics, tune_threshold
from .model import FraudModel, ModelConfig, build_model


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class EarlyStopping:
    """Track strict improvements in validation average precision."""

    patience: int = 8
    best_score: float = -math.inf
    best_epoch: int = 0
    bad_epochs: int = 0

    def step(self, score: float, epoch: int) -> bool:
        if not math.isfinite(score):
            raise ValueError("Non-finite validation PR-AUC")
        if score > self.best_score:
            self.best_score, self.best_epoch, self.bad_epochs = score, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def halve_lr(self) -> bool:
        return self.bad_epochs > 0 and self.bad_epochs % 2 == 0

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def _labels(table: DeviceTable, split: str) -> np.ndarray:
    """Copy only the requested contiguous [N_split] labels to CPU."""
    start, stop = table.schema["splits"][split]
    return table.y[start:stop].cpu().numpy()


def compute_pos_weight(table: DeviceTable, mode: str) -> float:
    labels = _labels(table, "train")  # [N_train]
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Training labels must contain both classes, 0 and 1")
    positives = int(labels.sum())
    ratio = (len(labels) - positives) / positives
    return {"full": ratio, "sqrt": math.sqrt(ratio), "none": 1.0}[mode]


def build_optimizer(
    model: FraudModel, lr: float = 1e-3, weight_decay: float = 2e-2
) -> torch.optim.AdamW:
    """Decay only the dense and recurrent weight matrices."""
    decay_ids = {
        id(param)
        for layer in model.modules() if isinstance(layer, (nn.Linear, nn.LSTM))
        for param in layer.parameters(recurse=False) if param.ndim == 2
    }
    decay, exempt = [], []
    for param in model.parameters():
        (decay if id(param) in decay_ids else exempt).append(param)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": exempt, "weight_decay": 0.0},
    ], lr=lr)


def cosine_lr_factor(step: int, steps_per_epoch: int, epochs: int) -> float:
    """One-based update number. Warm up to base LR, then reach 1% on the final step."""
    if steps_per_epoch < 1 or not 0 <= step <= steps_per_epoch * epochs or epochs < 1:
        raise ValueError("Invalid cosine schedule step or duration")
    if step <= steps_per_epoch:
        return step / steps_per_epoch  # A single-epoch smoke run consists of warmup only.
    progress = (step - steps_per_epoch) / (steps_per_epoch * (epochs - 1))
    return 0.01 + 0.495 * (1 + math.cos(math.pi * progress))


def member_loss(
    logits: torch.Tensor, y: torch.Tensor, criterion: nn.BCEWithLogitsLoss,
) -> torch.Tensor:
    """Mean binary loss over samples and members, including the single-member case."""
    assert logits.ndim == 2 and y.shape == (logits.size(0),), "Expected [B, k] and [B]"
    targets = y[:, None].expand(logits.size(0), logits.size(1))  # [B, k]
    assert logits.shape == targets.shape, "Expected matching member logits and targets [B, k]"
    return criterion(logits.float(), targets)  # scalar float32


def train_epoch(
    model: FraudModel, table: DeviceTable, optimizer: torch.optim.Optimizer,
    criterion: nn.BCEWithLogitsLoss, generator: torch.Generator, batch_size: int,
    precision: str, lr_for_step: Callable[[int], float] | None = None,
) -> float:
    model.train()
    rows = table.split_rows("train")  # [N_train] CPU
    total = torch.zeros((), device=table.device, dtype=torch.float32)
    for step, indices in enumerate(iter_batches(rows, batch_size, generator), start=1):
        if lr_for_step is not None:
            rate = lr_for_step(step)
            for group in optimizer.param_groups:
                group["lr"] = rate
        batch = table.batch(indices)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=table.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
        ):
            logits = model.forward_members(
                batch.x_num, batch.x_cat, batch.gaps, batch.ages, batch.lengths
            )  # [B, k]
        loss = member_loss(logits, batch.y, criterion)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total.add_(loss.detach(), alpha=len(indices))

    # A NaN or infinity propagates through the sum. Synchronize once per epoch.
    mean_loss = float(total / len(rows))
    if not math.isfinite(mean_loss):
        raise FloatingPointError("Non-finite training loss")
    return mean_loss


def _fit(
    model: FraudModel, table: DeviceTable, args: argparse.Namespace, pos_weight: float,
    generator: torch.Generator, seed_dir: Path, log: logging.Logger,
) -> tuple[int, np.ndarray]:
    """Restore the best CPU snapshot and return its epoch and [N_val] logits."""
    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=table.device, dtype=torch.float32)
    )
    stop = EarlyStopping(args.patience)
    val_rows = table.split_rows("val")
    val_y = _labels(table, "val")
    train_start, train_stop = table.schema["splits"]["train"]
    steps_per_epoch = math.ceil((train_stop - train_start) / args.batch_size)

    def cosine_lr(step: int) -> float:
        update = (epoch - 1) * steps_per_epoch + step
        return args.lr * cosine_lr_factor(update, steps_per_epoch, args.epochs)

    with (seed_dir / "history.jsonl").open("x", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            loss = train_epoch(
                model, table, optimizer, criterion, generator, args.batch_size, args.precision,
                cosine_lr if args.schedule == "cosine" else None,
            )
            lr = optimizer.param_groups[0]["lr"]
            logits = predict_logits(model, table, val_rows, args.batch_size)  # [N_val]
            scores = ranking_metrics(logits, val_y)
            if stop.step(scores["pr_auc"], epoch):
                best_state, best_logits = cpu_state(model), logits
            if args.schedule == "plateau" and stop.halve_lr:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
            record = {
                "epoch": epoch, "train_loss": loss, "val_pr_auc": scores["pr_auc"],
                "val_log_loss": log_loss(logits, val_y),
                "val_roc_auc": scores["roc_auc"], "lr": lr, "seconds": time.perf_counter() - start,
            }
            line = json.dumps(record, allow_nan=False)
            print(line, file=history, flush=True)
            log.info(line)
            if stop.should_stop:
                log.info("Early stopping at epoch %d", epoch)
                break
    model.load_state_dict(best_state)
    return stop.best_epoch, best_logits


def _validation_report(val_logits: np.ndarray, val_y: np.ndarray) -> dict:
    """Freeze one threshold and calibration from [N_val] seed or ensemble logits."""
    threshold = tune_threshold(val_logits, val_y)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", RuntimeWarning)
        platt = fit_platt(val_logits, val_y)
    validation = evaluate(val_logits, val_y, threshold, platt)
    return {
        "validation": validation, "threshold": validation["threshold"],
        "platt": {"slope": platt[0], "intercept": platt[1]},
        "warnings": [str(item.message) for item in captured],
    }


def train_seed(
    seed: int, args: argparse.Namespace, table: DeviceTable, config: ModelConfig,
    seed_dir: Path, commit: str | None, log: logging.Logger,
) -> tuple[dict, np.ndarray]:
    """Train and check one seed, returning its report and best [N_val] logits."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = build_model(config).to(table.device)
    pos_weight = compute_pos_weight(table, args.pos_weight_mode)
    log.info("Seed %d on %s, pos_weight %.6g", seed, table.device, pos_weight)
    epoch, val_logits = _fit(model, table, args, pos_weight, generator, seed_dir, log)

    result = {
        "seed": seed, "best_epoch": epoch, **_validation_report(val_logits, _labels(table, "val")),
        "pos_weight_mode": args.pos_weight_mode, "pos_weight": pos_weight,
    }
    for message in result["warnings"]:
        log.warning(message)
    validation = result["validation"]
    threshold = result["threshold"]["logit"]
    platt = (result["platt"]["slope"], result["platt"]["intercept"])
    checkpoint = seed_dir.parent / "checkpoints" / f"seed_{seed}.pt"
    save_checkpoint(checkpoint, model, {
        **result, "feature_schema": table.schema, "schema_sha256": table.schema_sha256,
        "git_commit": commit, "sequence_key": table.sequence_key,
        "drop_groups": list(table.drop_groups),
    })
    parity = reload_parity(
        checkpoint, model, table, threshold, platt, args.batch_size, validation_logits=val_logits
    )
    result["parity"] = parity
    log.info("Best epoch %d, validation PR-AUC %.6f, F1 %.6f", epoch,
             validation["pr_auc"], validation["f1"])
    log.info("Reload parity %s", json.dumps(parity, allow_nan=False))
    if not parity["passed"]:
        result.update(status="failed", error="Checkpoint reload parity failed")
        log.error(result["error"])
    else:
        result["status"] = "success"
    return result, val_logits


def _aggregate(metrics: list[dict], reducer) -> dict:
    """Aggregate the same metric keys at each level of the split reports."""
    summary = {}
    for key, value in metrics[0].items():
        values = [m[key] for m in metrics]
        summary[key] = _aggregate(values, reducer) if isinstance(value, dict) else reducer(values)
    return summary


def comparison(results: dict[str, dict]) -> dict:
    successful = [result for result in results.values() if result["status"] == "success"]
    report = {"seeds": results, "best_seed": None, "mean": {}, "std": {}}
    if successful:
        best = max(successful, key=lambda result: result["validation"]["pr_auc"])
        report["best_seed"] = best["seed"]
        for split in ("validation", "test"):
            if split in best:
                metrics = [result[split] for result in successful]
                report["mean"][split] = _aggregate(metrics, statistics.fmean)
                report["std"][split] = _aggregate(
                    metrics, statistics.stdev if len(metrics) > 1 else lambda _: None
                )
    return report


def _write_json(path: Path, value: dict) -> None:
    text = json.dumps(value, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _save_predictions(
    seed_dir: Path, table: DeviceTable, validation: np.ndarray, test: np.ndarray | None = None,
) -> None:
    """Publish aligned [N_split] row numbers and logits once per seed."""
    predictions = {"val_rows": table.split_rows("val").numpy(), "val_logits": validation}
    if test is not None:
        predictions.update(test_rows=table.split_rows("test").numpy(), test_logits=test)
    with (seed_dir / "predictions.npz").open("xb") as stream:
        np.savez(stream, **predictions)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
            text=True, timeout=5,
        ).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@contextmanager
def _seed_log(path: Path):
    logger = logging.Logger(path.stem, level=logging.INFO)
    handlers = (logging.StreamHandler(sys.stdout), logging.FileHandler(path, "x", encoding="utf-8"))
    try:
        for handler in handlers:
            logger.addHandler(handler)
        yield logger
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "artifacts" / "v3")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--run-name", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[13])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--unknown-p", type=float, default=0.02)
    parser.add_argument("--pos-weight-mode", choices=("none", "sqrt", "full"), default="none")
    parser.add_argument("--arch", choices=("resattn", "hybrid"), default="resattn")
    parser.add_argument("--sequence-key", choices=SEQUENCE_KEYS, default="uid")
    parser.add_argument("--drop-groups", nargs="*", default=[],
                        choices=("base", "causal_uid", "causal_broad", "cyclical", "amount"))
    parser.add_argument("--feature-dropout", type=float, default=0.1)
    parser.add_argument("--schedule", choices=("cosine", "plateau"), default="cosine")
    parser.add_argument("--tabm-k", type=int, default=1)
    parser.add_argument("--plr-dim", type=int, default=0)
    parser.add_argument("--plr-frequencies", type=int, default=16)
    parser.add_argument("--plr-sigma", type=float, default=0.1)
    parser.add_argument("--no-time-gaps", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args(argv)
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError):
        parser.error(f"Invalid device {args.device}")
    if device.type not in {"cpu", "cuda"}:
        parser.error("--device must be cpu or cuda")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        parser.error("CUDA was requested but is unavailable")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds are not allowed")
    if any(seed < 0 or seed >= 2 ** 32 for seed in args.seeds):
        parser.error("Seeds must be non-negative 32-bit integers")
    if not 1 <= args.epochs <= 40 or args.patience < 1 or args.batch_size < 1:
        parser.error("Expected 1 to 40 epochs and positive patience and batch size")
    if not 0 < args.lr < math.inf or not 0 <= args.weight_decay < math.inf:
        parser.error("Expected finite positive lr and finite nonnegative weight decay")
    if not 0 <= args.dropout <= 1 or not 0 <= args.unknown_p <= 1:
        parser.error("Dropout probabilities must be in [0, 1]")
    if not 0 <= args.feature_dropout < 1:
        parser.error("--feature-dropout must be in [0, 1)")
    if len(set(args.drop_groups)) != len(args.drop_groups):
        parser.error("Duplicate numeric groups are not allowed")
    if args.tabm_k < 1 or args.plr_dim < 0 or args.plr_frequencies < 1:
        parser.error("Invalid TabM or PLR dimensions")
    if not 0 < args.plr_sigma < math.inf:
        parser.error("--plr-sigma must be positive and finite")
    if args.arch == "hybrid" and (args.tabm_k != 1 or args.plr_dim):
        parser.error("TabM and PLR require --arch resattn")
    if (not args.run_name or args.run_name in {".", ".."}
            or Path(args.run_name).name != args.run_name):
        parser.error("--run-name must be one directory name")
    run_dir = (args.out_dir / args.run_name).resolve()
    if run_dir.is_relative_to((ROOT / "artifacts" / "v2").resolve()):
        parser.error("Refusing to write inside the v2 artifact directory")
    for module in ("Member_03_Preprocessing", "Member_04_Sequence_Engineering"):
        if run_dir.is_relative_to((ROOT / module / "artifacts").resolve()):
            parser.error("Refusing to write inside a v1 artifact directory")
    if run_dir.exists():
        parser.error(f"Run folder already exists: {run_dir}")
    return args


def _evaluate_test(
    run_dir: Path, table: DeviceTable, batch_size: int, results: dict, ensemble: dict,
) -> dict[str, np.ndarray]:
    """Score [N_test] logits only after all choices, including the average, are frozen."""
    rows = table.split_rows("test")
    labels = _labels(table, "test")

    def frozen_metrics(logits: np.ndarray, report: dict) -> dict:
        params = report["platt"]
        return evaluate(logits, labels, report["threshold"]["logit"],
                        (params["slope"], params["intercept"]))

    test_logits = {}
    for seed, relative_path in zip(results, ensemble["member_checkpoints"], strict=True):
        model, saved = load_checkpoint(run_dir / relative_path, table.device)
        logits = predict_logits(model, table, rows, batch_size)  # [N_test]
        results[seed]["test"] = frozen_metrics(logits, saved)
        test_logits[seed] = logits
        _write_json(run_dir / f"seed_{seed}" / "metrics.json", results[seed])
    ensemble["test"] = frozen_metrics(np.mean(list(test_logits.values()), axis=0), ensemble)
    return test_logits


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    device = torch.device(args.device)
    table = DeviceTable.load(args.data_dir, device, args.sequence_key, tuple(args.drop_groups))
    config = ModelConfig(
        n_num=len(table.numeric_columns), cardinalities=table.cardinalities, arch=args.arch,
        dropout=args.dropout, unknown_p=args.unknown_p, use_time_gaps=not args.no_time_gaps,
        feature_dropout=args.feature_dropout, tabm_k=args.tabm_k, plr_dim=args.plr_dim,
        plr_frequencies=args.plr_frequencies, plr_sigma=args.plr_sigma,
        plr_indices=table.plr_indices if args.plr_dim else (),
    )
    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    commit = _git_commit()
    _write_json(run_dir / "config.json", {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model_config": asdict(config), "numeric_columns": list(table.numeric_columns),
        "git_commit": commit,
        "schema_sha256": table.schema_sha256,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "versions": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "numpy": np.__version__, "sklearn": sklearn.__version__,
        },
    })

    results = {}
    val_logits = {}  # one [N_val] array per seed, already averaged over its TabM members
    test_logits = {}
    with tf32_mode(device, enabled=True):
        for seed in args.seeds:
            seed_dir = run_dir / f"seed_{seed}"
            seed_dir.mkdir()
            start = time.perf_counter()
            with _seed_log(seed_dir / "train.log") as log:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                try:
                    result, logits = train_seed(
                        seed, args, table, config, seed_dir, commit, log
                    )
                    # Keep completed validation runs usable if a later seed is interrupted.
                    if not args.evaluate_test:
                        _save_predictions(seed_dir, table, logits)
                    val_logits[str(seed)] = logits
                except Exception as error:
                    log.exception("Seed %d failed", seed)
                    result = {"seed": seed, "status": "failed", "error": str(error)}
                result["seconds"] = time.perf_counter() - start
                result["peak_gpu_memory_bytes"] = (
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                )
                _write_json(seed_dir / "metrics.json", result)
                results[str(seed)] = result
                _write_json(run_dir / "comparison.json", comparison(results))

        success = all(result["status"] == "success" for result in results.values())
        if success:
            average = np.mean(list(val_logits.values()), axis=0)  # [N_val]
            ensemble = {
                **_validation_report(average, _labels(table, "val")),
                "member_checkpoints": [f"checkpoints/seed_{seed}.pt" for seed in results],
            }
            _write_json(run_dir / "comparison.json", {**comparison(results), "ensemble": ensemble})
            if args.evaluate_test:
                test_logits = _evaluate_test(run_dir, table, args.batch_size, results, ensemble)
                _write_json(run_dir / "comparison.json", {**comparison(results), "ensemble": ensemble})

    if args.evaluate_test:
        for seed, logits in val_logits.items():
            _save_predictions(run_dir / f"seed_{seed}", table, logits, test_logits.get(seed))
    return int(not success)


if __name__ == "__main__":
    raise SystemExit(main())
