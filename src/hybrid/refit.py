"""Refit a cosine run for fixed epochs, with a validation holdout or locked final rules."""

import argparse
import json
import logging
import math
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import nn

from .checkpoint import _input_metadata, predict_logits, reload_parity, save_checkpoint, tf32_mode
from .data import DeviceTable
from .finalize import _read_run, _rule, _saved_logits, _sha256
from .metrics import evaluate, fit_platt, tune_threshold
from .model import ModelConfig, build_model
from .train import (
    ROOT, _aggregate, _git_commit, _labels, _seed_log, _write_json, build_optimizer,
    compute_pos_weight, cosine_lr_factor, train_epoch,
)


def _destination(cli: argparse.Namespace) -> Path:
    if cli.run_name in ("", ".", "..") or Path(cli.run_name).name != cli.run_name:
        raise ValueError("--run-name must be one directory name")
    run = cli.out_dir / cli.run_name
    if run.exists() or run.is_symlink():
        raise FileExistsError(f"Run folder already exists: {run}")
    protected = (
        ROOT / "Member_03_Preprocessing/artifacts", ROOT / "Member_04_Sequence_Engineering/artifacts",
        ROOT / "artifacts/v2", ROOT / "artifacts/v3", cli.data_dir, cli.reference_run,
    )
    run = run.resolve()
    if any(run.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Cannot write inside a protected folder or the reference run")
    return run


def _freeze(logits: np.ndarray, labels: np.ndarray, locked: dict | None) -> dict:
    """Fit on [R] out-of-sample reference scores, or verify and retain the stored rule."""
    threshold = tune_threshold(logits, labels)
    slope, intercept = fit_platt(logits, labels)
    fitted = {
        "threshold": {"logit": threshold, "raw_probability": float(expit(threshold)),
                      "calibrated_probability": float(expit(slope * threshold + intercept))},
        "platt": {"slope": slope, "intercept": intercept},
    }
    if locked is None:
        return fitted
    _rule(locked)  # Require finite parameters and a positive slope before any training.
    for name, fields in fitted.items():
        if locked[name].keys() != fields.keys() or any(
            not math.isclose(locked[name][key], value, rel_tol=0, abs_tol=1e-9)
            for key, value in fields.items()
        ):
            raise ValueError(f"Reference {name} disagrees with full validation logits")
    return {name: locked[name] for name in fitted}


def _refit_seed(
    seed: int, args: argparse.Namespace, table: DeviceTable, config: ModelConfig,
    folder: Path, log: logging.Logger, meta: dict, rule: dict, *, final: bool,
) -> tuple[dict, np.ndarray, np.ndarray | None]:
    """Return the report, [H] or [N_val] logits and, only for experiments, [H] labels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = build_model(config).to(table.device)
    weight = compute_pos_weight(table, args.pos_weight_mode)
    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(weight, device=table.device, dtype=torch.float32)
    )
    steps = math.ceil(table.schema["splits"]["train"][1] / args.batch_size)

    def rate(step: int) -> float:
        return args.lr * cosine_lr_factor((epoch - 1) * steps + step, steps, args.epochs)

    with (folder / "history.jsonl").open("x", encoding="utf-8") as history:
        for epoch in range(1, meta["stop_epoch"] + 1):
            start = time.perf_counter()
            loss = train_epoch(model, table, optimizer, criterion, generator, args.batch_size,
                               args.precision, rate)
            line = json.dumps({
                "epoch": epoch, "train_loss": loss, "lr": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - start,
            }, allow_nan=False)
            print(line, file=history, flush=True)
            log.info(line)
    rows = table.split_rows("val")  # [H] or [N_val] for numerical replay only
    with torch.no_grad():
        logits = predict_logits(model.eval(), table, rows, args.batch_size)  # [H] or [N_val]
    decision = _rule(rule)
    result = {"seed": seed, "stop_epoch": meta["stop_epoch"]}
    if final:
        labels = None
        result.update(**rule, final_train_loss=loss)
    else:
        labels = _labels(table, "val")  # [H]
        result.update(holdout=evaluate(logits, labels, *decision), **rule,
                      pos_weight=weight, pos_weight_mode=args.pos_weight_mode)
    checkpoint = folder.parent / "checkpoints" / f"seed_{seed}.pt"
    save_checkpoint(checkpoint, model, {**result, **meta})
    result["parity"] = reload_parity(checkpoint, model, table, *decision, args.batch_size,
                                     validation_logits=logits)
    with (folder / "predictions.npz").open("xb") as stream:
        if final:
            np.savez(stream, insample_rows=rows.numpy(), insample_logits=logits)
        else:
            np.savez(stream, holdout_rows=rows.numpy(), holdout_logits=logits)
    if result["parity"]["passed"]:
        result["status"] = "success"
    else:
        result.update(status="failed", error="Checkpoint reload parity failed")
        log.error(result["error"])
    return result, logits, labels


def _summary(results: dict, reference: dict) -> dict:
    # Never select a best seed from holdout performance.
    scores = [r["holdout"] for r in results.values() if r["status"] == "success"]
    report = {"seeds": results, "mean": {}, "std": {}, "reference": {"seeds": reference}}
    if scores:
        report["mean"]["holdout"] = _aggregate(scores, statistics.fmean)
        stdev = statistics.stdev if len(scores) > 1 else lambda _: None
        report["std"]["holdout"] = _aggregate(scores, stdev)
    return report


def _run(cli: argparse.Namespace) -> int:
    run = _destination(cli)
    source, prior = _read_run(cli.reference_run)
    args = argparse.Namespace(**source["arguments"])
    seeds = cli.seeds or args.seeds
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(args.seeds):
        raise ValueError("--seeds must be a unique subset of the reference seeds")
    if args.schedule != "cosine":
        raise ValueError("The reference schedule must be cosine")
    if not 1 <= cli.stop_epoch <= args.epochs:
        raise ValueError(f"--stop-epoch must be between 1 and {args.epochs}")
    device = torch.device(cli.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("--device must be cpu or cuda")
    if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
        raise ValueError("Requested CUDA device is unavailable")
    original = DeviceTable.load(cli.data_dir, device, args.sequence_key, tuple(args.drop_groups))
    if source["schema_sha256"] != original.schema_sha256:
        raise ValueError("Reference schema_sha256 disagrees with the data")
    if source["numeric_columns"] != list(original.numeric_columns):
        raise ValueError("Reference numeric_columns disagree with the data")
    # JSON stores the model's tuple fields (including PLR indices) as lists.
    config = ModelConfig(**{k: tuple(v) if isinstance(v, list) else v
                            for k, v in source["model_config"].items()})
    splits = original.schema["splits"]
    start, stop = splits["val"]
    cut = cli.train_stop
    if not start < cut <= stop:
        raise ValueError("--train-stop must be inside validation or at its end")
    if original.transaction_dt[cut - 1] == original.transaction_dt[cut]:
        raise ValueError("--train-stop splits tied timestamps")
    final = cut == stop
    if final:
        if len(seeds) != len(args.seeds):
            raise ValueError("A final refit requires all reference seeds")
        seeds = args.seeds  # Preserve the reference's floating-point averaging order.
    bounds = {**splits, "train": [0, cut], "val": splits["val"] if final else [cut, stop]}
    table = replace(original, schema={**original.schema, "splits": bounds})

    rows = original.split_rows("val").numpy()  # [N_val]
    saved = {s: _saved_logits(cli.reference_run, s, rows) for s in seeds}  # [N_val] each
    rule_y = table.y[start:cut].cpu().numpy()  # [R], all validation rows in final mode
    rules = {s: _freeze(saved[s][:len(rule_y)], rule_y, prior["seeds"][str(s)] if final else None)
             for s in seeds}
    average = np.mean(list(saved.values()), axis=0)  # [S, N_val] -> [N_val]
    ensemble_rule = _freeze(average[:len(rule_y)], rule_y, prior["ensemble"] if final else None)
    paths = {s: f"checkpoints/seed_{s}.pt" for s in seeds}
    refit = {
        "reference_run": str(cli.reference_run.resolve()), "seeds": seeds,
        "reference_checkpoint_sha256": {p: _sha256(cli.reference_run / p) for p in paths.values()},
        "final": final, "train_rows": bounds["train"],
        "holdout_rows": None if final else bounds["val"], "rule_rows": [start, cut],
        "stop_epoch": cli.stop_epoch, "schedule_epochs": args.epochs,
        "git_commit": _git_commit(), "device": str(device), "data_dir": str(cli.data_dir.resolve()),
    }
    if final and "combined_from" in source:
        # The source hashes belong to the reference checkpoints.
        refit["reference_combined_from"] = source.pop("combined_from")
    meta = {
        "feature_schema": original.schema, "schema_sha256": original.schema_sha256,
        "sequence_key": table.sequence_key, "drop_groups": list(table.drop_groups),
        "git_commit": refit["git_commit"], "stop_epoch": cli.stop_epoch,
    }
    _input_metadata(meta, config)  # Check model dimensions against the original v3 schema.
    run.mkdir(parents=True)
    (run / "checkpoints").mkdir()
    _write_json(run / "config.json", {**source, "refit": refit})
    results, reference, predictions = {}, {}, {}
    with tf32_mode(device, enabled=True):
        for seed in seeds:
            folder = run / f"seed_{seed}"
            folder.mkdir()
            started = time.perf_counter()
            with _seed_log(folder / "train.log") as log:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                try:
                    result, logits, labels = _refit_seed(
                        seed, args, table, config, folder, log, meta, rules[seed], final=final
                    )
                    if not final:
                        reference[str(seed)] = evaluate(
                            saved[seed][len(rule_y):], labels, *_rule(rules[seed])
                        )
                        if result["status"] == "success":
                            predictions[seed] = logits
                except Exception as error:
                    log.exception("Seed %d failed", seed)
                    result = {"seed": seed, "status": "failed", "error": str(error)}
                result["seconds"] = time.perf_counter() - started
                result["peak_gpu_memory_bytes"] = (
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                )
                results[str(seed)] = result
                _write_json(folder / "metrics.json", result)
                report = {"seeds": results} if final else _summary(results, reference)
                _write_json(run / "comparison.json", report)

    if any(result["status"] != "success" for result in results.values()):
        return 1
    if final:
        report["ensemble"] = ensemble_rule
    else:
        mean = np.mean(list(predictions.values()), axis=0)  # [S, H] -> [H]
        decision = _rule(ensemble_rule)
        report["ensemble"] = {"holdout": evaluate(mean, labels, *decision), **ensemble_rule}
        report["reference"]["ensemble"] = evaluate(average[len(rule_y):], labels, *decision)
    report["ensemble"]["member_checkpoints"] = list(paths.values())
    _write_json(run / "comparison.json", report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--train-stop", type=int, required=True)
    parser.add_argument("--stop-epoch", type=int, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "artifacts/v3")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device", default="cuda")
    try:
        return _run(parser.parse_args(argv))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
