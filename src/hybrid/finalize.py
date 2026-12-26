"""Combine validation runs or evaluate a frozen ensemble on the test split once."""

import argparse
import hashlib
import json
import platform
import shutil
import statistics
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import sklearn
import torch

from .checkpoint import _max_diff, load_checkpoint, predict_logits, tf32_mode
from .data import DeviceTable, validate_schema
from .metrics import evaluate, ranking_metrics
from .train import (
    ROOT, _aggregate, _git_commit, _labels, _validation_report, _write_json, comparison,
)


INPUT_FIELDS = ("schema_sha256", "numeric_columns")
TEST_FILES = ("test_predictions.npz", "test_evaluation.json")
REPLAY_TOL = 1e-3


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _require_new(path: Path) -> Path:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Already exists: {path}")
    return path


@contextmanager
def _stage(path: Path):
    with ExitStack() as cleanup:
        for parent in reversed(path.parents):
            if not parent.exists():
                parent.mkdir()
                cleanup.callback(parent.rmdir)
        path.mkdir()  # Exclusive, inheriting the parent ACL on Windows.
        cleanup.callback(shutil.rmtree, path)
        yield path
        if not path.exists():  # The entire combined run was renamed successfully.
            cleanup.pop_all()


def _validation_only(fields):
    # JSON object_hook visits every nested report, including aggregate metrics.
    if any(k == "test" or k.startswith("test_") for k in fields):
        raise ValueError("Run already contains test results")
    return fields


def _read_run(run: Path, *, allow_final_refit: bool = False) -> tuple[dict, dict]:
    for name in TEST_FILES:
        _require_new(run / name)
    config = json.loads((run / "config.json").read_bytes())
    if "refit" in config:
        if not allow_final_refit:
            raise ValueError(f"{run.name}: cannot combine or use a refit as a reference")
        if not isinstance(config["refit"], dict) or config["refit"].get("final") is not True:
            raise ValueError(f"{run.name}: only a final refit can be tested")
    args = config["arguments"]
    if args["evaluate_test"] is not False:
        raise ValueError(f"{run.name}: evaluate_test must be false")
    report = json.loads((run / "comparison.json").read_bytes(), object_hook=_validation_only)
    seeds = args["seeds"]
    if (not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)
            or set(map(str, seeds)) != report["seeds"].keys()):
        raise ValueError(f"{run.name}: duplicate or inconsistent seeds")
    paths = [f"checkpoints/seed_{s}.pt" for s in seeds]
    if not report.get("ensemble") or report["ensemble"].get("member_checkpoints") != paths:
        raise ValueError(f"{run.name}: missing or inconsistent ensemble members")
    for seed in seeds:
        result = report["seeds"][str(seed)]
        if (result["seed"] != seed or result["status"] != "success"
                or result["parity"]["passed"] is not True):
            raise ValueError(f"{run.name}: seed {seed} failed status or parity check")
        metrics = run / f"seed_{seed}/metrics.json"
        if metrics.is_file():
            local = json.loads(metrics.read_bytes(), object_hook=_validation_only)
            _agree(result, local, ("seed", "status", "parity"))
    return config, report


def _saved_logits(run: Path, seed: int, rows: np.ndarray, *, final: bool = False) -> np.ndarray:
    prefix = "insample" if final else "val"
    with np.load(run / f"seed_{seed}/predictions.npz", allow_pickle=False) as saved:
        _validation_only(saved.files)
        if not np.array_equal(saved[f"{prefix}_rows"], rows):
            raise ValueError(f"Seed {seed}: {prefix}_rows disagree with validation range")
        logits = saved[f"{prefix}_logits"]  # [N_val]
        if logits.shape != rows.shape or not np.isfinite(logits).all():
            raise ValueError(f"Seed {seed}: expected finite {prefix}_logits of shape [N_val]")
        return logits


def _agree(first: dict, other: dict, fields) -> None:
    for key in fields:
        if key not in first or key not in other or first[key] != other[key]:
            raise ValueError(f"Missing or inconsistent {key}")


def combine(run_dirs: list[Path], out_dir: Path, data_dir: Path) -> None:
    out_dir = _require_new(out_dir).resolve()
    runs = [p.resolve() for p in run_dirs]
    if len(runs) < 2 or len(set(runs)) != len(runs):
        raise ValueError("Expected at least two distinct runs")
    if any(out_dir.is_relative_to(p) for p in [*runs, data_dir.resolve()]):
        raise ValueError("Output cannot be inside a source run or the data directory")
    sources = {run: _read_run(run) for run in runs}
    config = sources[runs[0]][0]
    for other, _ in sources.values():
        _agree(config, other, (*INPUT_FIELDS, "model_config", "versions", "gpu_name", "git_commit"))
        a, b = config["arguments"], other["arguments"]
        _agree(a, b, (a.keys() | b.keys()) - {"seeds", "run_name", "out_dir"})

    raw = (data_dir / "feature_schema.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["schema_sha256"]:
        raise ValueError("feature_schema.json disagrees with schema_sha256")
    schema = json.loads(raw)
    validate_schema(schema)
    start, stop = schema["splits"]["val"]
    rows = np.arange(start, stop)  # [N_val]
    labels = np.load(data_dir / "y.npy", mmap_mode="r", allow_pickle=False)[start:stop]  # [N_val]
    results, logits, origins = {}, {}, []
    for run, (_, report) in sources.items():
        for key, result in report["seeds"].items():
            if key in results:
                raise ValueError(f"Duplicate seed {key}")
            logits[key] = _saved_logits(run, result["seed"], rows)
            score = ranking_metrics(logits[key], labels)["pr_auc"]
            if not np.isclose(score, result["validation"]["pr_auc"], atol=1e-9, rtol=0):
                raise ValueError(f"Seed {key}: val_logits disagree with validation.pr_auc")
            results[key] = result

    results = {k: results[k] for k in sorted(results, key=int)}
    average = np.mean([logits[k] for k in results], axis=0)  # [S, N_val] -> [N_val]
    ensemble = _validation_report(average, labels)
    ensemble["member_checkpoints"] = [f"checkpoints/seed_{k}.pt" for k in results]
    with _stage(out_dir.with_name(f".{out_dir.name}-{uuid4().hex}")) as stage:
        (stage / "checkpoints").mkdir()
        for run, (other, report) in sources.items():
            hashes = {}
            seeds = other["arguments"]["seeds"]
            for seed, path in zip(seeds, report["ensemble"]["member_checkpoints"], strict=True):
                hashes[path] = _sha256(run / path)
                shutil.copy2(run / path, stage / path)
                if _sha256(stage / path) != hashes[path]:
                    raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
                shutil.copytree(run / f"seed_{seed}", stage / f"seed_{seed}")
            origins.append({"run": run.name, "seeds": seeds, "member_checkpoint_sha256": hashes})
        config["arguments"].update(seeds=list(map(int, results)), run_name=out_dir.name,
                                   out_dir=str(out_dir.parent))
        _write_json(stage / "config.json", {**config, "combined_from": origins})
        _write_json(stage / "comparison.json", {**comparison(results), "ensemble": ensemble})
        stage.rename(_require_new(out_dir))


def _rule(report: dict) -> tuple[float, tuple[float, float]]:
    threshold, platt = report["threshold"]["logit"], report["platt"]
    pair = platt["slope"], platt["intercept"]
    if not np.isfinite((threshold, *pair)).all() or pair[0] <= 0:
        raise ValueError("Invalid frozen threshold or Platt calibration")
    return threshold, pair


@torch.no_grad()
def score_test(run_dir: Path, data_dir: Path, confirm_test_split: bool, device: str,
               batch_size: int | None) -> dict:
    if not confirm_test_split:
        raise ValueError("Test evaluation requires --confirm-test-split")
    run_dir = run_dir.resolve()
    config, report = _read_run(run_dir, allow_final_refit=True)
    args, ensemble = config["arguments"], report["ensemble"]
    size = args["batch_size"] if batch_size is None else batch_size
    if size < 1:
        raise ValueError("Expected a positive --batch-size")
    target = torch.device(device)
    table = DeviceTable.load(data_dir, target, args["sequence_key"], tuple(args["drop_groups"]))
    _agree(config, {"schema_sha256": table.schema_sha256,
                    "numeric_columns": list(table.numeric_columns)}, INPUT_FIELDS)
    seeds = args["seeds"]
    ensemble_rule = _rule(ensemble)
    val_rows = table.split_rows("val")  # [N_val]
    final = "refit" in config
    saved = [_saved_logits(run_dir, s, val_rows.numpy(), final=final) for s in seeds]  # [S, N_val]
    members, replay, hashes = {}, [], {}
    with tf32_mode(target, enabled=True):
        for seed, path in zip(map(str, seeds), ensemble["member_checkpoints"], strict=True):
            hashes[path] = _sha256(run_dir / path)
            model, meta = load_checkpoint(run_dir / path, target)
            _agree(config, meta, INPUT_FIELDS)
            _agree(args, meta, ("sequence_key", "drop_groups"))
            _agree(report["seeds"][seed], meta, ("seed", "threshold", "platt"))
            members[seed] = model.eval(), _rule(meta)
            replay.append(predict_logits(model, table, val_rows, size))  # [N_val]
        if final:
            # Averaging can hide a corrupted in-sample prediction from one member.
            for seed, actual, expected in zip(seeds, replay, saved, strict=True):
                member_diff = _max_diff(actual, expected)  # [N_val]
                if member_diff is None or member_diff > REPLAY_TOL:
                    raise ValueError(f"Seed {seed}: in-sample replay failed (diff {member_diff})")
        diff = _max_diff(np.mean(replay, axis=0), np.mean(saved, axis=0))  # [S, N_val] -> [N_val]
        if diff is None or diff > REPLAY_TOL:
            raise ValueError(f"Validation ensemble replay failed (max logit difference {diff})")
        for origin in config.get("combined_from", []):
            if not origin["member_checkpoint_sha256"].items() <= hashes.items():
                raise ValueError(f"Checkpoint SHA-256 mismatch for {origin['run']}")

    # Reserve the run and recheck both paths in case another scorer finished during replay.
    with _stage(run_dir / ".test_evaluation.tmp") as stage, tf32_mode(target, enabled=True):
        predictions, evaluation = (_require_new(run_dir / name) for name in TEST_FILES)
        rows, labels = table.split_rows("test"), _labels(table, "test")  # [N_test]
        scores, metrics = [], {}
        for seed, (model, rule) in members.items():
            values = predict_logits(model, table, rows, size)  # [N_test]
            metrics[seed] = evaluate(values, labels, *rule)
            scores.append(values)
        logits = np.stack(scores, dtype=np.float32)  # [S, N_test]
        per_seed = list(metrics.values())
        stdev = statistics.stdev if len(per_seed) > 1 else lambda _: None
        result = {
            "run": run_dir.name, "git_commit": _git_commit(), "device": str(target),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                         "numpy": np.__version__, "sklearn": sklearn.__version__,
                         "cuda": torch.version.cuda},
            "member_checkpoint_sha256": hashes, "validation_max_logit_diff": diff,
            "seeds": metrics, "mean": _aggregate(per_seed, statistics.fmean),
            "std": _aggregate(per_seed, stdev),
            "ensemble": evaluate(logits.mean(axis=0), labels, *ensemble_rule),  # [N_test]
            "threshold": ensemble["threshold"], "platt": ensemble["platt"],
        }
        np.savez(stage / predictions.name, test_rows=rows.numpy(), seeds=seeds, test_logits=logits)
        _write_json(stage / evaluation.name, result)
        (stage / predictions.name).rename(_require_new(predictions))
        try:
            (stage / evaluation.name).rename(_require_new(evaluation))
        except BaseException:
            predictions.unlink()
            raise
    return result["ensemble"]


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"{self.prog}: {' '.join(message.splitlines())}\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    merge = commands.add_parser("combine")
    merge.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    merge.add_argument("--out-dir", type=Path, required=True)
    test = commands.add_parser("test", allow_abbrev=False)
    test.add_argument("--run-dir", type=Path, required=True)
    test.add_argument("--confirm-test-split", action="store_true")
    test.add_argument("--device", default="cuda")
    test.add_argument("--batch-size", type=int)
    for sub in (merge, test):
        sub.add_argument("--data-dir", type=Path, default=ROOT / "artifacts" / "v3")
    args = vars(parser.parse_args(argv))
    try:
        if args.pop("command") == "combine":
            combine(**args)
        else:
            print(json.dumps(score_test(**args), allow_nan=False))
    except KeyError as error:
        parser.error(f"Missing field {error}")
    except Exception as error:
        parser.error(str(error) or type(error).__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
