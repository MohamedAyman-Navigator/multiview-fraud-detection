"""Synthetic CPU checks for validation-only combination and one-time test scoring."""

import hashlib
import json
import shutil
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.optim.adamw import adamw

from src.hybrid import finalize, metrics, refit, train


pytestmark = pytest.mark.usefixtures("hybrid_seed")
SEEDS = [3, 8, 10, 12]


def _read(path):
    return json.loads(path.read_bytes())


def _snapshot(folder):
    return {p.relative_to(folder): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            for p in folder.rglob("*")}


def _one_batch_adamw(model, lr, weight_decay):
    """Use PyTorch's functional AdamW for the single update without loading TorchDynamo."""
    assert weight_decay == 0  # The two parameter groups have identical settings.
    group = {"lr": lr}

    @torch.no_grad()
    def step():
        params = [p for p in model.parameters() if p.grad is not None]
        adamw(params, [p.grad for p in params], [torch.zeros_like(p) for p in params],
              [torch.zeros_like(p) for p in params], [], [torch.tensor(0.) for _ in params],
              lr=group["lr"], weight_decay=weight_decay, amsgrad=False,
              beta1=0.9, beta2=0.999, eps=1e-8, maximize=False)

    return SimpleNamespace(param_groups=[group], zero_grad=model.zero_grad, step=step)


@pytest.fixture(scope="module")
def runs(short_pipeline, single_threaded_torch):
    """One CPU batch per seed, with non-default sequence and feature selection."""
    root = short_pipeline.parents[1] / "finalize"
    tiny = partial(train.ModelConfig, step_dim=8, lstm_hidden=8, mlp_dims=(16,), head_dim=8)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "ModelConfig", tiny)
        patch.setattr(train, "build_optimizer", _one_batch_adamw)
        patch.setattr(train, "_git_commit", lambda: "synthetic")
        for name, seeds in (("first", [12, 3]), ("second", [8, 10]), ("reference", SEEDS)):
            args = [
                "--data-dir", str(short_pipeline), "--out-dir", str(root), "--run-name", name,
                "--device", "cpu", "--precision", "fp32", "--epochs", "1", "--batch-size", "128",
                "--sequence-key", "broad", "--drop-groups", "causal_uid", "--tabm-k", "2",
                "--weight-decay", "0",
                "--seeds", *map(str, seeds),
            ]
            if name == "reference":
                args.append("--evaluate-test")
            assert train.main(args) == 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(finalize, "_git_commit", lambda: "test-commit")
        yield root


def _combine(data, out, *runs):
    return ["combine", "--run-dirs", *map(str, runs), "--out-dir", str(out), "--data-dir", str(data)]


def _test(data, run):
    return ["test", "--run-dir", str(run), "--data-dir", str(data), "--device", "cpu",
            "--confirm-test-split"]


def _refuse(args, capsys, message):
    with pytest.raises(SystemExit) as error:
        finalize.main(args)
    assert error.value.code != 0
    stderr = capsys.readouterr().err
    assert message.lower() in stderr.lower() and len(stderr.splitlines()) == 1


@pytest.fixture(scope="module")
def combined(short_pipeline, runs):
    out = runs.parent / "combined"
    before = _snapshot(runs)
    assert finalize.main(_combine(short_pipeline, out, runs / "first", runs / "second")) == 0
    assert _snapshot(runs) == before
    return out


def test_combination_matches_four_seed_training_and_copies_sources(combined, runs):
    report = _read(combined / "comparison.json")
    reference = _read(runs / "reference/comparison.json")["ensemble"]
    reference.pop("test")
    assert report["ensemble"] == reference
    assert list(report["seeds"]) == list(map(str, SEEDS))
    assert report == {**train.comparison(report["seeds"]), "ensemble": reference}
    config = _read(combined / "config.json")
    assert config["arguments"]["seeds"] == SEEDS
    assert config["arguments"]["run_name"] == combined.name
    assert [item["run"] for item in config["combined_from"]] == ["first", "second"]
    for item in config["combined_from"]:
        source = runs / item["run"]
        assert item["seeds"] == _read(source / "config.json")["arguments"]["seeds"]
        for seed in item["seeds"]:
            checkpoint = f"checkpoints/seed_{seed}.pt"
            assert item["member_checkpoint_sha256"][checkpoint] == hashlib.sha256(
                (source / checkpoint).read_bytes()
            ).hexdigest()
            for path in [source / checkpoint, *(source / f"seed_{seed}").iterdir()]:
                copy = combined / path.relative_to(source)
                assert not copy.samefile(path) and copy.read_bytes() == path.read_bytes()


def test_exporter_can_load_combined_run(combined):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from src.export_trace import _load_run

    model, meta, threshold, hashes = _load_run(combined)
    assert len(model.models) == len(hashes) == len(SEEDS)
    assert meta["sequence_key"] == "broad" and meta["drop_groups"] == ["causal_uid"]
    assert threshold == _read(combined / "comparison.json")["ensemble"]["threshold"]["calibrated_probability"]


def test_combine_only_slices_validation_labels(combined, runs, short_pipeline, monkeypatch):
    data = combined.parent / "poisoned"
    data.mkdir()
    schema = data / "feature_schema.json"
    shutil.copy2(short_pipeline / schema.name, schema)
    start, stop = _read(schema)["splits"]["val"]
    labels = np.load(short_pipeline / "y.npy")  # [N] private synthetic copy
    labels[stop:] = -999
    np.save(data / "y.npy", labels)
    load = np.load

    class ValidationOnly:
        def __getitem__(self, key):
            assert key == slice(start, stop)
            return labels[key]

    def guard(path, **kwargs):
        if Path(path).name == "y.npy":
            assert kwargs == {"mmap_mode": "r", "allow_pickle": False}
            assert isinstance(load(path, **kwargs), np.memmap)
            return ValidationOnly()
        return load(path, **kwargs)

    monkeypatch.setattr(np, "load", guard)
    monkeypatch.setattr(finalize.DeviceTable, "load", lambda *a: pytest.fail("Loaded full data"))
    out = combined.parent / "other"
    assert finalize.main(_combine(data, out, runs / "second", runs / "first")) == 0
    assert _read(out / "comparison.json") == _read(combined / "comparison.json")


def test_invalid_sources_or_destination(combined, runs, short_pipeline, pipeline_root, capsys):
    first, second = runs / "first", runs / "second"
    out = pipeline_root / "out"
    bad = pipeline_root / "bad"
    bad.mkdir()
    (bad / "feature_schema.json").write_bytes(b"{}")
    before = _snapshot(pipeline_root)
    _refuse(_combine(short_pipeline, out, first), capsys, "distinct")
    _refuse(_combine(short_pipeline, out, first, first), capsys, "distinct")
    _refuse(_combine(short_pipeline, out, first, combined), capsys, "duplicate seed")
    _refuse(_combine(short_pipeline, bad, first, second), capsys, "exists")
    _refuse(_combine(short_pipeline, first / "out", first, second), capsys, "source")
    _refuse(_combine(short_pipeline, out, first, runs / "reference"), capsys, "evaluate_test")
    _refuse(_combine(bad, out, first, second), capsys, "schema_sha256")
    assert _snapshot(pipeline_root) == before


def test_invalid_metadata_or_predictions(runs, short_pipeline, pipeline_root, capsys):
    other = shutil.copytree(runs / "second", pipeline_root / "other")
    destination = pipeline_root / "destination"
    destination.mkdir()
    args = _combine(short_pipeline, destination / "out", runs / "first", other)
    config, report = _read(other / "config.json"), _read(other / "comparison.json")
    for change, message in (
        ({"arguments": {**config["arguments"], "batch_size": 42}}, "batch_size"),
        ({"versions": {}}, "versions"),
    ):
        train._write_json(other / "config.json", {**config, **change})
        _refuse(args, capsys, message)
    train._write_json(other / "config.json", config)
    seed = report["seeds"]["8"]
    for change, message in (
        ({"ensemble": {}}, "ensemble"), ({"std": {"test": {}}}, "test results"),
        ({"seeds": {**report["seeds"], "8": {**seed, "parity": {"passed": False}}}}, "parity"),
        ({"seeds": {**report["seeds"], "8": {**seed, "status": "failed"}}}, "status"),
    ):
        train._write_json(other / "comparison.json", {**report, **change})
        _refuse(args, capsys, message)
    train._write_json(other / "comparison.json", report)
    path = other / "seed_8/predictions.npz"
    with np.load(path) as saved:
        rows, logits = saved["val_rows"], saved["val_logits"]  # [N_val]
    labels = np.load(short_pipeline / "y.npy")[rows].astype(np.float32)
    wrong = 1 - labels if seed["validation"]["pr_auc"] == 1 else labels
    for change, message in (
        ({"test_extra": np.zeros(1)}, "test results"), ({"val_rows": rows[::-1]}, "val_rows"),
        ({"val_logits": logits[:, None]}, "val_logits"), ({"val_logits": wrong}, "pr_auc"),
        ({"val_logits": np.full_like(logits, np.nan)}, "finite"),
    ):
        np.savez(path, **{"val_rows": rows, "val_logits": logits, **change})
        _refuse(args, capsys, message)
    assert not list(destination.iterdir())


def test_bad_checkpoint_copy_is_not_published(runs, short_pipeline, pipeline_root, monkeypatch, capsys):
    def bad_copy(source, destination):
        Path(destination).write_bytes(b"truncated")

    monkeypatch.setattr(shutil, "copy2", bad_copy)
    _refuse(_combine(short_pipeline, pipeline_root / "new/sub/out", runs / "first", runs / "second"),
            capsys, "SHA-256")
    assert not list(pipeline_root.iterdir())


def test_frozen_evaluation_matches_training_once(combined, short_pipeline, runs, capsys, monkeypatch,
                                                pipeline_root):
    combined = shutil.copytree(combined, pipeline_root / "scored")
    before = _snapshot(combined)
    args = _test(short_pipeline, combined)
    reference = _read(runs / "reference/comparison.json")
    predict = finalize.predict_logits
    calls = []

    def observe(model, table, rows, batch_size):
        assert batch_size == 128 and not model.training and not torch.is_grad_enabled()
        calls.append("val" if torch.equal(rows, table.split_rows("val")) else "test")
        return predict(model, table, rows, batch_size)

    monkeypatch.setattr(finalize, "predict_logits", observe)
    assert finalize.main(args) == 0
    assert calls == ["val"] * len(SEEDS) + ["test"] * len(SEEDS)
    report = _read(combined / "test_evaluation.json")
    assert json.loads(capsys.readouterr().out) == report["ensemble"] == reference["ensemble"]["test"]
    assert report["seeds"] == {s: r["test"] for s, r in reference["seeds"].items()}
    for key in ("mean", "std"):
        assert report[key] == reference[key]["test"]
    assert report["device"] == "cpu" and report["run"] == combined.name
    assert report["git_commit"] == "test-commit"
    assert datetime.fromisoformat(report["evaluated_at_utc"]).utcoffset() == timedelta(0)
    assert report["validation_max_logit_diff"] == 0
    assert report["member_checkpoint_sha256"] == {
        k: before[Path(k)] for k in reference["ensemble"]["member_checkpoints"]
    }
    with np.load(combined / "test_predictions.npz") as saved:
        assert set(saved.files) == {"seeds", "test_logits", "test_rows"}
        np.testing.assert_array_equal(saved["seeds"], SEEDS)
        assert saved["test_logits"].dtype == np.float32
        assert saved["test_logits"].shape == (len(SEEDS), len(saved["test_rows"]))
        for i, seed in enumerate(SEEDS):
            with np.load(runs / f"reference/seed_{seed}/predictions.npz") as expected:
                np.testing.assert_array_equal(saved["test_rows"], expected["test_rows"])
                np.testing.assert_array_equal(saved["test_logits"][i], expected["test_logits"])
    after = _snapshot(combined)
    assert after.items() >= before.items()
    assert after.keys() - before.keys() == {Path("test_evaluation.json"), Path("test_predictions.npz")}
    _refuse(args, capsys, "exists")
    assert _snapshot(combined) == after and len(calls) == 2 * len(SEEDS)


def test_confirmation_precedes_all_loading(pipeline_root, capsys):
    _refuse(_test(pipeline_root, pipeline_root)[:-1], capsys, "--confirm-test-split")
    _refuse(_test(pipeline_root, pipeline_root)[:-1] + ["--confirm"], capsys, "--confirm")
    assert not list(pipeline_root.iterdir())


def test_changed_test_labels_cannot_retune(combined, runs, short_pipeline, pipeline_root, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("Attempted to refit the frozen decision rule")

    for module in (train, metrics):
        for name in ("fit_platt", "tune_threshold"):
            monkeypatch.setattr(module, name, forbid)
    for module in (train, finalize):
        monkeypatch.setattr(module, "_validation_report", forbid)
    load = finalize.DeviceTable.load

    def flipped(*args):
        table = load(*args)
        rows = table.split_rows("test")  # [N_test]
        table.y[rows] = 1 - table.y[rows]
        return table

    changed = shutil.copytree(combined, pipeline_root / "changed")
    monkeypatch.setattr(finalize.DeviceTable, "load", staticmethod(flipped))
    assert finalize.main(_test(short_pipeline, changed)) == 0
    baseline = _read(runs / "reference/comparison.json")
    result = _read(changed / "test_evaluation.json")
    frozen = _read(combined / "comparison.json")["ensemble"]
    assert result["ensemble"] != baseline["ensemble"]["test"]
    assert all(value != baseline["seeds"][s]["test"] for s, value in result["seeds"].items())
    for key in ("threshold", "platt"):
        assert result[key] == frozen[key] == baseline["ensemble"][key]


@pytest.mark.parametrize(("case", "message"), [
    ("checkpoint", "validation"), ("logits", "validation"), ("columns", "numeric_columns"),
    ("existing", "exists"), ("test_results", "test results"), ("rule", "Platt"),
    ("concurrent", "exists"),
])
def test_refuses_before_any_test_prediction(case, message, runs, short_pipeline, pipeline_root,
                                           monkeypatch, capsys):
    run = shutil.copytree(runs / "first", pipeline_root / "copy")
    if case == "checkpoint":
        path = run / "checkpoints/seed_3.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        saved["state_dict"]["output.bias"] += 1
        torch.save(saved, path)
    elif case == "columns":
        config = _read(run / "config.json")
        config["numeric_columns"].reverse()
        train._write_json(run / "config.json", config)
    elif case == "existing":
        (run / "test_predictions.npz").touch()
    elif case == "rule":
        report = _read(run / "comparison.json")
        report["ensemble"]["platt"]["slope"] = -1
        train._write_json(run / "comparison.json", report)
    elif case == "concurrent":
        # Simulate another invocation publishing its report during our replay.
        load = finalize.DeviceTable.load

        def publish_during_load(*args):
            (run / "test_evaluation.json").write_bytes(b"already scored")
            return load(*args)

        monkeypatch.setattr(finalize.DeviceTable, "load", staticmethod(publish_during_load))
    else:
        path = run / "seed_3/predictions.npz"
        with np.load(path) as saved:
            arrays = dict(saved)
        if case == "logits":
            arrays["val_logits"] += 1  # Preserve PR-AUC but break the ensemble mean.
        else:
            arrays["test_rows"] = np.arange(3)
        np.savez(path, **arrays)
    predict = finalize.predict_logits

    def validation_only(model, table, rows, size):
        if not torch.equal(rows, table.split_rows("val")):
            pytest.fail("Scored test rows before checking every validation prediction")
        return predict(model, table, rows, size)

    monkeypatch.setattr(finalize, "predict_logits", validation_only)
    before = _snapshot(run)
    if case == "concurrent":
        before[Path("test_evaluation.json")] = hashlib.sha256(b"already scored").hexdigest()
    _refuse(_test(short_pipeline, run), capsys, message)
    assert _snapshot(run) == before


@pytest.mark.parametrize("failure", ["non-finite", "simulated rename failure"])
def test_failed_test_scoring_rolls_back_both_outputs(runs, short_pipeline, pipeline_root,
                                                    monkeypatch, capsys, failure):
    run = shutil.copytree(runs / "first", pipeline_root / "copy")
    before = _snapshot(run)
    rename = Path.rename
    predict = finalize.predict_logits

    def observe(model, table, rows, size):
        assert size == 7
        scores = predict(model, table, rows, size)  # [N_split]
        if failure == "non-finite" and torch.equal(rows, table.split_rows("test")):
            scores[0] = np.inf
        return scores

    def interrupt(path, target):
        if target == run / "test_evaluation.json":
            assert (run / "test_predictions.npz").is_file()
            raise OSError("simulated rename failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", interrupt)
    monkeypatch.setattr(finalize, "predict_logits", observe)
    _refuse(_test(short_pipeline, run) + ["--batch-size", "7"], capsys, failure)
    assert _snapshot(run) == before


@pytest.fixture(scope="module")
def final_run(combined, short_pipeline):
    """Refit a combined reference so its original checkpoint hashes differ from the new ones."""
    out = combined.parent / "refitted"
    stop = _read(short_pipeline / "feature_schema.json")["splits"]["val"][1]
    before = _snapshot(combined)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(refit, "build_optimizer", _one_batch_adamw)
        patch.setattr(refit, "_git_commit", lambda: "refit")
        assert refit.main([
            "--reference-run", str(combined), "--data-dir", str(short_pipeline),
            "--out-dir", str(out.parent), "--run-name", out.name, "--device", "cpu",
            "--train-stop", str(stop), "--stop-epoch", "1",
        ]) == 0
    assert _snapshot(combined) == before
    return out


def test_final_refit_replays_then_scores_once(final_run, combined, short_pipeline, pipeline_root,
                                             monkeypatch, capsys):
    run = shutil.copytree(final_run, pipeline_root / "score")
    before = _snapshot(run)
    args = _test(short_pipeline, run)
    prior = _read(combined / "comparison.json")
    predict, calls = finalize.predict_logits, []

    def observe(model, table, rows, size):
        assert not model.training and not torch.is_grad_enabled()
        split = "val" if len(calls) < len(SEEDS) else "test"
        assert torch.equal(rows, table.split_rows(split))
        calls.append(model)
        return predict(model, table, rows, size)

    def forbid(*args, **kwargs):
        pytest.fail("Tried to fit or select a rule during one-time scoring")

    monkeypatch.setattr(finalize, "predict_logits", observe)
    monkeypatch.setattr(finalize, "_validation_report", forbid)
    for module in (metrics, train, refit):
        monkeypatch.setattr(module, "fit_platt", forbid)
        monkeypatch.setattr(module, "tune_threshold", forbid)
    assert finalize.main(args) == 0
    assert len(set(calls)) == len(SEEDS) and calls[:len(SEEDS)] == calls[len(SEEDS):]
    result = _read(run / "test_evaluation.json")
    assert result["validation_max_logit_diff"] == 0
    assert json.loads(capsys.readouterr().out) == result["ensemble"]
    for key in ("threshold", "platt"):
        assert result[key] == prior["ensemble"][key]
    with np.load(run / "test_predictions.npz") as saved:
        assert set(saved.files) == {"test_rows", "test_logits", "seeds"}
        np.testing.assert_array_equal(saved["seeds"], SEEDS)
        rows = np.arange(*_read(short_pipeline / "feature_schema.json")["splits"]["test"])
        np.testing.assert_array_equal(saved["test_rows"], rows)
        logits = saved["test_logits"]  # [S, N_test]
    y = np.load(short_pipeline / "y.npy")[rows]  # [N_test]

    def frozen(scores, rule):
        pair = rule["platt"]["slope"], rule["platt"]["intercept"]
        return metrics.evaluate(scores, y, rule["threshold"]["logit"], pair)

    assert result["ensemble"] == frozen(logits.mean(axis=0), prior["ensemble"])
    assert result["seeds"] == {
        str(s): frozen(logits[i], prior["seeds"][str(s)]) for i, s in enumerate(SEEDS)
    }
    for key in ("pr_auc", "f1"):
        scores = [item[key] for item in result["seeds"].values()]
        assert result["mean"][key] == pytest.approx(np.mean(scores))
        assert result["std"][key] == pytest.approx(np.std(scores, ddof=1))
    after = _snapshot(run)
    assert after.items() >= before.items()
    assert after.keys() - before.keys() == {
        Path("test_evaluation.json"), Path("test_predictions.npz"),
    }
    _refuse(args, capsys, "exists")
    assert _snapshot(run) == after and len(calls) == 2 * len(SEEDS)


def test_final_refit_replay_failure_writes_nothing(final_run, short_pipeline, pipeline_root,
                                                  monkeypatch, capsys):
    run = shutil.copytree(final_run, pipeline_root / "tampered")
    path = run / "seed_12/predictions.npz"
    with np.load(path) as saved:
        arrays = dict(saved)
    # A single bad member exceeds tolerance even though the four-member average would pass.
    arrays["insample_logits"][0] += 0.002
    np.savez(path, **arrays)
    before = _snapshot(run)
    predict = finalize.predict_logits

    def replay_only(model, table, rows, size):
        assert torch.equal(rows, table.split_rows("val"))
        return predict(model, table, rows, size)

    monkeypatch.setattr(finalize, "predict_logits", replay_only)
    _refuse(_test(short_pipeline, run), capsys, "replay")
    assert _snapshot(run) == before


def test_refit_restrictions(final_run, runs, short_pipeline, pipeline_root, capsys):
    # Otherwise valid validation predictions must never make an experiment eligible.
    trial = shutil.copytree(runs / "second", pipeline_root / "experiment")
    config = _read(trial / "config.json")
    for section in ({}, {"final": 1}, {"final": False}):
        train._write_json(trial / "config.json", {**config, "refit": section})
        before = _snapshot(trial)
        _refuse(_test(short_pipeline, trial), capsys, "refit")
        assert _snapshot(trial) == before
    out = pipeline_root / "combined"
    for run in (trial, final_run):
        _refuse(_combine(short_pipeline, out, runs / "first", run), capsys, "refit")
        assert not out.exists()


def test_exporter_can_load_final_refit(final_run):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from src.export_trace import _load_run

    model, meta, threshold, hashes = _load_run(final_run)
    ensemble = _read(final_run / "comparison.json")["ensemble"]
    assert len(model.models) == len(hashes) == len(SEEDS)
    assert meta["sequence_key"] == "broad" and meta["drop_groups"] == ["causal_uid"]
    assert threshold == ensemble["threshold"]["calibrated_probability"]
