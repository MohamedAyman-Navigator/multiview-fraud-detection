"""Synthetic CPU checks for a fixed-epoch refit and its paired decision rules."""

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.hybrid import checkpoint, metrics, refit, train
from src.hybrid.data import DeviceTable
from test_finalize import _one_batch_adamw, _read, _snapshot


pytestmark = pytest.mark.usefixtures("hybrid_seed")
START, CUT, STOP = 280, 314, 340  # The 400-row fixture has both classes on each side.
SEEDS = [3, 8, 10]


@pytest.fixture(scope="module")
def reference(pipeline, single_threaded_torch):
    """Capture the real train_seed initialization before its single synthetic update."""
    root = pipeline.parents[1]
    initial = {}
    epoch = train.train_epoch

    def capture(model, table, optimizer, criterion, generator, *args):
        initial[generator.initial_seed()] = checkpoint.cpu_state(model)
        return epoch(model, table, optimizer, criterion, generator, *args)

    tiny = partial(train.ModelConfig, step_dim=8, lstm_hidden=8, mlp_dims=(16,), head_dim=8)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "ModelConfig", tiny)
        patch.setattr(train, "train_epoch", capture)
        patch.setattr(train, "build_optimizer", _one_batch_adamw)
        patch.setattr(train, "_git_commit", lambda: "source")
        assert train.main([
            "--data-dir", str(pipeline), "--out-dir", str(root), "--run-name", "prior",
            "--device", "cpu", "--precision", "fp32", "--epochs", "1", "--batch-size", "512",
            "--sequence-key", "broad", "--drop-groups", "causal_uid", "--tabm-k", "2",
            "--plr-dim", "2", "--pos-weight-mode", "full", "--weight-decay", "0",
            "--seeds", *map(str, SEEDS),
        ]) == 0
    return SimpleNamespace(run=root / "prior", data=pipeline, initial=initial)


@pytest.fixture(autouse=True)
def tiny_optimizer(monkeypatch):
    monkeypatch.setattr(refit, "build_optimizer", _one_batch_adamw)
    monkeypatch.setattr(refit, "_git_commit", lambda: "refit")


def _cli(reference, out, *extra):
    return [
        "--reference-run", str(reference.run), "--data-dir", str(reference.data),
        "--out-dir", str(out.parent), "--run-name", out.name, "--device", "cpu",
        "--train-stop", str(CUT), "--stop-epoch", "1", *extra,
    ]


def test_causal_view_exact_training_rows_and_initialization(reference, pipeline_root, monkeypatch):
    load, split, batch = DeviceTable.load, DeviceTable.split_rows, DeviceTable.batch
    epoch, labels = refit.train_epoch, train._labels
    originals, batches, seen = [], [], []
    schema = _read(reference.data / "feature_schema.json")

    def once(*args):
        original = load(*args)
        originals.append(original)
        return original

    def no_test(table, name):
        assert name != "test"
        return split(table, name)

    def no_test_labels(table, name):
        assert name != "test"
        return labels(table, name)

    def gather(table, rows):
        assert (rows < STOP).all()
        if torch.is_grad_enabled():
            assert (rows < CUT).all()
            assert (table.seq_idx[rows] <= rows[:, None]).all()  # [B, T], including -1 padding
            batches.append(rows)
        else:
            assert (rows >= CUT).all()
        return batch(table, rows)

    def observe(model, table, optimizer, criterion, generator, size, precision, rate):
        original, = originals
        assert table is not original and original.schema == schema
        assert table.schema["splits"] == {**schema["splits"], "train": [0, CUT], "val": [CUT, STOP]}
        for name in ("x_num", "x_cat", "seq_idx", "seq_len", "y", "transaction_dt"):
            assert getattr(table, name) is getattr(original, name)
        seed = generator.initial_seed()
        seen.append(seed)
        assert size == 512 and precision == "fp32"
        positives = int(original.y[:CUT].sum())
        assert criterion.pos_weight.item() == pytest.approx((CUT - positives) / positives)
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, reference.initial[seed][name])
        batches.clear()
        loss = epoch(model, table, optimizer, criterion, generator, size, precision, rate)
        rows = torch.cat(batches)  # [CUT], one shuffled pass
        assert torch.equal(rows.sort().values, torch.arange(CUT))
        assert torch.equal(rows, torch.randperm(CUT, generator=torch.Generator().manual_seed(seed)))
        return loss

    monkeypatch.setattr(DeviceTable, "load", staticmethod(once))
    monkeypatch.setattr(DeviceTable, "split_rows", no_test)
    monkeypatch.setattr(DeviceTable, "batch", gather)
    monkeypatch.setattr(train, "_labels", no_test_labels)
    monkeypatch.setattr(refit, "_labels", no_test_labels)
    monkeypatch.setattr(refit, "train_epoch", observe)
    assert refit.main(_cli(reference, pipeline_root / "all")) == 0
    assert seen == SEEDS and len(originals) == 1 and originals[0].schema == schema


def test_frozen_rules_paired_metrics_and_outputs(reference, pipeline_root, monkeypatch):
    out = pipeline_root / "subset"
    before = _snapshot(reference.run)
    seeds = ["10", "3"]
    source = _read(reference.run / "config.json")
    early_y, late_y = np.split(np.load(reference.data / "y.npy")[START:STOP], [CUT - START])
    saved = {}
    for seed in seeds:
        with np.load(reference.run / f"seed_{seed}/predictions.npz") as data:
            saved[seed] = data["val_logits"]  # [N_val]
    saved["ensemble"] = np.mean(list(saved.values()), axis=0)  # [S, N_val] -> [N_val]
    calls = {"tune_threshold": [], "fit_platt": []}

    def guard(function):
        def check(scores, labels):
            np.testing.assert_array_equal(labels, early_y)
            calls[function.__name__].append(scores.copy())
            return function(scores, labels)
        return check

    for name in calls:
        monkeypatch.setattr(refit, name, guard(getattr(metrics, name)))
    assert refit.main(_cli(reference, out, "--seeds", *seeds)) == 0
    assert _snapshot(reference.run) == before
    for values in calls.values():
        assert len(values) == len(saved)
        for observed, full in zip(values, saved.values(), strict=True):
            np.testing.assert_array_equal(observed, full[:len(early_y)])

    assert {p.name for p in out.iterdir()} == {
        "config.json", "comparison.json", "seed_10", "seed_3", "checkpoints",
    }
    config = _read(out / "config.json")
    info = config.pop("refit")
    assert config == source and info["seeds"] == [10, 3]
    assert Path(info["reference_run"]) == reference.run
    assert info["train_rows"] == [0, CUT] and info["holdout_rows"] == [CUT, STOP]
    assert info["rule_rows"] == [START, CUT] and info["schedule_epochs"] == info["stop_epoch"] == 1
    paths = [f"checkpoints/seed_{s}.pt" for s in seeds]
    assert info["reference_checkpoint_sha256"] == {p: before[Path(p)] for p in paths}
    report = _read(out / "comparison.json")
    assert list(report["seeds"]) == seeds and report["ensemble"]["member_checkpoints"] == paths
    assert all(key not in json.dumps(report) for key in ('"validation"', '"test"', '"best_seed"'))
    predictions = {}
    for seed, path in zip(seeds, paths, strict=True):
        folder = out / f"seed_{seed}"
        assert {p.name for p in folder.iterdir()} == {
            "train.log", "metrics.json", "history.jsonl", "predictions.npz",
        }
        result = report["seeds"][seed]
        assert result == _read(folder / "metrics.json") and result["status"] == "success"
        assert result["seconds"] > 0 and result["peak_gpu_memory_bytes"] == 0
        assert result["parity"]["passed"] and result["parity"]["same_device_rows"] == STOP - CUT
        _, meta = checkpoint.load_checkpoint(out / path, "cpu")
        assert meta["feature_schema"] == _read(reference.data / "feature_schema.json")
        assert meta["schema_sha256"] == source["schema_sha256"] and meta["git_commit"] == "refit"
        assert json.loads(json.dumps(meta["model_config"])) == source["model_config"]
        assert meta["sequence_key"] == "broad" and meta["drop_groups"] == ["causal_uid"]
        for key in ("threshold", "platt", "holdout"):
            assert meta[key] == result[key]
        with np.load(folder / "predictions.npz") as data:
            assert set(data.files) == {"holdout_rows", "holdout_logits"}
            np.testing.assert_array_equal(data["holdout_rows"], np.arange(CUT, STOP))
            predictions[seed] = data["holdout_logits"]  # [H]
            assert predictions[seed].shape == (STOP - CUT,) and predictions[seed].dtype == np.float32
    predictions["ensemble"] = np.mean(list(predictions.values()), axis=0)  # [S, H] -> [H]
    for key, full in saved.items():
        early, late = np.split(full, [len(early_y)])  # [R], [H]
        threshold, platt = metrics.tune_threshold(early, early_y), metrics.fit_platt(early, early_y)
        assert platt != (1.0, 0.0)
        current = report["ensemble"] if key == "ensemble" else report["seeds"][key]
        prior = report["reference"]
        paired = prior["ensemble"] if key == "ensemble" else prior["seeds"][key]
        assert current["threshold"]["logit"] == threshold
        assert current["platt"] == {"slope": platt[0], "intercept": platt[1]}
        assert current["holdout"] == metrics.evaluate(predictions[key], late_y, threshold, platt)
        assert paired == metrics.evaluate(late, late_y, threshold, platt)
    scores = [r["holdout"]["pr_auc"] for r in report["seeds"].values()]
    assert report["mean"]["holdout"]["pr_auc"] == pytest.approx(np.mean(scores))
    assert report["std"]["holdout"]["pr_auc"] == pytest.approx(np.std(scores, ddof=1))


def test_label_and_feature_boundaries(reference, pipeline_root, monkeypatch):
    load = DeviceTable.load

    def run(name, start=None, field=None):
        def change(*args):
            table = load(*args)
            if field == "labels":
                table.y[start:] = 1 - table.y[start:]
            elif field == "features":
                table.x_num[start:] = 8
                table.x_cat[start:] = 1
            elif field == "early":
                table.y[CUT - 1] = 1 - table.y[CUT - 1]
            return table

        monkeypatch.setattr(DeviceTable, "load", staticmethod(change))
        out = pipeline_root / name
        assert refit.main(_cli(reference, out, "--seeds", "3")) == 0
        report = _read(out / "comparison.json")
        report["seeds"]["3"].pop("seconds")
        meta = torch.load(out / "checkpoints/seed_3.pt", map_location="cpu", weights_only=True)
        weights = meta.pop("state_dict")
        with np.load(out / "seed_3/predictions.npz") as data:
            return weights, report, meta, data["holdout_logits"]

    weights, report, meta, logits = run("base")
    for field in ("labels", "features"):
        changed, other, saved, scores = run(f"late_{field}", CUT, field)
        assert all(torch.equal(changed[k], v) for k, v in weights.items())
        for key in ("threshold", "platt"):
            assert saved[key] == meta[key] and other["ensemble"][key] == report["ensemble"][key]
        assert other["ensemble"]["holdout"] != report["ensemble"]["holdout"]
        assert np.array_equal(scores, logits) == (field == "labels")
        changed, other, saved, scores = run(f"test_{field}", STOP, field)
        assert all(torch.equal(changed[k], v) for k, v in weights.items())
        assert (other, saved) == (report, meta)
        np.testing.assert_array_equal(scores, logits)
    changed, *_ = run("early", field="early")
    assert any(not torch.equal(changed[k], v) for k, v in weights.items())


def test_full_schedule_prefix_and_no_early_scoring(reference, pipeline_root, monkeypatch):
    """Script updates only, so the multi-epoch timing check performs no training."""
    read, predict, evaluate = refit._read_run, refit.predict_logits, refit.evaluate
    rates, calls = [], []
    out = pipeline_root / "fixed"

    def schedule(path):
        config, report = read(path)
        config["arguments"].update(epochs=25, batch_size=300)  # 1 old step, 2 new steps
        return config, report

    @torch.no_grad()
    def epoch(model, table, optimizer, criterion, generator, size, precision, rate):
        assert size == 300
        rates.extend([rate(1), rate(2)])
        optimizer.param_groups[0]["lr"] = rates[-1]
        model.output.bias.fill_(len(rates))
        return 0.5

    def observe(model, table, rows, size):
        assert len(rates) == 6 and not model.training and not torch.is_grad_enabled()
        assert torch.equal(rows, torch.arange(CUT, STOP))
        calls.append("predict")
        return predict(model, table, rows, size)

    def score(*args):
        assert len(rates) == 6
        return evaluate(*args)

    monkeypatch.setattr(refit, "_read_run", schedule)
    monkeypatch.setattr(refit, "train_epoch", epoch)
    monkeypatch.setattr(refit, "predict_logits", observe)
    monkeypatch.setattr(refit, "evaluate", score)
    assert refit.main(_cli(reference, out, "--seeds", "3", "--stop-epoch", "3")) == 0
    assert calls == ["predict"]
    assert rates == [1e-3 * train.cosine_lr_factor(step, 2, 25) for step in range(1, 7)]
    model, meta = checkpoint.load_checkpoint(out / "checkpoints/seed_3.pt")
    assert (model.output.bias == 6).all() and meta["stop_epoch"] == 3
    folder = out / "seed_3"
    history = (folder / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert history == (folder / "train.log").read_text(encoding="utf-8").splitlines()
    records = list(map(json.loads, history))
    assert all(set(r) == {"epoch", "lr", "seconds", "train_loss"} for r in records)
    assert [r["epoch"] for r in records] == [1, 2, 3]
    assert [r["lr"] for r in records] == rates[1::2]


def test_refusals_leave_no_output(reference, pipeline_root, monkeypatch):
    out = pipeline_root / "new" / "refit"
    existing = pipeline_root / "existing"
    existing.mkdir()
    before = _snapshot(pipeline_root)
    monkeypatch.setattr(refit, "ROOT", pipeline_root)

    def refuse(path, *args):
        with pytest.raises(SystemExit) as exitcode:
            refit.main(_cli(reference, path, *args))
        assert exitcode.value.code != 0 and _snapshot(pipeline_root) == before

    for stop in (START - 1, START, STOP, STOP + 1):
        refuse(out, "--train-stop", str(stop))
    for args in (("--stop-epoch", "0"), ("--stop-epoch", "2"), ("--seeds", "42"),
                 ("--seeds", "3", "3"), ("--lr", "1"), ("--run-name", "../escape")):
        refuse(out, *args)
    refuse(existing)
    for path in ("artifacts/v2", "artifacts/v3", "Member_03_Preprocessing/artifacts",
                 "Member_04_Sequence_Engineering/artifacts"):
        refuse(pipeline_root / path / "child" / "refit")
    refuse(reference.run / "child")
    refuse(reference.data / "child")

    load, read = DeviceTable.load, refit._read_run

    def tied(*args):
        table = load(*args)
        table.transaction_dt[CUT] = table.transaction_dt[CUT - 1]
        return table

    with monkeypatch.context() as patch:
        patch.setattr(DeviceTable, "load", staticmethod(tied))
        refuse(out)
    for change in ("plateau", "schema_sha256", "numeric_columns", "model_config"):
        config, report = read(reference.run)
        if change == "plateau":
            config["arguments"]["schedule"] = change
        elif change == "model_config":
            config[change]["n_num"] += 1
        else:
            config[change] = "mismatch"
        monkeypatch.setattr(refit, "_read_run", lambda path: (config, report))
        refuse(out)


@pytest.mark.parametrize("failure", ["parity", "training"])
def test_failure_preserves_finished_seed(reference, pipeline_root, monkeypatch, failure):
    out = pipeline_root / "failed"
    parity, epoch = refit.reload_parity, refit.train_epoch

    def fail_parity(path, *args, **kwargs):
        check = parity(path, *args, **kwargs)
        if failure == "parity" and path.name == "seed_8.pt":
            check["passed"] = False
        return check

    def fail_training(model, table, optimizer, criterion, generator, *args):
        if generator.initial_seed() == 8:
            assert (out / "seed_3/predictions.npz").is_file()
            assert "ensemble" not in _read(out / "comparison.json")
            if failure == "training":
                raise RuntimeError("synthetic failure")
        return epoch(model, table, optimizer, criterion, generator, *args)

    monkeypatch.setattr(refit, "reload_parity", fail_parity)
    monkeypatch.setattr(refit, "train_epoch", fail_training)
    assert refit.main(_cli(reference, out, "--seeds", "3", "8")) != 0
    report = _read(out / "comparison.json")
    assert "ensemble" not in report and "ensemble" not in report["reference"]
    good, failed = report["seeds"].values()
    assert good["status"] == "success" and report["mean"]["holdout"] == good["holdout"]
    assert report["std"]["holdout"]["pr_auc"] is None
    assert failed["status"] == "failed"
    if failure == "parity":
        assert not failed["parity"]["passed"]
    else:
        assert failed["error"] == "synthetic failure"
    assert _read(out / "seed_3/metrics.json") == good
    checkpoint.load_checkpoint(out / "checkpoints/seed_3.pt", "cpu")


@pytest.fixture
def final_cli(reference, monkeypatch):
    # The long fixture deliberately ties the first test timestamp with the last validation
    # timestamp. Separate them in memory for these runs, leaving the reference rows intact.
    load = DeviceTable.load

    def untied(*args):
        table = load(*args)
        table.transaction_dt[STOP] += 1
        return table

    monkeypatch.setattr(DeviceTable, "load", staticmethod(untied))

    def args(out, *extra):
        return _cli(reference, out, "--train-stop", str(STOP), *extra)

    return args


def test_final_schedule_rules_and_replay_only(reference, final_cli, pipeline_root, monkeypatch):
    out = pipeline_root / "final"
    config, prior = refit._read_run(reference.run)
    config["arguments"].update(epochs=25, batch_size=300)  # 1 original step, 2 refit steps.
    # Within tolerance, the saved numbers must win over the recomputed ones.
    prior["seeds"]["3"]["threshold"]["logit"] += 5e-10
    prior["ensemble"]["platt"]["intercept"] += 5e-10
    monkeypatch.setattr(refit, "_read_run", lambda path: (config, prior))
    rates = {s: [] for s in SEEDS}

    def epoch(model, table, optimizer, criterion, generator, size, precision, rate):
        # Exercise the real shuffle and schedule without multi-epoch optimization.
        assert size == 300 and precision == "fp32"
        positives = int(table.y[:STOP].sum())
        assert criterion.pos_weight.item() == pytest.approx((STOP - positives) / positives)
        rows = table.split_rows("train")  # [N_train + N_val]
        batches = list(train.iter_batches(rows, size, generator))
        assert torch.equal(torch.cat(batches).sort().values, torch.arange(STOP))
        updates = rates[generator.initial_seed()]
        updates.extend(rate(i) for i in range(1, len(batches) + 1))
        optimizer.param_groups[0]["lr"] = updates[-1]
        return 1 / len(updates)

    def forbid(*args):
        pytest.fail("Computed a performance metric on training rows")

    monkeypatch.setattr(refit, "train_epoch", epoch)
    monkeypatch.setattr(refit, "evaluate", forbid)
    assert refit.main(final_cli(out, "--seeds", "10", "8", "3", "--stop-epoch", "3")) == 0
    expected = [1e-3 * train.cosine_lr_factor(step, 2, 25) for step in range(1, 7)]
    assert all(values == expected for values in rates.values())
    info = _read(out / "config.json")["refit"]
    assert info["final"] is True and info["seeds"] == SEEDS
    assert info["train_rows"] == [0, STOP] and info["rule_rows"] == [START, STOP]
    assert info["holdout_rows"] is None and info["schedule_epochs"] == 25
    report = _read(out / "comparison.json")
    assert set(report) == {"seeds", "ensemble"}
    paths = [f"checkpoints/seed_{s}.pt" for s in SEEDS]
    assert report["ensemble"] == {
        "member_checkpoints": paths, "threshold": prior["ensemble"]["threshold"],
        "platt": prior["ensemble"]["platt"],
    }
    for seed, path in zip(map(str, SEEDS), paths, strict=True):
        folder = out / f"seed_{seed}"
        result = report["seeds"][seed]
        assert set(result) == {"seed", "stop_epoch", "threshold", "platt", "parity", "status",
                               "final_train_loss", "seconds", "peak_gpu_memory_bytes"}
        assert result == _read(folder / "metrics.json")
        assert result["status"] == "success" and result["stop_epoch"] == 3
        assert result["final_train_loss"] == 1 / 6
        assert result["parity"]["passed"] and result["parity"]["same_device_rows"] == STOP - START
        _, meta = checkpoint.load_checkpoint(out / path, "cpu")
        for key in ("threshold", "platt"):
            assert result[key] == meta[key] == prior["seeds"][seed][key]
        with np.load(folder / "predictions.npz") as data:
            assert set(data.files) == {"insample_rows", "insample_logits"}
            np.testing.assert_array_equal(data["insample_rows"], np.arange(START, STOP))
            assert data["insample_logits"].shape == (STOP - START,)  # [N_val]
            assert data["insample_logits"].dtype == np.float32

    def no_metrics(fields):
        assert fields.keys().isdisjoint({
            "holdout", "validation", "mean", "std", "reference", "best_seed", "test", "pr_auc",
            "roc_auc", "f1", "recall", "confusion", "brier_score", "log_loss", "fraud_rate",
            "val_pr_auc", "val_roc_auc", "val_log_loss", "mean_predicted_probability",
        })
        return fields

    for path in out.rglob("*.json*"):
        text = path.read_text(encoding="utf-8")
        for record in text.splitlines() if path.suffix == ".jsonl" else [text]:
            json.loads(record, object_hook=no_metrics)


def test_final_training_label_and_test_boundaries(final_cli, pipeline_root, monkeypatch):
    # Fix both timers so that all files, including logs and checkpoints, can be compared bytewise.
    monkeypatch.setattr(refit, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    base = pipeline_root / "base"
    assert refit.main(final_cli(base)) == 0
    before = _snapshot(base)
    load, batch = DeviceTable.load, DeviceTable.batch
    for field in ("labels", "features"):
        def change(*args):
            table = load(*args)
            if field == "labels":
                table.y[STOP:] = 1 - table.y[STOP:]
            else:
                table.x_num[STOP:] = 8
                table.x_cat[STOP:] = 1
            return table

        monkeypatch.setattr(DeviceTable, "load", staticmethod(change))
        out = pipeline_root / field
        assert refit.main(final_cli(out)) == 0
        assert _snapshot(out) == before

    def flip_training_target(table, rows):
        # Perturb one validation target only after checking the reference against its labels.
        assert (rows < STOP).all()
        data = batch(table, rows)
        if torch.is_grad_enabled():
            mask = rows == STOP - 1  # [B]
            data.y[mask] = 1 - data.y[mask]
        return data

    monkeypatch.setattr(DeviceTable, "load", staticmethod(load))
    monkeypatch.setattr(DeviceTable, "batch", flip_training_target)
    changed = pipeline_root / "changed"
    assert refit.main(final_cli(changed)) == 0
    baseline, other = (_read(p / "comparison.json") for p in (base, changed))
    assert baseline["ensemble"] == other["ensemble"]
    for seed in baseline["seeds"]:
        for key in ("threshold", "platt"):
            assert baseline["seeds"][seed][key] == other["seeds"][seed][key]
        path = f"checkpoints/seed_{seed}.pt"
        a, b = (torch.load(p / path, map_location="cpu", weights_only=True)["state_dict"]
                for p in (base, changed))
        assert any(not torch.equal(a[k], b[k]) for k in a)


def test_final_preflight_rejects_invalid_inputs(reference, final_cli, pipeline_root, monkeypatch):
    trial = pipeline_root / "experiment"
    assert refit.main(_cli(reference, trial, "--seeds", "3")) == 0
    assert _read(trial / "config.json")["refit"]["final"] is False

    out = pipeline_root / "invalid"
    read = refit._read_run
    monkeypatch.setattr(refit, "train_epoch", lambda *a: pytest.fail("Started training"))

    def refuse(*args):
        with pytest.raises(SystemExit) as error:
            refit.main(final_cli(out, *args))
        assert error.value.code != 0 and not out.exists()

    refuse("--seeds", "3")
    refuse("--train-stop", str(STOP + 1))
    saved = refit._saved_logits
    with monkeypatch.context() as patch:
        patch.setattr(refit, "_saved_logits", lambda *a: saved(*a) + 1)  # [N_val]
        refuse()
    for member, field, key in (("3", "threshold", "logit"), ("8", "platt", "slope"),
                               ("ensemble", "threshold", "calibrated_probability"),
                               ("ensemble", "platt", "intercept")):
        config, report = read(reference.run)
        locked = report["ensemble"] if member == "ensemble" else report["seeds"][member]
        locked[field][key] += 2e-9
        monkeypatch.setattr(refit, "_read_run", lambda path: (config, report))
        refuse()


def test_final_parity_failure_withholds_ensemble(final_cli, pipeline_root, monkeypatch):
    out = pipeline_root / "failed"
    parity = refit.reload_parity

    def fail(path, *args, **kwargs):
        result = parity(path, *args, **kwargs)
        if path.name == "seed_8.pt":
            result["passed"] = False
        return result

    monkeypatch.setattr(refit, "reload_parity", fail)
    assert refit.main(final_cli(out)) != 0
    report = _read(out / "comparison.json")
    assert set(report) == {"seeds"}
    assert [r["status"] for r in report["seeds"].values()] == ["success", "failed", "success"]
