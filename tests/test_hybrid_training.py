"""Synthetic CPU checks for validation selection, portable inference and the CLI."""

import json
import math
import warnings
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import expit
from torch import nn

from src.hybrid import checkpoint, metrics, train
from src.hybrid.data import DeviceTable
from src.hybrid.model import ModelConfig, build_model


pytestmark = pytest.mark.usefixtures("hybrid_seed")


def _small_model(table):
    return build_model(ModelConfig(
        n_num=table.x_num.size(1), cardinalities=table.cardinalities,
        arch="hybrid",
        unknown_p=0, dropout=0, step_dim=12, lstm_hidden=8, mlp_dims=(24, 16), head_dim=12,
    ))


def _strict_json(path):
    def invalid(value):
        pytest.fail(f"Non-finite JSON value {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid)


def test_threshold_matches_brute_force_with_tied_scores_and_f1():
    rng = np.random.default_rng(13)
    for _ in range(30):
        scores = rng.integers(-5, 6, 23).astype(np.float32)  # [N_val]
        labels = rng.integers(0, 2, len(scores))
        labels[:2] = [1, 0]
        candidates = []
        for threshold in np.unique(scores):
            accepted = scores >= threshold
            f1 = 2 * labels[accepted].sum() / (accepted.sum() + labels.sum())
            candidates.append((f1, threshold))
        _, high = max(candidates)
        lower = scores[scores < high]
        expected = (high + lower.max()) / 2 if lower.size else high
        assert metrics.tune_threshold(scores, labels) == expected
    # One prediction and four predictions both give 2/3. Prefer the former.
    assert metrics.tune_threshold([4, 3, 2, 1], [1, 0, 0, 1]) == 3.5
    assert metrics.tune_threshold([2, 2, 2], [0, 1, 0]) == 2
    adjacent = np.array([1, np.nextafter(np.float32(1), np.float32(2))], dtype=np.float32)
    midpoint = metrics.tune_threshold(adjacent, [0, 1])
    assert float(adjacent[0]) < midpoint < float(adjacent[1])
    assert metrics.evaluate(adjacent, [0, 1], midpoint, (1, 0))["f1"] == 1.0


def test_platt_recovery_ranking_and_failure_fallback(monkeypatch):
    rng = np.random.default_rng(123)
    scores = rng.normal(size=12000)  # [N_val]
    labels = rng.binomial(1, expit(1.7 * scores - 0.45))
    platt = metrics.fit_platt(scores, labels)
    np.testing.assert_allclose(platt, [1.7, -0.45], atol=0.08)
    probs = metrics.calibrated_probs(scores, platt)
    assert probs.dtype == np.float64
    np.testing.assert_array_equal(np.argsort(probs), np.argsort(scores))
    with pytest.warns(RuntimeWarning, match="non-positive"):
        assert metrics.fit_platt([1, 2, 3, 4], [1, 1, 0, 0]) == (1.0, 0.0)

    def broken_fit(*args, **kwargs):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(metrics, "minimize", broken_fit)
    with pytest.warns(RuntimeWarning, match="failed"):
        assert metrics.fit_platt(scores, labels) == (1.0, 0.0)


def test_report_uses_inclusive_threshold_and_two_probability_scales():
    scores = np.array([-2, -1, 0, 1, 2], dtype=np.float32)  # [N]
    labels = np.array([0, 1, 0, 1, 1])
    report = metrics.evaluate(scores, labels, 0.0, (1.5, -0.3))
    assert report["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
    assert report["precision"] == report["recall"] == report["f1"] == 2 / 3
    assert report["fraud_rate"] == 3 / 5
    assert report["threshold"] == {
        "logit": 0.0, "raw_probability": 0.5, "calibrated_probability": expit(-0.3),
    }
    assert report["pr_auc"] == pytest.approx((1 + 1 + 3 / 4) / 3)
    assert report["roc_auc"] == pytest.approx(5 / 6)
    for kind, z in (("raw", scores), ("calibrated", 1.5 * scores - 0.3)):
        p = expit(z)
        assert report[kind] == pytest.approx({
            "brier_score": np.mean((p - labels) ** 2),
            "log_loss": -np.log(np.where(labels, p, 1 - p)).mean(),
            "mean_predicted_probability": p.mean(),
        })
    assert "accuracy" not in json.dumps(report)
    extreme = metrics.evaluate([-1000, 1000], [1, 0], 0, (1, 0))
    assert extreme["raw"]["log_loss"] == 1000.0
    assert json.dumps(extreme, allow_nan=False)


def test_single_class_is_rejected_for_every_fit_and_evaluation(cpu_table):
    scores = np.zeros(5)
    labels = np.ones(5)
    for function in (metrics.tune_threshold, metrics.fit_platt, metrics.ranking_metrics):
        with pytest.raises(ValueError, match="both classes"):
            function(scores, labels)
    with pytest.raises(ValueError, match="both classes"):
        metrics.evaluate(scores, labels, 0, (1, 0))
    cpu_table.y[:280] = 0
    with pytest.raises(ValueError, match="both classes"):
        train.compute_pos_weight(cpu_table, "none")


def test_pos_weight_ignores_all_held_out_labels(cpu_table):
    for mode, expected in (("full", 9.0), ("sqrt", 3.0), ("none", 1.0)):
        for value in (0, 1):
            cpu_table.y[280:] = value
            assert train.compute_pos_weight(cpu_table, mode) == expected


def test_early_stopping_halves_every_two_bad_epochs_and_resets():
    assert train.EarlyStopping().patience == 8
    stop = train.EarlyStopping(patience=6)
    improvements, reductions = [], []
    scores = [0.4, 0.3, 0.4, 0.5, 0.2, 0.4, 0.5, 0.2, 0.1, 0.3, 0.7]
    for epoch, score in enumerate(scores, 1):
        if stop.step(score, epoch):
            improvements.append(epoch)
        if stop.halve_lr:
            reductions.append(epoch)
        if stop.should_stop:
            break
    assert epoch == 10 and stop.bad_epochs == 6
    assert stop.best_epoch == 4 and stop.best_score == 0.5
    assert improvements == [1, 4] and reductions == [3, 6, 8, 10]


def test_cosine_warmup_and_endpoint():
    # Four steps per epoch, then eight cosine updates after the warmup epoch.
    expected = {0: 0, 1: 0.25, 2: 0.5, 4: 1, 6: 0.505 + 0.495 / math.sqrt(2),
                8: 0.505, 10: 0.505 - 0.495 / math.sqrt(2), 12: 0.01}
    for step, factor in expected.items():
        assert train.cosine_lr_factor(step, 4, 3) == pytest.approx(factor)
    assert train.cosine_lr_factor(1, 1, 1) == 1


def test_member_loss_matches_individual_bce_and_head_gradients():
    features = torch.randn(5, 4, 128)  # [B, k, H]
    model = build_model(ModelConfig(3, (5,), tabm_k=4))
    targets = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.7))
    logits = model.output(features)  # [B, k]
    loss = train.member_loss(logits, targets, criterion)
    separate = torch.stack([criterion(member, targets) for member in logits.unbind(dim=1)])
    torch.testing.assert_close(loss, separate.mean())
    assert not torch.isclose(loss, criterion(logits.mean(dim=1), targets))
    loss.backward()
    original = [p.grad.clone() for p in model.output.parameters()]
    model.zero_grad()
    with torch.no_grad():
        model.output.bias[2] += 3
    train.member_loss(model.output(features), targets, criterion).backward()
    for before, param in zip(original, model.output.parameters()):
        assert not torch.equal(before[2], param.grad[2])
        assert torch.equal(before[[0, 1, 3]], param.grad[[0, 1, 3]])
    with pytest.raises(AssertionError):
        train.member_loss(logits, targets[:, None], criterion)


def test_adamw_decay_and_repeated_batch_learns(cpu_table):
    model = _small_model(cpu_table)
    optimizer = train.build_optimizer(model, lr=0.01)
    assert isinstance(optimizer, torch.optim.AdamW)
    decay = {
        id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]
    }
    for name, param in model.named_parameters():
        matrix = param.ndim == 2 and not name.startswith("embeddings.")
        assert decay[id(param)] == (0.02 if matrix else 0)
    batch = cpu_table.batch(torch.tensor([0, 9, 8, 19, 20, 29, 32, 39]))
    before = checkpoint.cpu_state(model)
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(25):
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.x_num, batch.x_cat, batch.gaps, batch.ages, batch.lengths)  # [B]
        loss = criterion(logits, batch.y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.4
    assert not torch.equal(before["output.weight"], model.output.weight)


def test_bf16_training_uses_fp32_loss_and_all_train_rows(cpu_table, monkeypatch):
    model = _small_model(cpu_table).eval()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(9.0))
    observed, rows = [], []
    gather = cpu_table.batch

    def track_batch(indices):
        rows.append(indices)
        return gather(indices)

    def check_loss(module, args):
        logits, targets = args
        assert model.training and logits.shape == targets.shape == (len(rows[-1]), 1)
        assert logits.dtype == targets.dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")

    monkeypatch.setattr(cpu_table, "batch", track_batch)
    criterion.register_forward_pre_hook(check_loss)
    model.step_projection[0].register_forward_hook(lambda _, args, out: observed.append(out.dtype))
    loss = train.train_epoch(
        model, cpu_table, train.build_optimizer(model), criterion,
        torch.Generator().manual_seed(13), 128, "bf16",
    )
    assert math.isfinite(loss) and observed == [torch.bfloat16] * 3
    assert torch.equal(torch.cat(rows).sort().values, torch.arange(280))
    assert not torch.equal(torch.cat(rows), torch.arange(280))
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_training_uses_member_loss_and_updates_both_lr_groups(cpu_table, monkeypatch):
    model = build_model(ModelConfig(
        cpu_table.x_num.size(1), cpu_table.cardinalities, tabm_k=3,
        step_dim=8, lstm_hidden=8, mlp_dims=(16,), head_dim=8,
    ))
    optimizer = train.build_optimizer(model)
    calls, rates = [], []
    original = train.member_loss

    def observe(logits, y, criterion):
        assert logits.shape == (70, 3) and y.shape == (70,)
        loss = original(logits, y, criterion)
        calls.append(loss.detach())
        rates.append([g["lr"] for g in optimizer.param_groups])
        return loss

    monkeypatch.setattr(train, "member_loss", observe)
    actual = train.train_epoch(
        model, cpu_table, optimizer, nn.BCEWithLogitsLoss(), torch.Generator().manual_seed(2),
        70, "fp32", lambda step: 0.001 * train.cosine_lr_factor(step, 4, 3),
    )
    assert rates == [[lr, lr] for lr in (0.00025, 0.0005, 0.00075, 0.001)]
    assert actual == pytest.approx(torch.stack(calls).mean().item())


def test_nonfinite_training_loss_fails_after_the_epoch(cpu_table):
    model = _small_model(cpu_table)
    cpu_table.x_num[0, 0] = float("nan")
    optimizer = train.build_optimizer(model)
    steps = []
    optimizer.register_step_post_hook(lambda *args: steps.append(1))
    with pytest.raises(FloatingPointError, match="Non-finite"):
        train.train_epoch(
            model, cpu_table, optimizer, nn.BCEWithLogitsLoss(),
            torch.Generator().manual_seed(5), 100, "fp32",
        )
    assert len(steps) == 3  # The partial batch is included.


def test_large_cpu_parity_sample_keeps_rare_short_histories():
    rows = torch.arange(100, 8292)  # [N_val]
    lengths = torch.full((8300,), 16, dtype=torch.int64)  # [N]
    lengths[101] = 1  # Outside a uniformly spaced sample starting at row 100.
    sampled = checkpoint._cpu_parity_rows(rows, lengths, 16)
    assert len(sampled) == len(sampled.unique()) == 4096
    assert sampled.min() >= 100 and sampled.max() < 8292
    assert (sampled == 101).any()


def test_cross_device_parity_uses_cpu_metadata_and_restores_precision(cpu_table, monkeypatch):
    # Simulate device selection and predictions. All tensors stay on the CPU.
    monkeypatch.setattr(DeviceTable, "device", property(lambda _: torch.device("cuda")))
    matmul, cudnn, rnn, conv = (SimpleNamespace(fp32_precision="tf32") for _ in range(4))
    cudnn.rnn, cudnn.conv = rnn, conv
    backends = SimpleNamespace(cuda=SimpleNamespace(matmul=matmul), cudnn=cudnn)
    monkeypatch.setattr(checkpoint, "torch", SimpleNamespace(backends=backends))
    original, same_device, cpu = object(), object(), object()
    saved = {"threshold": {"logit": 0.0}, "platt": {"slope": 1.0, "intercept": 0.0}}
    logits = np.linspace(-1, 1, 60, dtype=np.float32)  # [N_val]
    logits[0] = -0.0004

    def load(path, device):
        return (cpu, saved) if str(device) == "cpu" else (same_device, {})

    def predict(model, table, rows, batch_size):
        expected = "tf32" if model is same_device else "ieee"
        assert all(b.fp32_precision == expected for b in (matmul, cudnn, rnn, conv))
        assert torch.equal(rows, table.split_rows("val"))
        result = logits.copy()
        if model is cpu:
            result[0] = 0.0004  # A permissible decision change near the threshold.
        return result

    monkeypatch.setattr(checkpoint, "load_checkpoint", load)
    monkeypatch.setattr(checkpoint, "predict_logits", predict)
    for intercept in (0.0, 1.0):
        saved["platt"]["intercept"] = intercept
        report = checkpoint.reload_parity(
            Path("synthetic.pt"), original, cpu_table, 0.0, (1.0, 0.0), validation_logits=logits
        )
        assert report["passed"] == (intercept == 0.0)
        assert report["cpu_max_logit_diff"] == pytest.approx(0.0008)
        assert report["decision_mismatches"] == 0
        assert all(b.fp32_precision == "tf32" for b in (matmul, cudnn, rnn, conv))


def test_reload_uses_saved_model_calibration_and_decision_rule(cpu_table, pipeline_root):
    table = cpu_table
    model = _small_model(table)
    rows = table.split_rows("val")
    seen = []

    def observe(module, args):
        seen.append((
            module.training, torch.is_inference_mode_enabled(), torch.is_autocast_enabled("cpu")
        ))

    handle = model.register_forward_pre_hook(observe)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = checkpoint.predict_logits(model, table, rows, 21)  # [N_val]
    handle.remove()
    assert seen == [(False, True, False)] * 3
    threshold, platt = float(np.median(logits)), (1.6, -0.3)
    report = metrics.evaluate(logits, table.y[rows].numpy(), threshold, platt)
    meta = {
        "threshold": report["threshold"], "platt": {"slope": 1.6, "intercept": -0.3},
        "feature_schema": table.schema, "schema_sha256": table.schema_sha256,
        "validation": report, "seed": 13, "best_epoch": 1, "git_commit": None,
        "pos_weight_mode": "full", "pos_weight": 9.0,
    }
    path = pipeline_root / "check.pt"
    checkpoint.save_checkpoint(path, model, meta)
    raw = torch.load(path, weights_only=True, map_location="cpu")
    assert all(t.device.type == "cpu" for t in raw["state_dict"].values())
    assert raw["model_config"] == asdict(model.config)
    assert raw["time_gap_scale"] == math.log1p(30 * 86400)
    assert raw["torch_version"] == str(torch.__version__)
    assert raw["numeric_columns"] == list(table.numeric_columns)
    assert raw["sequence_key"] == "uid" and raw["drop_groups"] == []
    loaded, saved = checkpoint.load_checkpoint(path)
    assert not loaded.training and loaded.config == model.config
    assert {key: saved[key] for key in meta} == meta
    after = checkpoint.predict_logits(loaded, table, rows, 21)
    np.testing.assert_array_equal(logits, after, strict=True)
    saved_platt = (saved["platt"]["slope"], saved["platt"]["intercept"])
    probabilities = metrics.calibrated_probs(after, saved_platt)
    np.testing.assert_array_equal(probabilities, metrics.calibrated_probs(logits, platt))
    np.testing.assert_array_equal(after >= saved["threshold"]["logit"], logits >= threshold)
    np.testing.assert_array_equal(
        probabilities >= saved["threshold"]["calibrated_probability"], logits >= threshold
    )
    parity = checkpoint.reload_parity(path, model, table, threshold, platt, 21)
    assert parity["passed"] and parity["cpu_rows"] == parity["same_device_rows"] == 60
    assert parity["cpu_short_rows"] == 4
    assert parity["cpu_max_logit_diff"] == parity["cpu_max_calibrated_probability_diff"] == 0
    for field, wrong in (("numeric_columns", raw["numeric_columns"][::-1]),
                         ("sequence_key", "invalid"), ("format_version", 2)):
        invalid = pipeline_root / f"bad_{field}.pt"
        torch.save({**raw, field: wrong}, invalid)
        with pytest.raises(ValueError, match=field):
            checkpoint.load_checkpoint(invalid)
    wrong_key = pipeline_root / "wrong_key.pt"
    torch.save({**raw, "sequence_key": "broad"}, wrong_key)
    with pytest.raises(ValueError, match="selection"):
        checkpoint.reload_parity(wrong_key, model, table, threshold, platt, validation_logits=logits)
    for key in ("state_dict", "platt", "threshold", "nonfinite"):
        altered = torch.load(path, weights_only=True, map_location="cpu")
        if key == "state_dict":
            altered[key]["output.bias"] += 1
        elif key == "platt":
            altered[key]["intercept"] += 2
        elif key == "threshold":
            altered[key]["logit"] += 2
        else:
            altered["state_dict"]["output.bias"].fill_(float("nan"))
        bad_path = pipeline_root / f"bad_{key}.pt"
        torch.save(altered, bad_path)
        result = checkpoint.reload_parity(bad_path, model, table, threshold, platt, 21)
        assert not result["passed"]
        if key == "state_dict":
            assert result["same_device_max_logit_diff"] > 0.9
        elif key == "platt":
            assert result["cpu_max_calibrated_probability_diff"] > 0.001
        elif key == "threshold":
            assert result["decision_mismatches"] > 0
        else:
            assert result["cpu_max_logit_diff"] is None
            assert json.dumps(result, allow_nan=False)


def test_checkpoint_atomic_failure_leaves_no_partial_file(cpu_table, pipeline_root, monkeypatch):
    def fail_save(payload, stream):
        stream.write(b"partial")
        raise OSError("write failed")

    path = pipeline_root / "interrupted.pt"
    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="write failed"):
        checkpoint.save_checkpoint(path, _small_model(cpu_table), {})
    assert not path.exists() and not list(pipeline_root.glob("*.tmp"))


@pytest.fixture(scope="session")
def synthetic_commit():
    # All CLI cases run against the same checkout. Resolve it once per suite.
    return train._git_commit()


@pytest.fixture
def cli(short_pipeline, pipeline_root, synthetic_commit, monkeypatch):
    monkeypatch.setattr(train, "_git_commit", lambda: synthetic_commit)

    def arguments(name, *extra):
        return [
            "--data-dir", str(short_pipeline), "--out-dir", str(pipeline_root), "--run-name", name,
            "--epochs", "1", "--device", "cpu", "--precision", "fp32",
            *extra,
        ]

    return arguments


def test_scripted_validation_restores_best_weights_and_updates_both_learning_rates(
    cli, cpu_table, pipeline_root, monkeypatch
):
    # Exercise the loop with scripted updates. No training steps run in this test.
    args = train._parse_args(cli("scripted", "--epochs", "11", "--schedule", "plateau",
                                 "--patience", "6"))
    model = _small_model(cpu_table)
    rates = []
    scores = iter([0.2, 0.2, 0.1, 0.4, 0.3, 0.2, 0.4, 0.2, 0.3, 0.1, 1.0])

    @torch.no_grad()
    def scripted_epoch(net, table, optimizer, *unused):
        rates.append([group["lr"] for group in optimizer.param_groups])
        net.output.bias.fill_(len(rates))
        return 0.5

    def validation(net, table, rows, batch_size):
        assert torch.equal(rows, table.split_rows("val"))
        return np.full(len(rows), net.output.bias.item(), dtype=np.float32)  # [N_val]

    def scripted_scores(logits, labels):
        assert np.all(logits == len(rates))
        np.testing.assert_array_equal(labels, cpu_table.y[280:340].numpy())
        return {"pr_auc": next(scores), "roc_auc": 0.5}

    monkeypatch.setattr(train, "train_epoch", scripted_epoch)
    monkeypatch.setattr(train, "predict_logits", validation)
    monkeypatch.setattr(train, "ranking_metrics", scripted_scores)
    with train._seed_log(pipeline_root / "train.log") as log:
        epoch, logits = train._fit(
            model, cpu_table, args, 9.0, torch.Generator().manual_seed(13), pipeline_root, log
        )
    assert epoch == 4 and model.output.bias.item() == 4 and np.all(logits == 4)
    expected = [1e-3] * 3 + [5e-4] * 3 + [2.5e-4] * 2 + [1.25e-4] * 2
    assert rates == [[lr, lr] for lr in expected]
    history = (pipeline_root / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["lr"] for line in history] == expected


def test_cosine_schedule_uses_global_steps_in_fit(cli, cpu_table, pipeline_root, monkeypatch):
    # No parameter updates. Exercise warmup, a partial batch, and decay across epochs.
    args = train._parse_args(cli("cosine", "--epochs", "3", "--batch-size", "150"))
    rates = []

    def scripted_epoch(model, table, optimizer, criterion, generator, size, precision, schedule):
        assert size == 150
        for step in (1, 2):
            rates.append(schedule(step))
            for group in optimizer.param_groups:
                group["lr"] = rates[-1]
        return 0.25

    monkeypatch.setattr(train, "train_epoch", scripted_epoch)
    monkeypatch.setattr(train, "predict_logits", lambda *args: np.zeros(60, dtype=np.float32))
    with train._seed_log(pipeline_root / "cosine.log") as log:
        best, _ = train._fit(_small_model(cpu_table), cpu_table, args, 1.0,
                             torch.Generator().manual_seed(0), pipeline_root, log)
    assert best == 1
    expected = np.array([0.5, 1, 0.505 + 0.495 / math.sqrt(2), 0.505,
                         0.505 - 0.495 / math.sqrt(2), 0.01])
    np.testing.assert_allclose(rates, args.lr * expected)
    history = (pipeline_root / "history.jsonl").read_text(encoding="utf-8").splitlines()
    np.testing.assert_allclose([json.loads(line)["lr"] for line in history], rates[1::2])


def test_two_seed_cli_strict_outputs_and_no_test_access(cli, pipeline_root, monkeypatch):
    loads = []
    load = DeviceTable.load
    gather = DeviceTable.batch

    def once(path, device, *args):
        loads.append(path)
        return load(path, device, *args)

    def no_test(table, rows):
        assert (rows < 85).all()
        return gather(table, rows)

    labels = train._labels

    def no_test_labels(table, split):
        assert split != "test"
        return labels(table, split)

    run = pipeline_root / "baseline"
    train_seed = train.train_seed

    def observe_seed(seed, *args):
        if seed == 14:
            assert (run / "seed_13" / "predictions.npz").is_file()
            assert "ensemble" not in _strict_json(run / "comparison.json")
        return train_seed(seed, *args)

    monkeypatch.setattr(train, "train_seed", observe_seed)
    monkeypatch.setattr(DeviceTable, "load", staticmethod(once))
    monkeypatch.setattr(DeviceTable, "batch", no_test)
    monkeypatch.setattr(train, "_labels", no_test_labels)
    assert train.main(cli("baseline", "--seeds", "13", "14", "--tabm-k", "4")) == 0
    assert len(loads) == 1
    config, comparison = _strict_json(run / "config.json"), _strict_json(run / "comparison.json")
    assert {p.name for p in run.iterdir()} == {
        "config.json", "comparison.json", "checkpoints", "seed_13", "seed_14",
    }
    assert config["arguments"]["seeds"] == [13, 14]
    assert config["gpu_name"] is None and config["versions"]["torch"] == str(torch.__version__)
    schema = json.loads((loads[0] / "feature_schema.json").read_bytes())
    assert config["model_config"]["cardinalities"] == [
        spec["cardinality"] for spec in schema["categorical"]["columns"]
    ]
    assert config["model_config"]["n_num"] == 33
    assert not config["arguments"]["evaluate_test"]
    assert set(comparison["seeds"]) == {"13", "14"}
    assert "test" not in comparison["mean"] and "test" not in comparison["std"]
    validation_ap = {}
    seed_logits = []
    for seed in (13, 14):
        seed_dir = run / f"seed_{seed}"
        assert {p.name for p in seed_dir.iterdir()} == {
            "train.log", "metrics.json", "history.jsonl", "predictions.npz",
        }
        result = _strict_json(seed_dir / "metrics.json")
        assert result == comparison["seeds"][str(seed)]
        assert result["status"] == "success" and result["best_epoch"] == 1
        assert result["parity"]["passed"] and result["parity"]["same_device_rows"] == 15
        assert result["peak_gpu_memory_bytes"] == 0 and result["seconds"] > 0
        assert "test" not in result
        validation_ap[seed] = result["validation"]["pr_auc"]
        history = _strict_json(seed_dir / "history.jsonl")  # Exactly one epoch.
        assert history["train_loss"] > 0 and history["val_pr_auc"] == validation_ap[seed]
        assert history["val_roc_auc"] == result["validation"]["roc_auc"]
        assert history["val_log_loss"] == result["validation"]["raw"]["log_loss"]
        assert history["lr"] == 1e-3 and history["seconds"] > 0
        assert "val_pr_auc" in (seed_dir / "train.log").read_text(encoding="utf-8")
        with np.load(seed_dir / "predictions.npz", allow_pickle=False) as predictions:
            assert set(predictions.files) == {"val_rows", "val_logits"}
            np.testing.assert_array_equal(predictions["val_rows"], np.arange(70, 85))
            assert predictions["val_logits"].dtype == np.float32
            assert predictions["val_logits"].shape == (15,)
            seed_logits.append(predictions["val_logits"])
        _, saved = checkpoint.load_checkpoint(run / "checkpoints" / f"seed_{seed}.pt")
        assert saved["seed"] == seed and saved["best_epoch"] == 1
        assert saved["schema_sha256"] == config["schema_sha256"]
        assert saved["git_commit"] == config["git_commit"]
        assert saved["feature_schema"] == schema
        assert saved["validation"] == result["validation"]
        assert saved["threshold"] == result["validation"]["threshold"]
        assert saved["platt"] == result["platt"]
        assert saved["pos_weight_mode"] == "none" and saved["pos_weight"] == 1.0
        assert saved["model_config"]["tabm_k"] == 4
        assert saved["numeric_columns"] == schema["numeric"]["columns"]
        assert saved["drop_groups"] == [] and saved["sequence_key"] == "uid"
    assert comparison["best_seed"] == max(validation_ap, key=validation_ap.get)
    values = list(validation_ap.values())
    assert comparison["mean"]["validation"]["pr_auc"] == pytest.approx(np.mean(values))
    assert comparison["std"]["validation"]["pr_auc"] == pytest.approx(np.std(values, ddof=1))
    ensemble = comparison["ensemble"]
    assert ensemble["member_checkpoints"] == ["checkpoints/seed_13.pt", "checkpoints/seed_14.pt"]
    assert "test" not in ensemble
    mean = np.stack(seed_logits).mean(axis=0)  # [N_val]
    y = np.load(loads[0] / "y.npy")[70:85]
    threshold = metrics.tune_threshold(mean, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        platt = metrics.fit_platt(mean, y)
    assert ensemble["threshold"]["logit"] == threshold
    assert ensemble["platt"] == {"slope": platt[0], "intercept": platt[1]}
    assert ensemble["validation"] == metrics.evaluate(mean, y, threshold, platt)


def test_test_label_changes_affect_only_test_metrics(cli, pipeline_root, monkeypatch):
    options = ("--seeds", "21", "--evaluate-test", "--no-time-gaps", "--pos-weight-mode", "sqrt",
               "--arch", "hybrid", "--sequence-key", "broad", "--schedule", "plateau")
    load = DeviceTable.load
    test_calls = []
    predict = train.predict_logits

    def count_predictions(model, table, rows, batch_size):
        if (rows >= 85).any():
            test_calls.append(rows.clone())
            run = pipeline_root / ("original" if len(test_calls) == 1 else "changed")
            assert (run / "checkpoints" / "seed_21.pt").is_file()
            frozen = _strict_json(run / "comparison.json")["ensemble"]
            assert "threshold" in frozen and "platt" in frozen and "test" not in frozen
        return predict(model, table, rows, batch_size)

    def flip_test(path, device, *args):
        table = load(path, device, *args)
        table.y[85:] = 1 - table.y[85:]
        return table

    monkeypatch.setattr(train, "predict_logits", count_predictions)
    assert train.main(cli("original", *options)) == 0
    monkeypatch.setattr(DeviceTable, "load", staticmethod(flip_test))
    assert train.main(cli("changed", *options)) == 0
    assert len(test_calls) == 2
    assert all(torch.equal(rows, torch.arange(85, 100)) for rows in test_calls)
    original, changed = (pipeline_root / name for name in ("original", "changed"))
    ensembles = [_strict_json(p / "comparison.json")["ensemble"] for p in (original, changed)]
    assert ensembles[0].pop("test") != ensembles[1].pop("test")
    assert ensembles[0] == ensembles[1]
    before, after = (_strict_json(p / "seed_21" / "metrics.json") for p in (original, changed))
    assert before.pop("test") != after.pop("test")
    for result in (before, after):
        result.pop("seconds")
        assert result["pos_weight"] == 3.0
    assert before == after
    checkpoints = [checkpoint.load_checkpoint(p / "checkpoints" / "seed_21.pt")
                   for p in (original, changed)]
    (model_a, meta_a), (model_b, meta_b) = checkpoints
    assert meta_a == meta_b and not model_a.config.use_time_gaps
    assert meta_a["arch"] == "hybrid" and meta_a["sequence_key"] == "broad"
    for name, tensor in model_a.state_dict().items():
        assert torch.equal(tensor, model_b.state_dict()[name])
    with (np.load(original / "seed_21" / "predictions.npz") as first,
          np.load(changed / "seed_21" / "predictions.npz") as second):
        assert set(first.files) == {"val_rows", "val_logits", "test_rows", "test_logits"}
        for key in first.files:
            np.testing.assert_array_equal(first[key], second[key], strict=True)
        np.testing.assert_array_equal(first["test_rows"], np.arange(85, 100))
        assert first["test_logits"].dtype == np.float32


def test_optional_ensemble_evaluation_uses_only_frozen_choices(cpu_table, pipeline_root, monkeypatch):
    scores = {"a": np.linspace(-2, 3, 60), "b": np.linspace(0, -3, 60)}
    rule = {"threshold": {"logit": 0.3}, "platt": {"slope": 1.4, "intercept": 0.2}}
    ensemble = {
        "member_checkpoints": ["a.pt", "b.pt"], "threshold": {"logit": -0.2},
        "platt": {"slope": 1.8, "intercept": -0.3},
    }
    results = {"a": {}, "b": {}}
    for name in results:
        (pipeline_root / f"seed_{name}").mkdir()

    def predict(model, table, rows, batch_size):
        assert torch.equal(rows, torch.arange(340, 400))
        return scores[model]

    monkeypatch.setattr(train, "predict_logits", predict)
    monkeypatch.setattr(train, "load_checkpoint", lambda path, device: (path.stem, rule))
    for name in ("tune_threshold", "fit_platt"):
        monkeypatch.setattr(train, name, lambda *args: pytest.fail("Fitting on held-out labels"))
    train._evaluate_test(pipeline_root, cpu_table, 60, results, ensemble)
    labels = cpu_table.y[340:].numpy()
    average = (scores["a"] + scores["b"]) / 2  # [N_test] synthetic only
    assert ensemble["test"] == metrics.evaluate(average, labels, -0.2, (1.8, -0.3))
    for key in scores:
        assert results[key]["test"] == metrics.evaluate(scores[key], labels, 0.3, (1.4, 0.2))


@pytest.mark.parametrize(("arch", "key", "k", "dim", "dropped"), [
    ("hybrid", "uid", 1, 0, ("causal_uid", "causal_broad")),
    ("resattn", "broad", 16, 0, ("amount",)),
    ("resattn", "broad", 16, 4, ("causal_uid", "cyclical")),
])
def test_cli_ablation_checkpoint_and_padded_inference(
    cli, pipeline_root, short_pipeline, arch, key, k, dim, dropped,
):
    args = cli("ablate", "--arch", arch, "--sequence-key", key,
               "--tabm-k", str(k), "--plr-dim", str(dim), "--drop-groups", *dropped)
    assert train.main(args) == 0
    run = pipeline_root / "ablate"
    result = _strict_json(run / "comparison.json")
    assert result["std"]["validation"]["pr_auc"] is None
    assert result["seeds"]["13"]["parity"]["passed"]
    assert result["ensemble"]["validation"] == result["seeds"]["13"]["validation"]
    table = DeviceTable.load(short_pipeline, torch.device("cpu"), key, dropped)
    model, saved = checkpoint.load_checkpoint(run / "checkpoints" / "seed_13.pt", "cpu")
    assert saved["format_version"] == 3 and not model.training
    assert saved["arch"] == arch == model.config.arch
    assert saved["sequence_key"] == key and saved["drop_groups"] == list(dropped)
    assert saved["numeric_columns"] == list(table.numeric_columns)
    groups = table.schema["numeric"]["groups"]
    removed = set(sum((groups[group] for group in dropped), []))
    assert set(saved["dropped_columns"]) == removed
    assert not removed.intersection(saved["numeric_columns"])
    assert model.config.n_num == len(saved["numeric_columns"]) == table.x_num.size(1)
    assert (model.config.tabm_k, model.config.plr_dim) == (k, dim)
    assert (model.config.plr_frequencies, model.config.plr_sigma) == (16, 0.1)
    assert model.config.plr_indices == (table.plr_indices if dim else ())
    if dim:
        broken = torch.load(run / "checkpoints" / "seed_13.pt", map_location="cpu", weights_only=True)
        broken["model_config"]["plr_indices"] = model.config.plr_indices[::-1]
        bad_path = pipeline_root / "bad_plr.pt"
        torch.save(broken, bad_path)
        with pytest.raises(ValueError, match="PLR"):
            checkpoint.load_checkpoint(bad_path)
    batch = table.batch(table.split_rows("val"))
    pad = torch.arange(16) >= batch.lengths[:, None]
    assert pad.any()
    with torch.no_grad():
        inputs = (batch.x_num, batch.x_cat, batch.gaps, batch.ages, batch.lengths)
        logits = model(*inputs)  # [N_val]
        assert torch.equal(logits, model.forward_members(*inputs).mean(dim=1))
        batch.x_num[pad], batch.x_cat[pad] = float("nan"), 987654
        batch.gaps[pad], batch.ages[pad] = -999, 1e12
        assert torch.equal(logits, model(*inputs))
    with np.load(run / "seed_13" / "predictions.npz", allow_pickle=False) as predictions:
        np.testing.assert_array_equal(logits.numpy(), predictions["val_logits"])
        platt = result["seeds"]["13"]["platt"]
        np.testing.assert_array_equal(
            metrics.calibrated_probs(logits.numpy(), (saved["platt"]["slope"], saved["platt"]["intercept"])),
            metrics.calibrated_probs(predictions["val_logits"], (platt["slope"], platt["intercept"])),
        )


def test_cli_guardrails_precede_data_and_training(cli, pipeline_root, monkeypatch, capsys):
    monkeypatch.chdir(pipeline_root)
    args = train._parse_args(["--device", "cpu"])
    root = Path(__file__).resolve().parents[1]
    assert args.data_dir == root / "artifacts" / "v3" and args.out_dir == root / "runs"
    assert (args.epochs, args.patience, args.batch_size) == (25, 8, 2048)
    assert (args.arch, args.sequence_key, args.drop_groups) == ("resattn", "uid", [])
    assert (args.feature_dropout, args.dropout, args.unknown_p) == (0.1, 0.35, 0.02)
    assert (args.schedule, args.weight_decay, args.pos_weight_mode) == ("cosine", 0.02, "none")
    assert (args.tabm_k, args.plr_dim, args.plr_frequencies, args.plr_sigma) == (1, 0, 16, 0.1)
    assert args.precision == "bf16" and not args.no_time_gaps
    monkeypatch.setattr(DeviceTable, "load", lambda *args: pytest.fail("loaded data"))
    monkeypatch.setattr(train, "train_seed", lambda *args: pytest.fail("started training"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    (pipeline_root / "existing").mkdir()
    for argv, message in (
        (cli("existing"), "already exists"),
        (cli("duplicate", "--seeds", "7", "7"), "Duplicate seeds"),
        (cli("gpu", "--device", "cuda"), "unavailable"),
        (cli("bad", "--arch", "hybrid", "--tabm-k", "16"), "resattn"),
        (cli("bad", "--arch", "hybrid", "--plr-dim", "4"), "resattn"),
        (cli("bad", "--tabm-k", "0"), "dimensions"),
        (cli("bad", "--plr-frequencies", "0"), "dimensions"),
        (cli("bad", "--feature-dropout", "1"), "feature-dropout"),
        (cli("bad", "--plr-sigma", "nan"), "plr-sigma"),
        (cli("bad", "--drop-groups", "amount", "amount"), "Duplicate"),
        (cli("bad", "--out-dir", str(root / "Member_03_Preprocessing" / "artifacts")), "v1"),
        (cli("bad", "--out-dir", str(root / "Member_04_Sequence_Engineering" / "artifacts")), "v1"),
        (cli("bad", "--out-dir", str(root / "artifacts" / "v2")), "v2"),
    ):
        with pytest.raises(SystemExit) as error:
            train.main(argv)
        assert error.value.code != 0 and message in capsys.readouterr().err
    assert not (pipeline_root / "duplicate").exists() and not (pipeline_root / "gpu").exists()


def test_failed_seeds_are_recorded_and_excluded_without_stopping(cli, pipeline_root, monkeypatch):
    run = pipeline_root / "recovery"
    original = train.train_seed
    parity = train.reload_parity

    def fail_first(seed, *args):
        if seed == 11:
            raise RuntimeError("deliberate failure")
        report = _strict_json(run / "comparison.json")
        assert report["best_seed"] is None and report["mean"] == {}
        return original(seed, *args)

    def fail_second(path, *args, **kwargs):
        result = parity(path, *args, **kwargs)
        if path.name == "seed_12.pt":
            result.update(passed=False, cpu_max_logit_diff=0.2)
        return result

    monkeypatch.setattr(train, "train_seed", fail_first)
    monkeypatch.setattr(train, "reload_parity", fail_second)
    assert train.main(cli("recovery", "--seeds", "11", "12", "13", "--evaluate-test")) != 0
    report = _strict_json(run / "comparison.json")
    first, second, third = (report["seeds"][str(i)] for i in (11, 12, 13))
    assert first["status"] == "failed" and "deliberate failure" in first["error"]
    assert "deliberate failure" in (run / "seed_11" / "train.log").read_text(encoding="utf-8")
    assert second["status"] == "failed" and not second["parity"]["passed"]
    assert second["parity"]["cpu_max_logit_diff"] == 0.2
    assert (run / "checkpoints" / "seed_12.pt").is_file()
    assert (run / "seed_12" / "predictions.npz").is_file()
    assert third["status"] == "success" and report["best_seed"] == 13
    assert report["mean"]["validation"] == third["validation"]
    assert report["std"]["validation"]["pr_auc"] is None
    assert "ensemble" not in report and "test" not in third


def test_best_seed_ignores_even_opposite_test_ranking():
    report = train.comparison({
        "13": {"seed": 13, "status": "success",
               "validation": {"pr_auc": 0.9}, "test": {"pr_auc": 0.1}},
        "14": {"seed": 14, "status": "success",
               "validation": {"pr_auc": 0.7}, "test": {"pr_auc": 1.0}},
    })
    assert report["best_seed"] == 13
