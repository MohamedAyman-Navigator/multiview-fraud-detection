"""Synthetic CPU checks for validation selection, portable inference and the CLI."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import expit
from torch import nn

from Member_04_Sequence_Engineering import sequence_eng
from src.hybrid import checkpoint, metrics, train
from src.hybrid.data import DeviceTable
from src.hybrid.model import HybridMLPLSTM, ModelConfig


pytestmark = pytest.mark.usefixtures("hybrid_seed")


def _small_model(table):
    return HybridMLPLSTM(ModelConfig(
        n_num=table.x_num.size(1), cardinalities=table.cardinalities,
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
    stop = train.EarlyStopping()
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


def test_adamw_decay_and_repeated_batch_learns(cpu_table):
    model = _small_model(cpu_table)
    optimizer = train.build_optimizer(model, lr=0.01)
    assert isinstance(optimizer, torch.optim.AdamW)
    decay = {
        id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]
    }
    for name, param in model.named_parameters():
        matrix = param.ndim == 2 and not name.startswith("embeddings.")
        assert decay[id(param)] == (0.01 if matrix else 0)
    batch = cpu_table.batch(torch.tensor([0, 9, 8, 19, 20, 29, 32, 39]))
    before = checkpoint.cpu_state(model)
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(25):
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.x_num, batch.x_cat, batch.gaps, batch.lengths)  # [B]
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
        assert model.training and logits.shape == targets.shape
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
    lengths = torch.full((8300,), 5, dtype=torch.int64)  # [N]
    lengths[101] = 1  # Outside a uniformly spaced sample starting at row 100.
    sampled = checkpoint._cpu_parity_rows(rows, lengths, 5)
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


def test_reload_uses_saved_model_calibration_and_decision_rule(
    transactions, run_preprocessing, pipeline_root
):
    synthetic = transactions.copy()
    synthetic.loc[280:283, "card1"] = 999  # Ensure short validation histories exist.
    data_dir = run_preprocessing(synthetic)
    sequence_eng.run(data_dir)
    table = DeviceTable.load(data_dir, torch.device("cpu"))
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


@pytest.fixture
def cli(pipeline, pipeline_root):
    def arguments(name, *extra):
        return [
            "--data-dir", str(pipeline), "--out-dir", str(pipeline_root), "--run-name", name,
            "--epochs", "1", "--device", "cpu", "--precision", "fp32",
            *extra,
        ]

    return arguments


def test_scripted_validation_restores_best_weights_and_updates_both_learning_rates(
    cli, cpu_table, pipeline_root, monkeypatch
):
    # Exercise the loop with scripted updates. No training steps run in this test.
    args = train._parse_args(cli("scripted", "--epochs", "11"))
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


def test_two_seed_cli_strict_outputs_and_no_test_access(cli, pipeline_root, monkeypatch):
    loads = []
    load = DeviceTable.load
    gather = DeviceTable.batch

    def once(path, device):
        loads.append(path)
        return load(path, device)

    def no_test(table, rows):
        assert (rows < 340).all()
        return gather(table, rows)

    monkeypatch.setattr(DeviceTable, "load", staticmethod(once))
    monkeypatch.setattr(DeviceTable, "batch", no_test)
    assert train.main(cli("baseline", "--seeds", "13", "14")) == 0
    assert len(loads) == 1
    run = pipeline_root / "baseline"
    config, comparison = _strict_json(run / "config.json"), _strict_json(run / "comparison.json")
    assert {p.name for p in run.iterdir()} == {
        "config.json", "comparison.json", "checkpoints", "seed_13", "seed_14",
    }
    assert config["arguments"]["seeds"] == [13, 14]
    assert config["gpu_name"] is None and config["versions"]["torch"] == str(torch.__version__)
    assert config["model_config"]["cardinalities"] == [8, 6]
    assert config["model_config"]["n_num"] == 8
    assert not config["arguments"]["evaluate_test"]
    assert set(comparison["seeds"]) == {"13", "14"}
    assert "test" not in comparison["mean"] and "test" not in comparison["std"]
    validation_ap = {}
    for seed in (13, 14):
        seed_dir = run / f"seed_{seed}"
        assert {p.name for p in seed_dir.iterdir()} == {
            "train.log", "metrics.json", "history.jsonl", "predictions.npz",
        }
        result = _strict_json(seed_dir / "metrics.json")
        assert result == comparison["seeds"][str(seed)]
        assert result["status"] == "success" and result["best_epoch"] == 1
        assert result["parity"]["passed"] and result["parity"]["same_device_rows"] == 60
        assert result["peak_gpu_memory_bytes"] == 0 and result["seconds"] > 0
        assert "test" not in result
        validation_ap[seed] = result["validation"]["pr_auc"]
        history = _strict_json(seed_dir / "history.jsonl")  # Exactly one epoch.
        assert history["train_loss"] > 0 and history["val_pr_auc"] == validation_ap[seed]
        assert history["val_roc_auc"] == result["validation"]["roc_auc"]
        assert history["lr"] == 1e-3 and history["seconds"] > 0
        assert "val_pr_auc" in (seed_dir / "train.log").read_text(encoding="utf-8")
        with np.load(seed_dir / "predictions.npz", allow_pickle=False) as predictions:
            assert set(predictions.files) == {"val_rows", "val_logits"}
            np.testing.assert_array_equal(predictions["val_rows"], np.arange(280, 340))
            assert predictions["val_logits"].dtype == np.float32
            assert predictions["val_logits"].shape == (60,)
        _, saved = checkpoint.load_checkpoint(run / "checkpoints" / f"seed_{seed}.pt")
        assert saved["seed"] == seed and saved["best_epoch"] == 1
        assert saved["schema_sha256"] == config["schema_sha256"]
        assert saved["git_commit"] == config["git_commit"]
        schema = json.loads((loads[0] / "feature_schema.json").read_bytes())
        assert saved["feature_schema"] == schema
        assert saved["validation"] == result["validation"]
        assert saved["threshold"] == result["validation"]["threshold"]
        assert saved["platt"] == result["platt"]
        assert saved["pos_weight_mode"] == "full" and saved["pos_weight"] == 9.0
    assert comparison["best_seed"] == max(validation_ap, key=validation_ap.get)
    values = list(validation_ap.values())
    assert comparison["mean"]["validation"]["pr_auc"] == pytest.approx(np.mean(values))
    assert comparison["std"]["validation"]["pr_auc"] == pytest.approx(np.std(values))


def test_test_label_changes_affect_only_test_metrics(cli, pipeline_root, monkeypatch):
    options = ("--seeds", "21", "--evaluate-test", "--no-time-gaps", "--pos-weight-mode", "sqrt")
    load = DeviceTable.load
    test_calls = []
    predict = train.predict_logits

    def count_predictions(model, table, rows, batch_size):
        if (rows >= 340).any():
            test_calls.append(rows.clone())
            assert (pipeline_root / ("original" if len(test_calls) == 1 else "changed")
                    / "checkpoints" / "seed_21.pt").is_file()
        return predict(model, table, rows, batch_size)

    def flip_test(path, device):
        table = load(path, device)
        table.y[340:] = 1 - table.y[340:]
        return table

    monkeypatch.setattr(train, "predict_logits", count_predictions)
    assert train.main(cli("original", *options)) == 0
    monkeypatch.setattr(DeviceTable, "load", staticmethod(flip_test))
    assert train.main(cli("changed", *options)) == 0
    assert len(test_calls) == 2
    assert all(torch.equal(rows, torch.arange(340, 400)) for rows in test_calls)
    original, changed = (pipeline_root / name for name in ("original", "changed"))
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
    for name, tensor in model_a.state_dict().items():
        assert torch.equal(tensor, model_b.state_dict()[name])
    with (np.load(original / "seed_21" / "predictions.npz") as first,
          np.load(changed / "seed_21" / "predictions.npz") as second):
        assert set(first.files) == {"val_rows", "val_logits", "test_rows", "test_logits"}
        for key in first.files:
            np.testing.assert_array_equal(first[key], second[key], strict=True)
        np.testing.assert_array_equal(first["test_rows"], np.arange(340, 400))
        assert first["test_logits"].dtype == np.float32


def test_cli_guardrails_precede_data_and_training(cli, pipeline_root, monkeypatch, capsys):
    monkeypatch.chdir(pipeline_root)
    args = train._parse_args(["--device", "cpu"])
    root = Path(__file__).resolve().parents[1]
    assert args.data_dir == root / "artifacts" / "v2" and args.out_dir == root / "runs"
    assert (args.epochs, args.patience, args.batch_size) == (40, 6, 2048)
    assert args.precision == "bf16" and not args.no_time_gaps
    monkeypatch.setattr(DeviceTable, "load", lambda *args: pytest.fail("loaded data"))
    monkeypatch.setattr(train, "train_seed", lambda *args: pytest.fail("started training"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    (pipeline_root / "existing").mkdir()
    for argv, message in (
        (cli("existing"), "already exists"),
        (cli("duplicate", "--seeds", "7", "7"), "Duplicate seeds"),
        (cli("gpu", "--device", "cuda"), "unavailable"),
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
    assert train.main(cli("recovery", "--seeds", "11", "12", "13")) != 0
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
    assert report["std"]["validation"]["pr_auc"] == 0


def test_best_seed_ignores_even_opposite_test_ranking():
    report = train.comparison({
        "13": {"seed": 13, "status": "success",
               "validation": {"pr_auc": 0.9}, "test": {"pr_auc": 0.1}},
        "14": {"seed": 14, "status": "success",
               "validation": {"pr_auc": 0.7}, "test": {"pr_auc": 1.0}},
    })
    assert report["best_seed"] == 13
