"""Synthetic, CPU-only contract and parity checks for the TRACE exporter."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

import torch

from Member_03_Preprocessing import preprocessing as prep
from Member_04_Sequence_Engineering.sequence_eng import build_sequence_index
from src import export_trace as trace
from src.hybrid.checkpoint import load_checkpoint, save_checkpoint
from src.hybrid.data import plr_column_indices, select_numeric_columns
from src.hybrid.model import ModelConfig, build_model


pytestmark = pytest.mark.usefixtures("hybrid_seed")
SLOPE, INTERCEPT, THRESHOLD = 1.7, -3.25, 0.19
FIELDS = ("TransactionAmt", "TransactionDT", "card1", "card4", "card6", "ProductCD",
          "DeviceType", "P_emaildomain")


def _json(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def synthetic_arrays(transactions):
    """Use the shared frame with distinct UID/broad histories and no label file."""
    i = np.arange(len(transactions))  # [N]
    df = transactions.assign(
        card1=1000 + i % 2, card2=200 + i // 2 % 2, TransactionDT=60 * i,
        D1=0, card4=np.where(i % 2, "visa", "american express"), card6="credit",
        DeviceType="desktop", ProductCD="W", P_emaildomain="my-host.example.com",
    ).drop(columns="isFraud")
    df.loc[280:285, "D1"] = 1  # Validation lengths include 1, 2 and 16.
    df.loc[318:339, "D1"] = 2  # Some displayable UID histories still need padding.
    df.loc[294, "DeviceType"] = None
    df.loc[312, "card6"] = "unseen"
    df.loc[316, "TransactionAmt"] = 0
    splits = prep.split_slices(len(df))
    state = prep.fit_preprocessor(df.iloc[slice(*splits["train"])])
    schema = prep.build_schema(state, splits, len(df))
    num, cat = prep.transform(df, state)  # [N, F_num], [N, F_cat]
    num[286, 0] = 101.0  # Clipping must happen in the graph.
    arrays = {"X_num": num, "X_cat": cat, "transaction_amt": df.TransactionAmt.to_numpy(),
              "transaction_dt": df.TransactionDT.to_numpy(), "card1": df.card1.to_numpy(),
              "transaction_id": df.TransactionID.to_numpy(), **prep.entity_ids(df)}
    for key in ("uid", "broad"):
        arrays[f"seq_idx_{key}"], arrays[f"seq_len_{key}"] = build_sequence_index(
            arrays[key], arrays["transaction_dt"]
        )
    return df, arrays, state, schema


@pytest.fixture
def data(pipeline_root, synthetic_arrays):
    df, arrays, state, schema = synthetic_arrays
    folder = pipeline_root / "data"
    folder.mkdir()
    (folder / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    joblib.dump(state, folder / "preprocessor.joblib")
    for name, array in arrays.items():
        np.save(folder / f"{name}.npy", array, allow_pickle=False)
    return folder, df, arrays


def _run(folder, *, seeds=(13,), key="uid", dropped=(), plr=False, **options):
    """Create untrained v3 checkpoints with deliberately different per-seed calibration."""
    run = folder.parent / "run"
    schema_path = folder / "feature_schema.json"
    schema = _json(schema_path)
    numeric = schema["numeric"]
    columns = select_numeric_columns(numeric, dropped)
    config = ModelConfig(
        n_num=len(columns),
        cardinalities=tuple(s["cardinality"] for s in schema["categorical"]["columns"]),
        step_dim=9, lstm_hidden=8, head_dim=7,
        mlp_dims=(12, 8) if options.get("arch") == "hybrid" else (12,),
        plr_dim=3 if plr else 0, plr_frequencies=4,
        plr_indices=plr_column_indices(numeric, columns) if plr else (), **options,
    )
    paths = []
    for seed in seeds:
        torch.manual_seed(seed)
        paths.append(f"checkpoints/seed_{seed}.pt")
        save_checkpoint(run / paths[-1], build_model(config).eval(), {
            "feature_schema": schema,
            "schema_sha256": hashlib.sha256(schema_path.read_bytes()).hexdigest(),
            "sequence_key": key, "drop_groups": list(dropped), "git_commit": "abc123",
            "seed": seed, "platt": {"slope": 1, "intercept": 0},
            "threshold": {"calibrated_probability": .91},
        })
    trace_report = {
        "seeds": {str(seed): {"status": "success"} for seed in seeds},
        "ensemble": {"member_checkpoints": paths, "platt": {"slope": SLOPE, "intercept": INTERCEPT},
                     "threshold": {"calibrated_probability": THRESHOLD}},
    }
    (run / "comparison.json").write_text(json.dumps(trace_report), encoding="utf-8")
    return run


def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _assert_contract(path, config):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    assert [(o.domain, o.version) for o in model.opset_import] == [("", 17)]
    assert not any(t.external_data or t.data_location == onnx.TensorProto.EXTERNAL
                   for t in model.graph.initializer)
    session = _session(path)
    assert [(x.name, x.type, x.shape) for x in session.get_inputs()] == [
        ("x_num", "tensor(float)", ["batch", 16, config.n_num]),
        ("x_cat", "tensor(int32)", ["batch", 16, len(config.cardinalities)]),
        ("gaps", "tensor(float)", ["batch", 16]),
        ("ages", "tensor(float)", ["batch", 16]),
        ("lengths", "tensor(int64)", ["batch"]),
    ]
    assert [(x.name, x.type, x.shape) for x in session.get_outputs()] == [
        ("score", "tensor(float)", ["batch"])
    ]
    return session


@pytest.fixture
def bundle(data, monkeypatch):
    folder, _, arrays = data
    run = _run(folder, seeds=(13, 14, 15), tabm_k=4, plr=True)
    out = run.parent / "bundle"
    stop = _json(folder / "feature_schema.json")["splits"]["val"][1]
    load = np.load

    class PrefixOnly:
        def __init__(self, array):
            self.array = array
            self.shape, self.dtype = array.shape, array.dtype

        def __getitem__(self, key):
            assert key == slice(None, stop)
            return self.array[key]

    def guarded_load(path, **kwargs):
        assert Path(path).stem in arrays and kwargs == {"mmap_mode": "r", "allow_pickle": False}
        return PrefixOnly(load(path, **kwargs))

    with monkeypatch.context() as patch:
        patch.setattr(np, "load", guarded_load)
        assert trace.main(["--run-dir", str(run), "--out-dir", str(out), "--data-dir", str(folder),
                           "--max-rows", "5", "--name", "Test ensemble"]) == 0
    return run, out


@torch.no_grad()
def test_three_seeds_tabm_plr_dynamic_batches_and_padding(data, bundle):
    folder, df, arrays = data
    run, out = bundle
    assert {p.name for p in out.iterdir()} == {
        "hybrid.onnx", "features.json", "windows.npz", "test.jsonl", "verification.json"
    }
    info = _json(out / "features.json")
    assert (info["name"], info["format"], info["source"], info["split"], info["output"]) == (
        "Test ensemble", "trace-v3", "Validation replay", "val", "logit"
    )
    assert info["threshold"] == THRESHOLD and info["n_rows"] == 5
    paths = _json(run / "comparison.json")["ensemble"]["member_checkpoints"]
    loaded = [load_checkpoint(run / path, "cpu") for path in paths]
    config = loaded[0][0].config
    session = _assert_contract(out / "hybrid.onnx", config)
    table = trace.ReplayTable(folder, "val", loaded[0][1], config)
    assert info["inputs"] == trace._input_specs(config)
    for rows in ([280, 282, 286], [286, 284, 296, 312, 280]):
        batch = table.windows(np.array(rows))  # [B, T, F], [B, T], [B]
        if len(rows) == 3:
            assert batch["lengths"].tolist() == [1, 2, 16]
            assert batch["x_num"][2, -1, 0] == arrays["X_num"][286, 0] == 101.0
        args = tuple(torch.from_numpy(array) for array in batch.values())
        packed = torch.stack([model.eval()(*args) for model, _ in loaded])  # [3, B]
        expected = SLOPE * packed.mean(0).numpy() + INTERCEPT
        actual, = session.run(None, batch)
        assert actual.dtype == np.float32 and actual.shape == (len(rows),)
        assert (actual < 0).all()
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
        pad = np.arange(16) >= batch["lengths"][:, None]  # [B, T]
        for key in ("x_num", "x_cat", "gaps", "ages"):
            assert (batch[key][pad] == 0).all()
            batch[key][pad] = 999999  # Out of range even for the largest embedding.
        np.testing.assert_array_equal(session.run(None, batch)[0], actual)

    report = _json(out / "verification.json")
    assert report["git_commit"] == "abc123" and report["run"] == run.name
    assert report["parity"]["replay"]["rows"] == report["exported_rows"] == 5
    assert report["parity"]["split"]["rows"] == 60
    for result in report["parity"].values():
        assert result["passed"] and result["decision_mismatches"] == 0
        assert result["max_logit_diff"] <= 1e-4 and result["max_probability_diff"] <= 1e-5
    assert report["member_checkpoint_sha256"] == {
        p: hashlib.sha256((run / p).read_bytes()).hexdigest() for p in paths
    }
    assert report["sha256"] == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir() if p.name != "verification.json"
    }
    _assert_samples(out, session, df, arrays, "uid", "val", 5)


def _assert_samples(out, session, df, arrays, key, split, limit):
    """Find the five latest rows independently of the saved sequence indices."""
    start, stop = prep.split_slices(len(df))[split]
    eligible = []
    for i in range(start, stop):
        six = np.flatnonzero(arrays[key][:i + 1] == arrays[key][i])[-6:]  # [<=6]
        # These are the only bad fields in the fixture, including two reserved IDs.
        if len(six) == 6 and not np.isin(six, [294, 312, 316]).any():
            eligible.append(six)
    picks = np.linspace(0, len(eligible) - 1, limit, dtype=int)
    assert _json(out / "verification.json")["eligible_rows"] == len(eligible)
    samples = [json.loads(line) for line in (out / "test.jsonl").read_text().splitlines()]
    assert len(samples) == limit
    for sample, k in zip(samples, picks, strict=True):
        six = eligible[k]
        records = df.iloc[six][list(FIELDS)].to_dict("records")
        assert sample == {"TransactionID": str(df.TransactionID.iloc[six[-1]]),
                          "current": records[-1], "history": records[:-1]}
    with np.load(out / "windows.npz", allow_pickle=False) as windows:
        names = ["x_num", "x_cat", "gaps", "ages", "lengths"]
        assert set(windows.files) == {"TransactionID", "reference_logit", *names}
        assert windows["TransactionID"].dtype.kind == "U"
        assert windows["TransactionID"].tolist() == [s["TransactionID"] for s in samples]
        feed = {name: windows[name] for name in names}
        assert [a.dtype for a in feed.values()] == [
            np.float32, np.int32, np.float32, np.float32, np.int64
        ]
        expected_rows = [eligible[k][-1] for k in picks]
        np.testing.assert_array_equal(feed["lengths"], arrays[f"seq_len_{key}"][expected_rows])
        ends = feed["lengths"] - 1  # [K], current row before any right padding
        if key == "uid":
            assert np.any(ends < 15)
        current = feed["x_cat"][np.arange(limit), ends]  # [K, F_cat]
        np.testing.assert_array_equal(current, arrays["X_cat"][expected_rows])
        predicted, = session.run(None, feed)  # [K]
        np.testing.assert_allclose(predicted, windows["reference_logit"], atol=1e-4, rtol=0)


def test_broad_dropped_groups_no_tabm_plr_or_timing(data):
    folder, df, arrays = data
    dropped = ("base", "causal_uid", "amount")
    run = _run(folder, key="broad", dropped=dropped, use_time_gaps=False)
    out = run.parent / "broad-bundle"
    trace.export_bundle(
        run, out, data_dir=folder, max_rows=7, split="test", confirm_test_split=True
    )
    features = _json(out / "features.json")
    assert features["sequence_key"] == "broad" and features["source"] == "Test replay"
    original, saved = load_checkpoint(run / "checkpoints/seed_13.pt", "cpu")
    session = _assert_contract(out / "hybrid.onnx", original.config)
    _assert_samples(out, session, df, arrays, "broad", "test", 7)
    with np.load(out / "windows.npz", allow_pickle=False) as windows:
        batch = {spec.name: windows[spec.name] for spec in session.get_inputs()}
        columns = saved["feature_schema"]["numeric"]["columns"]
        keep = [columns.index(c) for c in saved["numeric_columns"]]
        assert len(keep) < arrays["X_num"].shape[1]
        rows = np.linspace(340, 399, 7, dtype=int)  # [K]
        np.testing.assert_array_equal(batch["x_num"][:, -1], arrays["X_num"][rows][:, keep])
        expected, = session.run(None, batch)
        batch["gaps"].fill(100)
        batch["ages"].fill(-100)
        np.testing.assert_array_equal(session.run(None, batch)[0], expected)


def test_trace_limits_and_all_six_rows(data):
    folder, _, _ = data
    run = _run(folder)
    model, saved = load_checkpoint(run / "checkpoints/seed_13.pt", "cpu")
    table = trace.ReplayTable(folder, "val", saved, model.config)
    # All mutations below are in private in-memory copies of the synthetic arrays.
    table.x_cat = table.x_cat.copy()
    table.amounts = table.amounts.copy()
    table.cards = table.cards.copy()
    table.times = table.times.copy()
    six = table.eligible()[0]
    first, last = six[0], six[-1]

    def accepted():
        return last in table.eligible()[:, -1]

    for vector, index, invalid in (
        (table.amounts, first, (0, -1, 10_000_001, np.nan, np.inf)),
        (table.times, first, (-1, table.times[six[1]])),
        (table.times, last, (2_147_483_648,)),
        (table.cards, first, (0, 1_000_000, table.cards[first] + 1)),
    ):
        original = vector[index]
        for value in invalid:
            vector[index] = value
            assert not accepted()
        vector[index] = original
    table.amounts[first], table.times[first], table.times[last] = 10_000_000, 0, 2_147_483_647
    for card in (0, 1, 999_999, 1_000_000):
        table.cards[six] = card
        assert accepted() == (card in (1, 999_999))
    table.cards[six] = 1000
    for j, _ in table.lookup.values():
        original = table.x_cat[six, j]
        for reserved in (0, 1, 2):
            for i in six:
                table.x_cat[i, j] = reserved
                assert not accepted()
                table.x_cat[six, j] = original
    assert accepted()


def test_only_allowed_train_categories_and_full_domains():
    vocab = {
        "card4": (["visa", "mastercard", "discover", "american express"], ["amex", "VISA"]),
        "card6": (["credit", "debit"], ["charge card"]),
        "DeviceType": (["desktop", "mobile"], ["tablet"]),
        "ProductCD": (list("WCRHS"), ["A", "w"]),
        "P_emaildomain": (
            ["a-b.test.com", "a" * 118 + ".a"],
            ["UPPER.com", "x@y.com", "host", "bad..com", "a.com\n", "a" * 119 + ".a"],
        ),
    }
    specs = [{"name": name, "categories": good + bad, "cardinality": 3 + len(good + bad)}
             for name, (good, bad) in vocab.items()]
    lookup = trace._vocabulary({"format_version": 3, "categorical": specs[::-1]}, specs)
    for j, (name, (good, bad)) in enumerate(vocab.items()):
        assert lookup[name] == (j, [None] * 3 + good + [None] * len(bad))


def test_refusals_precede_data_access(pipeline_root, capsys):
    missing = pipeline_root / "missing"
    out = pipeline_root / "bundle"
    with pytest.raises(SystemExit) as error:
        trace.main(["--run-dir", str(missing), "--out-dir", str(out), "--split", "test"])
    assert error.value.code and "--confirm-test-split" in capsys.readouterr().err
    with pytest.raises(ValueError, match="max-rows"):
        trace.export_bundle(missing, out, max_rows=0)
    protected = ("runs", "artifacts", "Member_03_Preprocessing", "Member_04_Sequence_Engineering")
    for folder in protected:
        with pytest.raises(ValueError, match="protected"):
            trace.export_bundle(missing, pipeline_root / folder / "nested" / "bundle")
    assert not out.exists()
    out.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        trace.export_bundle(missing, out)
    assert not list(out.iterdir())


def test_failed_parity_never_publishes(data, monkeypatch):
    folder, _, _ = data
    run = _run(folder)
    out = run.parent / "bundle"
    forward = trace.TraceEnsemble.forward

    def shifted(self, *args):
        return forward(self, *args) + .1  # [B] deliberate export-only regression

    monkeypatch.setattr(trace.TraceEnsemble, "forward", shifted)
    with pytest.raises(ValueError, match="parity failed"):
        trace.export_bundle(run, out, data_dir=folder)
    assert not out.exists() and not list(out.parent.glob(".bundle-*"))


def test_member_agreement_and_distinct_checkpoints(data, monkeypatch):
    folder, _, _ = data
    run = _run(folder, seeds=(13, 14))
    path = run / "comparison.json"
    report = _json(path)
    members = report["ensemble"]["member_checkpoints"]
    loaded = {run / name: load_checkpoint(run / name, "cpu") for name in members}
    second, saved = loaded[run / members[1]]

    def load(member, device):
        assert device == "cpu"
        return loaded[member]

    monkeypatch.setattr(trace, "load_checkpoint", load)
    for field, value in (
        ("sequence_key", "broad"), ("numeric_columns", saved["numeric_columns"][::-1]),
        ("schema_sha256", "0" * 64),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(saved, field, value)
            with pytest.raises(ValueError, match=field):
                trace._load_run(run)
    with monkeypatch.context() as patch:
        patch.setattr(second, "config", replace(second.config, clip=5.0))
        with pytest.raises(ValueError, match="model config"):
            trace._load_run(run)
    members[1] = "./" + members[0]
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        trace._load_run(run)


def test_reject_incomplete_run_wrong_schema_and_hybrid(data):
    folder, _, _ = data
    run = _run(folder, seeds=(13, 14))
    out = run.parent / "bundle"
    # Even a whitespace-only change must break the byte-level schema hash.
    schema = (folder / "feature_schema.json").read_bytes()
    other = run.parent / "different"
    other.mkdir()
    (other / "feature_schema.json").write_bytes(schema + b"\n")
    with pytest.raises(ValueError, match="schema_sha256"):
        trace.export_bundle(run, out, data_dir=other)
    path = run / "comparison.json"
    report = _json(path)
    report["seeds"]["14"]["status"] = "failed"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="success"):
        trace.export_bundle(run, out, data_dir=folder)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="ensemble"):
        trace.export_bundle(run, out, data_dir=folder)
    _run(folder, seeds=(15,), arch="hybrid")
    with pytest.raises(ValueError, match="hybrid"):
        trace.export_bundle(run, out, data_dir=folder)
    assert not out.exists()
