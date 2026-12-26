"""Verify the flat table, train-only fit and reusable inference state."""

import copy
import json
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from Member_03_Preprocessing import preprocessing as prep
from Member_03_Preprocessing.causal_features import causal_features, entity_ids
from Member_04_Sequence_Engineering import sequence_eng


ROOT = Path(__file__).resolve().parents[1]
BASE = ["V1", "TransactionAmt", "V2", "V3", "V4", "id_01", "D1"]
HISTORY = [
    f"{key}_{suffix}" for key in ("uid", "broad")
    for suffix in ("n_past", "cnt_1h", "cnt_24h", "cnt_7d", "gap_seconds", "amt_log_ratio", "amt_z")
]
SCALED = BASE + HISTORY
RAW = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "amt_cents", "amt_subcent"]
METADATA = {
    "TransactionID": "transaction_id.npy",
    "isFraud": "y.npy",
    "TransactionDT": "transaction_dt.npy",
    "card1": "card1.npy",
}
FLAGS = [
    {"name": "V1__missing", "source": "V1", "columns": ["V1", "V2"]},
    {"name": "V3__missing", "source": "V3", "columns": ["V3"]},
] + [
    {"name": f"{key}_{source}__missing", "source": f"{key}_{source}",
     "columns": [f"{key}_{name}" for name in columns]}
    for key in ("uid", "broad")
    for source, columns in (("gap_seconds", ("gap_seconds", "amt_log_ratio")), ("amt_z", ("amt_z",)))
]


def test_imports_have_no_artifact_io(pipeline_root):
    # Block writes even if a regression tries to use paths relative to __file__.
    script = """
import os, sys
import joblib, numpy, pandas
sys.path.insert(0, sys.argv[1])
def forbid_io(event, args):
    if event == 'os.mkdir':
        raise AssertionError(args)
    if event == 'open':
        path, mode, flags = args
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            raise AssertionError(args)
        if str(path).lower().endswith(('.csv', '.npy', '.npz', '.joblib', '.json')):
            raise AssertionError(args)
sys.addaudithook(forbid_io)
from Member_03_Preprocessing import preprocessing
from Member_04_Sequence_Engineering import sequence_eng
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script, str(ROOT)],
        cwd=pipeline_root, check=True, timeout=10,
    )
    assert not list(pipeline_root.iterdir())


def test_cli_defaults_resolve_from_repo_root(monkeypatch, pipeline_root):
    calls = []
    monkeypatch.chdir(pipeline_root)
    monkeypatch.setattr(prep, "run", lambda *args: calls.append(args))
    monkeypatch.setattr(sequence_eng, "run", lambda *args: calls.append(args))
    prep.main([])
    sequence_eng.main([])
    out = ROOT / "artifacts" / "v3"
    assert calls == [(ROOT / "results" / "merged_train_data.csv", out, None), (out,)]


def test_splits_arrays_and_metadata(pipeline, transactions):
    assert prep.split_slices(400) == {"train": (0, 280), "val": (280, 340), "test": (340, 400)}
    assert prep.split_slices(7) == {"train": (0, 4), "val": (4, 5), "test": (5, 7)}
    for n in (0, 1, 2, 3):
        with pytest.raises(ValueError):
            prep.split_slices(n)
    x_num = np.load(pipeline / "X_num.npy")  # [N, F_num]
    x_cat = np.load(pipeline / "X_cat.npy")  # [N, F_cat]
    assert x_num.shape == (400, 33) and x_num.dtype == np.float32
    assert x_cat.shape == (400, 4) and x_cat.dtype == np.int32
    assert np.isfinite(x_num).all() and np.isfinite(x_cat).all()
    for name, filename in METADATA.items():
        values = np.load(pipeline / filename)  # [N]
        assert values.shape == (400,) and values.dtype == np.int64
        np.testing.assert_array_equal(values, transactions[name].to_numpy())
    for key, ids in entity_ids(transactions).items():
        np.testing.assert_array_equal(np.load(pipeline / f"{key}.npy"), ids, strict=True)
    np.testing.assert_array_equal(
        np.load(pipeline / "transaction_amt.npy"), transactions.TransactionAmt.to_numpy(), strict=True
    )


def test_shuffled_input_including_time_ties(pipeline, transactions, run_preprocessing):
    shuffled = transactions.sample(frac=1, random_state=42)
    pd.testing.assert_frame_equal(prep.sort_and_limit(shuffled), transactions)
    other = run_preprocessing(shuffled)
    for name in ("X_num.npy", "X_cat.npy", *METADATA.values(), "uid.npy", "broad.npy",
                 "transaction_amt.npy"):
        np.testing.assert_array_equal(np.load(other / name), np.load(pipeline / name), strict=True)
    np.testing.assert_equal(
        joblib.load(other / "preprocessor.joblib"), joblib.load(pipeline / "preprocessor.joblib")
    )


def test_limit_is_applied_after_sort(transactions, pipeline_root):
    shuffled = transactions.sample(frac=1, random_state=5)
    for n in (0, -1):
        with pytest.raises(ValueError, match="max_rows"):
            prep.sort_and_limit(shuffled, n)
    pd.testing.assert_frame_equal(prep.sort_and_limit(shuffled, 21), transactions.iloc[:21])
    source, out = pipeline_root / "input.csv", pipeline_root / "limited"
    shuffled.to_csv(source, index=False)
    prep.main(["--input-csv", str(source), "--out-dir", str(out), "--max-rows", "21"])
    np.testing.assert_array_equal(
        np.load(out / "transaction_id.npy"), transactions.TransactionID[:21]
    )
    assert np.load(out / "X_num.npy").shape[0] == 21


def test_statistics_and_scaling_match_train_only(pipeline, transactions):
    state = joblib.load(pipeline / "preprocessor.joblib")
    raw = pd.concat([transactions[BASE], causal_features(transactions)], axis=1)
    logged = np.sign(raw) * np.log1p(raw.abs())  # [N, F_scaled]
    train = logged.iloc[:280]
    assert state["numeric_columns"] == SCALED and state["transform"] == "signed_log1p"
    medians = train.median().fillna(0)
    imputed = train.fillna(medians)
    means = imputed.mean()
    scales = imputed.std(ddof=0).mask(imputed.nunique() == 1, 1)
    for key, expected in (("medians", medians), ("means", means), ("scales", scales)):
        assert state[key].dtype == np.float64
        np.testing.assert_allclose(state[key], expected)
    expected = (logged.fillna(medians) - means) / scales
    x_num = np.load(pipeline / "X_num.npy")
    np.testing.assert_allclose(x_num[:, :len(SCALED)], expected, atol=1e-6, rtol=1e-6)
    # V4 has no training observations. id_01 is constant in train.
    np.testing.assert_array_equal(x_num[:280, 4:6], 0)
    np.testing.assert_allclose(x_num[280:, 4], logged.V4[280:])
    np.testing.assert_allclose(prep.signed_log1p(np.array([-2.0, 0, 2])), [-np.log(3), 0, np.log(3)])


def test_unscaled_time_and_amount_columns(transactions):
    frame = transactions.iloc[:6].copy()
    frame["TransactionDT"] = [0, 21600, 43200, 64800, 86400, 7 * 86400]
    frame["TransactionAmt"] = [10, 12.25, 1.001, 0.99, 7.000000001, 0.00000002]
    state = prep.fit_preprocessor(frame)
    x_num, _ = prep.transform(frame, state)
    actual = x_num[:, len(SCALED):len(SCALED) + 6]  # [N, 6]
    assert (np.abs(actual) <= 1).all()
    np.testing.assert_allclose(actual[:, :2], [[0, 1], [1, 0], [0, -1], [-1, 0], [0, 1], [0, 1]],
                               atol=1e-6)
    np.testing.assert_allclose(actual[[0, 1, 2, 3, 5], 2:4], [[0, 1]] * 5, atol=1e-6)
    np.testing.assert_allclose(actual[4, 2:4], [np.sin(2*np.pi/7), np.cos(2*np.pi/7)])
    np.testing.assert_allclose(actual[:, 4], [0, 0.25, 0.001, 0.99, 1e-9, 2e-8], atol=1e-12)
    np.testing.assert_array_equal(actual[:, 5], [0, 0, 1, 0, 0, 1])


def test_constant_fractional_column_has_unit_scale_after_fill():
    frame = pd.DataFrame({"V1": [0.1, np.nan, 0.1]})
    state = prep.fit_preprocessor(frame)
    np.testing.assert_array_equal(state["means"], [np.log1p(0.1)])
    np.testing.assert_array_equal(state["scales"], [1.0])
    x_num, x_cat = prep.transform(frame, state)
    np.testing.assert_array_equal(x_num[:, 0], 0.0)
    np.testing.assert_array_equal(x_num[:, 1], [0.0, 1.0, 0.0])
    assert x_cat.shape == (3, 0)


def test_future_values_and_masks_cannot_change_fit(pipeline, transactions, run_preprocessing):
    changed = transactions.copy()
    changed.loc[280:, ["TransactionAmt", "V1", "V3", "id_01"]] = [1e8, -1e6, 0.0, np.nan]
    changed.loc[280:, ["V2", "V4"]] = np.nan
    changed.loc[280:, ["card1", "card2", "ProductCD", "addr1", "D1"]] = [42, -31.5, "future", 31, np.nan]
    other = run_preprocessing(changed)
    np.testing.assert_equal(
        joblib.load(other / "preprocessor.joblib"), joblib.load(pipeline / "preprocessor.joblib")
    )
    for name in ("X_num.npy", "X_cat.npy"):
        before, after = np.load(pipeline / name), np.load(other / name)
        np.testing.assert_array_equal(before[:280], after[:280], strict=True)
        assert not np.array_equal(before[280:340], after[280:340])
        assert not np.array_equal(before[340:], after[340:])
    assert np.load(other / "X_num.npy")[280, 1] > 10  # No preprocessing clip.


def test_flags_follow_the_first_training_mask_source(pipeline, transactions):
    state = joblib.load(pipeline / "preprocessor.joblib")
    assert state["flags"] == FLAGS
    flags = np.load(pipeline / "X_num.npy")[:, -len(FLAGS):]  # [N, F_flags]
    raw = pd.concat([transactions, causal_features(transactions)], axis=1)
    sources = [f["source"] for f in FLAGS]
    np.testing.assert_array_equal(flags, raw[sources].isna().astype(np.float32))
    np.testing.assert_array_equal(flags[[280, 341], 0], [1.0, 0.0])
    np.testing.assert_array_equal(transactions.V2.isna().iloc[[280, 341]], [False, True])


def test_explicit_column_roles_and_input_order():
    continuous = [f"id_{i:02}" for i in range(1, 12)]
    assert set(continuous).isdisjoint(prep.CATEGORICAL_COLUMNS)
    assert set(prep.STRING_CATEGORICAL_COLUMNS) == {
        "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo",
        *(f"M{i}" for i in range(1, 10)),
        *(f"id_{i}" for i in (12, 15, 16, 23, *range(27, 32), *range(33, 39))),
    }
    assert set(prep.NUMERIC_CODE_COLUMNS) == {
        "card1", "card2", "card3", "card5", "addr1", "addr2",
        *(f"id_{i}" for i in (13, 14, *range(17, 23), 24, 25, 26, 32)),
    }
    assert len(set(prep.CATEGORICAL_COLUMNS)) == 49
    df = pd.DataFrame({name: ["1", "2"] for name in continuous})
    df["DeviceInfo"], df["id_32"], df["M9"] = [1, 2], ["10", "2"], [0, 1]
    state = prep.fit_preprocessor(df)
    assert state["numeric_columns"] == continuous
    assert [(s["name"], s["kind"]) for s in state["categorical"]] == [
        ("DeviceInfo", "string"), ("id_32", "numeric_code"), ("M9", "string")
    ]


def test_ids_and_cardinalities(pipeline, transactions):
    state = joblib.load(pipeline / "preprocessor.joblib")
    x_cat = np.load(pipeline / "X_cat.npy")  # [N, F_cat]
    assert [s["categories"] for s in state["categorical"]] == [
        ["-300", "2", "3.25", "10", "150"], ["C", "R", "W"], ["142"],
        [str(card) for card in range(1000, 1008)],
    ]
    assert (x_cat > 0).all()
    for j, spec in enumerate(state["categorical"]):
        assert spec["cardinality"] == 3 + len(spec["categories"])
        assert (x_cat[:, j] < spec["cardinality"]).all()
        np.testing.assert_array_equal(x_cat[:, j] == 1, transactions[spec["name"]].isna())
        np.testing.assert_array_equal(np.flatnonzero(x_cat[:, j] == 2), [281, 342] if j < 2 else [])
        expected = set(range(3, spec["cardinality"]))
        if j < 2:
            expected.add(1)
        assert set(x_cat[:280, j]) == expected
    np.testing.assert_array_equal(x_cat[transactions.ProductCD == "C", 1], 3)
    np.testing.assert_array_equal(x_cat[transactions.card2 == 150, 0], 7)


def test_rare_cutoff_uses_train_only_including_for_train_rows():
    values = [5] * 9 + [8] * 10 + [None] + [5] * 10 + [11] * 10
    frame = pd.DataFrame({"card1": values, "ProductCD": pd.Series(values, dtype="string")})
    state = prep.fit_preprocessor(frame.iloc[:20])
    assert state["min_count"] == 10
    _, categorical = prep.transform(frame, state)  # [N, 2]
    for j in range(2):
        assert state["categorical"][j]["cardinality"] == 4
        np.testing.assert_array_equal(categorical[:, j], [2] * 9 + [3] * 10 + [1] + [2] * 20)


@pytest.mark.parametrize(("dtype", "values", "expected"), [
    ("int64", [150], [5]),
    ("float64", [150.0, -300.0, np.nan], [5, 3, 1]),
    ("Int64", [150, pd.NA, -300], [5, 1, 3]),
    ("object", [150, 150.0, "150", "150.0", None, np.nan, pd.NA], [5, 5, 5, 5, 1, 1, 1]),
    ("object", ["-300.0", "2.125", "999"], [3, 4, 2]),
])
def test_code_canonicalization_across_dtypes(dtype, values, expected):
    fit = pd.DataFrame({"card2": ["150.0", "-300", "2.125", None, "150"] * 10})
    state = prep.fit_preprocessor(fit)
    assert state["categorical"][0]["categories"] == ["-300", "2.125", "150"]
    frame = pd.DataFrame({"card2": pd.Series(values, dtype=dtype)})
    x_num, x_cat = prep.transform(frame, state)
    assert x_num.shape == (len(values), 0)
    np.testing.assert_array_equal(x_cat[:, 0], expected)


def test_empty_training_vocabularies_keep_missing_and_unknown_distinct():
    train = pd.DataFrame({"card2": [np.nan, np.nan], "ProductCD": [None, pd.NA]})
    state = prep.fit_preprocessor(train)
    assert all(spec["cardinality"] == 3 for spec in state["categorical"])
    frame = pd.DataFrame({"card2": [None, 150], "ProductCD": ["W", None]})
    _, x_cat = prep.transform(frame, state)
    np.testing.assert_array_equal(x_cat, [[1, 2], [2, 1]])


def _assert_portable(value):
    if type(value) is dict:
        for key, item in value.items():
            assert type(key) is str
            _assert_portable(item)
    elif type(value) is list:
        for item in value:
            _assert_portable(item)
    elif type(value) is np.ndarray:
        assert not value.dtype.hasobject
    else:
        assert type(value) in (str, int, float, bool)


def test_reloaded_state_and_unlabeled_inference(pipeline, transactions):
    state = joblib.load(pipeline / "preprocessor.joblib")
    _assert_portable(state)
    original = copy.deepcopy(state)
    assert state["format_version"] == 3
    frame = transactions.drop(columns="isFraud").iloc[:, ::-1].copy()
    frame["unrelated"] = "ignored"
    before = frame.copy(deep=True)
    for rows in (slice(None), slice(0, 1), slice(0, 0)):
        x_num, x_cat = prep.transform(frame.iloc[rows], state)
        np.testing.assert_array_equal(x_num, np.load(pipeline / "X_num.npy")[rows], strict=True)
        np.testing.assert_array_equal(x_cat, np.load(pipeline / "X_cat.npy")[rows], strict=True)
    entities = entity_ids(frame)
    live = np.flatnonzero((entities["uid"][:38] == entities["uid"][37])
                          | (entities["broad"][:38] == entities["broad"][37]))
    for actual, filename in zip(prep.transform(frame.iloc[live], state), ("X_num.npy", "X_cat.npy")):
        np.testing.assert_array_equal(actual[-1], np.load(pipeline / filename)[37], strict=True)
    pd.testing.assert_frame_equal(frame, before)
    np.testing.assert_equal(state, original)
    with pytest.raises(ValueError, match="V2.*ProductCD"):
        prep.transform(frame.drop(columns=["V2", "ProductCD"]), state)
    with pytest.raises(ValueError, match="v3"):
        prep.transform(frame, {**state, "format_version": 2})


@pytest.mark.parametrize(("column", "bad"), [
    ("V1", "invalid"), ("card2", "invalid"), ("card2", ""), ("V1", np.inf),
    ("card2", -np.inf), ("ProductCD", np.inf),
])
def test_invalid_values_name_the_column(column, bad):
    state = prep.fit_preprocessor(pd.DataFrame({column: [2, 3]}))
    invalid = pd.DataFrame({column: [bad]})
    with pytest.raises(ValueError, match=column):
        prep.fit_preprocessor(invalid)
    with pytest.raises(ValueError, match=column):
        prep.transform(invalid, state)


def test_reject_float32_overflow_instead_of_clipping():
    state = prep.fit_preprocessor(pd.DataFrame({"V1": [0.0, 1e-40]}))
    with pytest.raises(ValueError, match="V1"):
        prep.transform(pd.DataFrame({"V1": [1e40]}), state)


def test_missing_card_cannot_be_cast_to_an_integer_id(transactions, pipeline_root):
    frame = transactions.astype({"card1": "Int64"})
    frame.loc[340, "card1"] = pd.NA
    source, out = pipeline_root / "missing_card.csv", pipeline_root / "out"
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="card1"):
        prep.run(source, out)
    assert not out.exists()


def test_schema_matches_arrays(pipeline):
    schema = json.loads((pipeline / "feature_schema.json").read_text(encoding="utf-8"))
    assert schema["format_version"] == 3 and schema["n_rows"] == 400
    assert schema["splits"] == {"train": [0, 280], "val": [280, 340], "test": [340, 400]}
    assert schema["versions"] == {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__
    }
    numeric, categorical = schema["numeric"], schema["categorical"]
    flag_names = [f["name"] for f in FLAGS]
    assert numeric == {
        "columns": SCALED + RAW + flag_names,
        "transform": "signed_log1p",
        "scaled_range": [0, 21], "passthrough_range": [21, 27], "flag_range": [27, 33],
        "flags": FLAGS,
        "groups": {
            "base": BASE + flag_names[:2], "causal_uid": HISTORY[:7] + flag_names[2:4],
            "causal_broad": HISTORY[7:] + flag_names[4:], "cyclical": RAW[:4], "amount": RAW[4:],
        },
    }
    assert sorted(sum(numeric["groups"].values(), [])) == sorted(numeric["columns"])
    assert categorical["min_count"] == 10
    assert categorical["columns"] == [
        {"name": "card2", "kind": "numeric_code", "cardinality": 8},
        {"name": "ProductCD", "kind": "string", "cardinality": 6},
        {"name": "addr1", "kind": "numeric_code", "cardinality": 4},
        {"name": "card1", "kind": "numeric_code", "cardinality": 11},
    ]
    assert categorical["reserved_ids"] == {"pad": 0, "missing": 1, "unknown": 2}
    names = numeric["columns"] + [spec["name"] for spec in categorical["columns"]]
    assert set(schema["metadata_only_columns"]) == {"TransactionDT", "TransactionID", "isFraud",
                                                   "uid", "broad"}
    assert set(schema["metadata_only_columns"]).isdisjoint(names)
    assert len(numeric["columns"]) == np.load(pipeline / "X_num.npy").shape[1]
    assert len(categorical["columns"]) == np.load(pipeline / "X_cat.npy").shape[1]


def test_full_v3_widths_from_synthetic_sources(transactions):
    # Exercise the production layout without reading a real schema or feature table.
    frame = transactions.iloc[:80][[
        "TransactionID", "TransactionDT", "TransactionAmt", "D1", "card1", "card2", "addr1",
    ]]
    values = np.random.default_rng(11).normal(size=(80, 380))  # [N, F_base - 2]
    values[np.arange(33), np.arange(33)] = np.nan  # 33 distinct base masks in the training prefix
    columns = {f"num_{j}": values[:, j] for j in range(380)}
    columns.update({name: "category" for name in prep.STRING_CATEGORICAL_COLUMNS})
    columns.update({name: 100 for name in prep.NUMERIC_CODE_COLUMNS if name not in frame})
    frame = pd.concat([frame, pd.DataFrame(columns)], axis=1)
    splits = prep.split_slices(len(frame))
    state = prep.fit_preprocessor(frame.iloc[:splits["train"][1]])
    schema = prep.build_schema(state, splits, len(frame))
    x_num, x_cat = prep.transform(frame, state)
    assert x_num.shape == (80, 439) and x_cat.shape == (80, 49)
    numeric = schema["numeric"]
    assert numeric["scaled_range"] == [0, 396]
    assert numeric["passthrough_range"] == [396, 402]
    assert numeric["flag_range"] == [402, 439]
    assert numeric["columns"][382:402] == HISTORY + RAW
    assert {key: len(names) for key, names in numeric["groups"].items()} == {
        "base": 415, "causal_uid": 9, "causal_broad": 9, "cyclical": 4, "amount": 2,
    }
    assert schema["categorical"]["columns"][-1]["name"] == "card1"


@pytest.mark.parametrize(("path", "version"), [
    ("Member_03_Preprocessing/artifacts", "v1"), ("Member_04_Sequence_Engineering/artifacts", "v1"),
    ("artifacts/v2", "v2"),
])
def test_both_scripts_reject_protected_paths(path, version, pipeline_root):
    protected = ROOT / path
    for forbidden in (protected, protected / "child" / ".." / "nested"):
        with pytest.raises(ValueError, match=version):
            prep.run(pipeline_root / "absent.csv", forbidden)
        with pytest.raises(ValueError, match=version):
            sequence_eng.run(forbidden)


@pytest.mark.parametrize("script", ["preprocessing", "sequences"])
def test_refuse_overwriting_complete_or_partial_outputs(script, transactions, run_preprocessing):
    out = run_preprocessing(transactions)
    if script == "sequences":
        sequence_eng.run(out)

    def rerun(directory):
        if script == "preprocessing":
            prep.run(out.parents[1] / "synthetic.csv", directory)
        else:
            sequence_eng.run(directory)

    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        rerun(out)
    assert {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()} == before

    partial = out.parent / "partial"
    partial.mkdir()
    marker = "feature_schema.json" if script == "preprocessing" else "sequence_metadata.json"
    (partial / marker).write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError, match=marker):
        rerun(partial)
    assert list(partial.iterdir()) == [partial / marker]
    assert (partial / marker).read_text(encoding="utf-8") == "existing"
