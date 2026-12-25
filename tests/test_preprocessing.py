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
from Member_04_Sequence_Engineering import sequence_eng


ROOT = Path(__file__).resolve().parents[1]
SCALED = ["V1", "TransactionAmt", "V2", "V3", "V4", "id_01"]
METADATA = {
    "TransactionID": "transaction_id.npy",
    "isFraud": "y.npy",
    "TransactionDT": "transaction_dt.npy",
    "card1": "card1.npy",
}
FLAGS = [
    {"name": "V1__missing", "source": "V1", "columns": ["V1", "V2"]},
    {"name": "V3__missing", "source": "V3", "columns": ["V3"]},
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
    out = ROOT / "artifacts" / "v2"
    assert calls == [(ROOT / "results" / "merged_train_data.csv", out, None), (out,)]


def test_splits_arrays_and_metadata(pipeline, transactions):
    assert prep.split_slices(400) == {"train": (0, 280), "val": (280, 340), "test": (340, 400)}
    assert prep.split_slices(7) == {"train": (0, 4), "val": (4, 5), "test": (5, 7)}
    for n in (0, 1, 2, 3):
        with pytest.raises(ValueError):
            prep.split_slices(n)
    x_num = np.load(pipeline / "X_num.npy")  # [N, F_num]
    x_cat = np.load(pipeline / "X_cat.npy")  # [N, F_cat]
    assert x_num.shape == (400, 8) and x_num.dtype == np.float32
    assert x_cat.shape == (400, 2) and x_cat.dtype == np.int32
    assert np.isfinite(x_num).all() and np.isfinite(x_cat).all()
    for name, filename in METADATA.items():
        values = np.load(pipeline / filename)  # [N]
        assert values.shape == (400,) and values.dtype == np.int64
        np.testing.assert_array_equal(values, transactions[name].to_numpy())


def test_shuffled_input_including_time_ties(pipeline, transactions, run_preprocessing):
    shuffled = transactions.sample(frac=1, random_state=42)
    pd.testing.assert_frame_equal(prep.sort_and_limit(shuffled), transactions)
    other = run_preprocessing(shuffled)
    for name in ("X_num.npy", "X_cat.npy", *METADATA.values()):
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
    train = transactions.iloc[:280][SCALED]  # [N_train, F_scaled]
    medians = train.median().fillna(0)
    imputed = train.fillna(medians)
    means = imputed.mean()
    scales = imputed.std(ddof=0).replace(0, 1)
    for key, expected in (("medians", medians), ("means", means), ("scales", scales)):
        assert state[key].dtype == np.float64
        np.testing.assert_allclose(state[key], expected)
    expected = (transactions[SCALED].fillna(medians) - means) / scales
    x_num = np.load(pipeline / "X_num.npy")
    np.testing.assert_allclose(x_num[:, :6], expected, atol=1e-6, rtol=1e-6)
    # V4 has no training observations. id_01 is constant in train.
    np.testing.assert_array_equal(x_num[:280, 4:6], 0)
    np.testing.assert_allclose(x_num[280:, 4], transactions.V4[280:])


def test_constant_fractional_column_has_unit_scale_after_fill():
    frame = pd.DataFrame({"V1": [0.1, np.nan, 0.1]})
    state = prep.fit_preprocessor(frame)
    np.testing.assert_array_equal(state["means"], [0.1])
    np.testing.assert_array_equal(state["scales"], [1.0])
    x_num, x_cat = prep.transform(frame, state)
    np.testing.assert_array_equal(x_num[:, 0], 0.0)
    np.testing.assert_array_equal(x_num[:, 1], [0.0, 1.0, 0.0])
    assert x_cat.shape == (3, 0)


def test_future_values_and_masks_cannot_change_fit(pipeline, transactions, run_preprocessing):
    changed = transactions.copy()
    changed.loc[280:, ["TransactionAmt", "V1", "V3", "id_01"]] = [1e8, -1e6, 0.0, np.nan]
    changed.loc[280:, ["V2", "V4"]] = np.nan
    changed.loc[280:, ["card2", "ProductCD"]] = [-31.5, "future"]
    other = run_preprocessing(changed)
    np.testing.assert_equal(
        joblib.load(other / "preprocessor.joblib"), joblib.load(pipeline / "preprocessor.joblib")
    )
    for name in ("X_num.npy", "X_cat.npy"):
        before, after = np.load(pipeline / name), np.load(other / name)
        np.testing.assert_array_equal(before[:280], after[:280], strict=True)
        assert not np.array_equal(before[280:340], after[280:340])
        assert not np.array_equal(before[340:], after[340:])
    assert np.load(other / "X_num.npy")[280, 1] > 1000  # No preprocessing clip.


def test_flags_follow_the_first_training_mask_source(pipeline, transactions):
    state = joblib.load(pipeline / "preprocessor.joblib")
    assert state["flags"] == FLAGS
    flags = np.load(pipeline / "X_num.npy")[:, 6:]  # [N, F_flags]
    np.testing.assert_array_equal(flags, transactions[["V1", "V3"]].isna().astype(np.float32))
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
        "card2", "card3", "card5", "addr1", "addr2",
        *(f"id_{i}" for i in (13, 14, *range(17, 23), 24, 25, 26, 32)),
    }
    assert len(set(prep.CATEGORICAL_COLUMNS)) == 48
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
        ["-300", "2", "3.25", "10", "150"], ["C", "R", "W"]
    ]
    assert (x_cat > 0).all()
    for j, spec in enumerate(state["categorical"]):
        assert spec["cardinality"] == 3 + len(spec["categories"])
        assert (x_cat[:, j] < spec["cardinality"]).all()
        np.testing.assert_array_equal(x_cat[:, j] == 1, transactions[spec["name"]].isna())
        np.testing.assert_array_equal(np.flatnonzero(x_cat[:, j] == 2), [281, 342])
        assert set(x_cat[:280, j]) == {1, *range(3, spec["cardinality"])}
    np.testing.assert_array_equal(x_cat[transactions.ProductCD == "C", 1], 3)
    np.testing.assert_array_equal(x_cat[transactions.card2 == 150, 0], 7)


@pytest.mark.parametrize(("dtype", "values", "expected"), [
    ("int64", [150], [5]),
    ("float64", [150.0, -300.0, np.nan], [5, 3, 1]),
    ("Int64", [150, pd.NA, -300], [5, 1, 3]),
    ("object", [150, 150.0, "150", "150.0", None, np.nan, pd.NA], [5, 5, 5, 5, 1, 1, 1]),
    ("object", ["-300.0", "2.125", "999"], [3, 4, 2]),
])
def test_code_canonicalization_across_dtypes(dtype, values, expected):
    fit = pd.DataFrame({"card2": ["150.0", "-300", "2.125", None, "150"]})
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
    assert state["format_version"] == 2
    frame = transactions.drop(columns=list(METADATA)).iloc[:, ::-1].copy()
    frame["unrelated"] = "ignored"
    before = frame.copy(deep=True)
    for rows in (slice(None), slice(37, 38), slice(0, 0)):
        x_num, x_cat = prep.transform(frame.iloc[rows], state)
        np.testing.assert_array_equal(x_num, np.load(pipeline / "X_num.npy")[rows], strict=True)
        np.testing.assert_array_equal(x_cat, np.load(pipeline / "X_cat.npy")[rows], strict=True)
    pd.testing.assert_frame_equal(frame, before)
    np.testing.assert_equal(state, original)
    with pytest.raises(ValueError, match="V2.*ProductCD"):
        prep.transform(frame.drop(columns=["V2", "ProductCD"]), state)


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
    state = prep.fit_preprocessor(pd.DataFrame({"V1": [0.0, 1.0]}))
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
    assert schema["format_version"] == 2 and schema["n_rows"] == 400
    assert schema["splits"] == {"train": [0, 280], "val": [280, 340], "test": [340, 400]}
    assert schema["versions"] == {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__
    }
    numeric, categorical = schema["numeric"], schema["categorical"]
    assert numeric == {
        "columns": SCALED + ["V1__missing", "V3__missing"],
        "scaled_range": [0, 6], "flag_range": [6, 8], "flags": FLAGS,
    }
    assert categorical["columns"] == [
        {"name": "card2", "kind": "numeric_code", "cardinality": 8},
        {"name": "ProductCD", "kind": "string", "cardinality": 6},
    ]
    assert categorical["reserved_ids"] == {"pad": 0, "missing": 1, "unknown": 2}
    names = numeric["columns"] + [spec["name"] for spec in categorical["columns"]]
    assert set(schema["metadata_only_columns"]) == set(METADATA)
    assert set(METADATA).isdisjoint(names)
    assert len(numeric["columns"]) == np.load(pipeline / "X_num.npy").shape[1]
    assert len(categorical["columns"]) == np.load(pipeline / "X_cat.npy").shape[1]


@pytest.mark.parametrize("module", ["Member_03_Preprocessing", "Member_04_Sequence_Engineering"])
def test_both_scripts_reject_v1_paths(module, pipeline_root):
    v1 = ROOT / module / "artifacts"
    for forbidden in (v1, v1 / "child" / ".." / "nested"):
        with pytest.raises(ValueError, match="v1"):
            prep.run(pipeline_root / "absent.csv", forbidden)
        with pytest.raises(ValueError, match="v1"):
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
