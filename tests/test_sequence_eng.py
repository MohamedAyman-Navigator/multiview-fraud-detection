"""Causal row indices, safe batch gathering and test-only demo examples."""

import json

import joblib
import numpy as np
import pytest

from Member_04_Sequence_Engineering import sequence_eng as seq
from Member_03_Preprocessing.causal_features import entity_ids


def _reference(cards: np.ndarray, width: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Search each prefix independently of the vectorized grouping implementation."""
    indices = np.full((len(cards), width), -1, dtype=np.int32)  # [N, T]
    lengths = np.empty(len(cards), dtype=np.int64)  # [N]
    for row, card in enumerate(cards):
        history = np.flatnonzero(cards[:row + 1] == card)[-width:]
        indices[row, :len(history)] = history
        lengths[row] = len(history)
    return indices, lengths


@pytest.mark.parametrize("key", ["uid", "broad"])
def test_saved_history_matches_continuous_reference(pipeline, transactions, key):
    expected, expected_lengths = _reference(entity_ids(transactions)[key])
    indices = np.load(pipeline / f"seq_idx_{key}.npy")  # [N, T]
    lengths = np.load(pipeline / f"seq_len_{key}.npy")  # [N]
    assert indices.shape == (400, 16) and indices.dtype == np.int32
    assert lengths.shape == (400,) and lengths.dtype == np.int64
    np.testing.assert_array_equal(indices, expected, strict=True)
    np.testing.assert_array_equal(lengths, expected_lengths, strict=True)
    for start, stop in ((280, 340), (340, 400)):
        history = indices[start:stop]
        assert ((history >= 0) & (history < 280)).any()


@pytest.mark.parametrize("key", ["uid", "broad"])
def test_current_row_right_padding_and_causality(pipeline, key):
    indices = np.load(pipeline / f"seq_idx_{key}.npy")
    lengths = np.load(pipeline / f"seq_len_{key}.npy")
    cards = np.load(pipeline / f"{key}.npy")
    rows = np.arange(len(cards))  # [N]
    assert ((lengths >= 1) & (lengths <= 16)).all()
    np.testing.assert_array_equal(indices[rows, lengths - 1], rows)
    valid = np.arange(16) < lengths[:, None]  # [N, T]
    np.testing.assert_array_equal(indices[~valid], -1)
    assert (indices[valid] >= 0).all()
    assert (indices <= rows[:, None]).all()
    np.testing.assert_array_equal(cards[indices[valid]], np.repeat(cards, lengths))
    assert (np.diff(indices, axis=1)[valid[:, 1:]] > 0).all()


@pytest.mark.parametrize("width", [1, 2, 7])
def test_custom_lengths_and_equal_timestamps(width):
    cards = np.array([9, 2, 9, 9, 2, 9], dtype=np.int64)
    times = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    for n in (0, 1, len(cards)):
        indices, lengths = seq.build_sequence_index(cards[:n], times[:n], width)
        expected, expected_lengths = _reference(cards[:n], width)
        np.testing.assert_array_equal(indices, expected, strict=True)
        np.testing.assert_array_equal(lengths, expected_lengths, strict=True)


@pytest.mark.parametrize("key", ["uid", "broad"])
def test_later_features_and_cards_cannot_alter_earlier_windows(
    pipeline, transactions, run_preprocessing, key
):
    start = 357
    later = transactions.copy()
    later.loc[start:, ["card1", "TransactionAmt", "V1", "ProductCD"]] = [77, 1e7, np.nan, "later"]
    changed = run_preprocessing(later)
    seq.run(changed)
    original = np.load(pipeline / f"seq_idx_{key}.npy")  # [N, T]
    updated = np.load(changed / f"seq_idx_{key}.npy")
    np.testing.assert_array_equal(updated[:start], original[:start])
    assert not np.array_equal(updated[start:], original[start:])
    for name in ("X_num.npy", "X_cat.npy"):
        before = seq.gather_windows(np.load(pipeline / name), original)  # [N, T, F]
        after = seq.gather_windows(np.load(changed / name), updated)
        np.testing.assert_array_equal(after[:start], before[:start])
        assert not np.array_equal(after[start:], before[start:])


@pytest.mark.parametrize(("filename", "pad"), [("X_num.npy", 0.0), ("X_cat.npy", 0)])
def test_padding_never_exposes_the_final_row(pipeline, filename, pad):
    flat = np.load(pipeline / filename)  # [N_total, F]
    indices = np.load(pipeline / "seq_idx_uid.npy")[[0, 1, 8, 9, 280, 340, 398, 399]]  # [B, T]
    valid = indices != -1
    includes_last = (indices == len(flat) - 1).any(axis=1)
    assert (~valid).any() and includes_last.any() and (~includes_last).any()

    original = flat.copy()
    before = seq.gather_windows(flat, indices)  # [B, T, F]
    assert before.shape == (*indices.shape, flat.shape[1]) and before.dtype == flat.dtype
    np.testing.assert_array_equal(flat, original)
    np.testing.assert_array_equal(before[~valid], pad)
    np.testing.assert_array_equal(before[valid], flat[indices[valid]])
    full = indices[valid.all(axis=1)]
    complete = seq.gather_windows(flat, full)
    np.testing.assert_array_equal(complete, flat[full], strict=True)
    assert not np.shares_memory(complete, flat)

    flat[-1] = 123456
    mutated = flat.copy()
    after = seq.gather_windows(flat, indices, pad_value=pad)
    np.testing.assert_array_equal(flat, mutated)
    np.testing.assert_array_equal(after[~valid], pad)
    np.testing.assert_array_equal(after[~includes_last], before[~includes_last], strict=True)
    assert not np.array_equal(after[includes_last], before[includes_last])
    np.testing.assert_array_equal(after[indices == len(flat) - 1], 123456)
    np.testing.assert_array_equal(seq.gather_windows(flat, indices, pad_value=17)[~valid], 17)
    for invalid in (-2, len(flat)):
        with pytest.raises(ValueError):
            seq.gather_windows(flat, np.array([[0, invalid]]))


def test_invalid_sequence_inputs():
    cards = np.array([1, 2, 1])
    times = np.array([8, 9, 10])
    with pytest.raises(ValueError, match="non-decreasing"):
        seq.build_sequence_index(cards, times[::-1])
    with pytest.raises(ValueError, match="length"):
        seq.build_sequence_index(cards, times[:2])
    with pytest.raises(ValueError, match="card1"):
        seq.build_sequence_index(np.array([1, np.nan, 3]), times)
    with pytest.raises(ValueError, match="seq_len"):
        seq.build_sequence_index(cards, times, 0)
    with pytest.raises(ValueError):
        seq.gather_windows(np.zeros((3, 1)), np.array([[1.5]]))


def test_output_files_and_sequence_metadata(pipeline):
    assert {p.name for p in pipeline.iterdir()} == {
        "X_num.npy", "X_cat.npy", "y.npy", "transaction_dt.npy", "card1.npy", "transaction_id.npy",
        "preprocessor.joblib", "feature_schema.json", "seq_idx_uid.npy", "seq_len_uid.npy",
        "uid.npy", "broad.npy", "transaction_amt.npy", "seq_idx_broad.npy", "seq_len_broad.npy",
        "sequence_metadata.json", "demo_scenarios.joblib",
    }
    metadata = json.loads((pipeline / "sequence_metadata.json").read_text(encoding="utf-8"))
    assert metadata["format_version"] == 3 and metadata["n_rows"] == 400
    assert metadata["sequence_keys"] == ["uid", "broad"]
    assert metadata["seq_len"] == 16 and metadata["pad_index"] == -1
    assert metadata["padding_side"] == "right" and metadata["include_current_tx"] is True
    assert metadata["current_row_position"] == "seq_len[i] - 1"
    assert metadata["pad_values"] == {"X_cat": 0, "X_num": 0.0}
    assert "-1" in metadata["gather_windows"] and "final test row" in metadata["gather_windows"]


def test_demo_selection_and_recovered_amounts(pipeline, transactions):
    demos = joblib.load(pipeline / "demo_scenarios.joblib")
    expected, lengths = _reference(entity_ids(transactions)["uid"], width=5)
    rows = np.flatnonzero(lengths[340:] == 5) + 340
    amounts = transactions.TransactionAmt.to_numpy()[expected[rows]]  # [K, T] raw USD
    times = transactions.TransactionDT.to_numpy()
    spans = times[rows] - times[expected[rows, 0]]
    fraud = transactions.isFraud.to_numpy()[rows] == 1
    stable = (~fraud) & (spans > 3600) & (amounts.mean(axis=1) > 20)
    rapid = fraud & (spans > 0)
    previous = amounts[fraud, :-1].mean(axis=1)
    ratios = (amounts[fraud, -1] - previous) / (previous + 1.0)
    winners = {
        "stable": rows[stable][amounts[stable].std(axis=1).argmin()],
        "rapid_activity": rows[rapid][spans[rapid].argmin()],
        "sudden_spike": rows[fraud][ratios.argmax()],
    }
    assert demos.keys() == winners.keys()
    x_num, x_cat = np.load(pipeline / "X_num.npy"), np.load(pipeline / "X_cat.npy")
    for key, row in winners.items():
        demo = demos[key]
        assert set(demo) == {
            "name", "row_index", "card1", "label", "amounts_usd", "time_deltas_sec",
            "seq_idx", "X_num", "X_cat",
        }
        assert demo["name"] and demo["row_index"] == row
        assert demo["card1"] == transactions.card1.iloc[row]
        assert demo["label"] == transactions.isFraud.iloc[row]
        history = expected[row]  # [T]
        assert demo["seq_idx"].shape == (5,)
        np.testing.assert_array_equal(demo["seq_idx"], history, strict=True)
        np.testing.assert_array_equal(demo["X_num"], x_num[history], strict=True)  # [T, F_num]
        np.testing.assert_array_equal(demo["X_cat"], x_cat[history], strict=True)  # [T, F_cat]
        np.testing.assert_array_equal(demo["amounts_usd"], transactions.TransactionAmt.iloc[history])
        np.testing.assert_array_equal(demo["time_deltas_sec"], np.diff(times[history]))


def test_demo_fallbacks_ignore_incomplete_histories(transactions, run_preprocessing):
    df = transactions.copy()
    df["TransactionDT"], df["D1"] = np.arange(len(df)), 0
    df["card1"], df["isFraud"], df["TransactionAmt"] = 12, 0, 10.0
    df.loc[340, ["card1", "isFraud", "TransactionAmt"]] = [13, 1, 10000.0]
    df.loc[350, "TransactionAmt"] = 500.0
    out = run_preprocessing(df)
    seq.main(["--artifact-dir", str(out)])
    demos = joblib.load(out / "demo_scenarios.joblib")
    assert {key: demo["row_index"] for key, demo in demos.items()} == {
        "stable": 341, "rapid_activity": 345, "sudden_spike": 350,
    }


def test_no_full_test_histories_skips_demos(transactions, run_preprocessing, capsys):
    out = run_preprocessing(transactions.assign(card1=np.arange(len(transactions))))
    seq.run(out)
    assert joblib.load(out / "demo_scenarios.joblib") == {}
    messages = capsys.readouterr().out
    for name in ("stable", "rapid_activity", "sudden_spike"):
        assert name in messages


def test_skip_only_the_scenarios_without_candidates(transactions, run_preprocessing, capsys):
    out = run_preprocessing(transactions.assign(TransactionDT=0, isFraud=1))
    seq.run(out)
    assert set(joblib.load(out / "demo_scenarios.joblib")) == {"sudden_spike"}
    messages = capsys.readouterr().out
    assert "stable" in messages and "rapid_activity" in messages


def test_no_amount_column_still_builds_the_index(transactions, run_preprocessing, capsys):
    out = run_preprocessing(transactions.drop(columns="TransactionAmt"))
    seq.run(out)
    for key, numbers in entity_ids(transactions).items():
        expected, _ = _reference(numbers)
        np.testing.assert_array_equal(np.load(out / f"seq_idx_{key}.npy"), expected)
    assert joblib.load(out / "demo_scenarios.joblib") == {}
    assert "TransactionAmt" in capsys.readouterr().out


def test_demo_uses_last_five_valid_uid_steps_even_with_partial_history(transactions, run_preprocessing):
    df = transactions.assign(card1=np.arange(len(transactions)), isFraud=0)
    df.loc[393:, "card1"] = 500
    df.loc[393:, "card2"] = np.arange(7)  # All seven steps differ under the broad key.
    df.loc[399, "isFraud"] = 1
    out = run_preprocessing(df)
    seq.run(out)
    demos = joblib.load(out / "demo_scenarios.joblib")
    np.testing.assert_array_equal(demos["sudden_spike"]["seq_idx"], np.arange(395, 400))
    np.testing.assert_array_equal(demos["sudden_spike"]["amounts_usd"], df.TransactionAmt.iloc[-5:])


def test_reject_previous_schema_before_reading_any_arrays(pipeline_root):
    (pipeline_root / "feature_schema.json").write_text('{"format_version": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="v3"):
        seq.run(pipeline_root)
