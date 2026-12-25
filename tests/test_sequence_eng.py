"""Per-card history, causality, and the saved sequence interface."""

from pathlib import Path

import joblib
import numpy as np


FEATURES = ["TransactionAmt", "V1", "V2", "ProductCD"]


def _reference_windows(m3, rows, *, include_current):
    """Search the available prefix for each card independently of the script's buffers."""
    columns = m3.scale_cols + m3.no_scale + m3.cat_cols
    cards = rows[:, columns.index("card1")]  # [N]
    features = rows[:, [columns.index(name) for name in FEATURES]].astype(np.float32)  # [N, 4]
    windows = np.zeros((len(rows), 5, 4), dtype=np.float32)  # [N, 5, 4]
    lengths = np.zeros(len(rows), dtype=np.int32)  # [N]
    for i, card in enumerate(cards):
        end = i + 1 if include_current else i
        indices = np.flatnonzero(cards[:end] == card)[-5:]
        lengths[i] = len(indices)
        if len(indices):
            windows[i, -len(indices) :] = features[indices]
    return windows, lengths, features


def test_sequence_splits(pipeline):
    m3, m4 = pipeline
    for sequences, labels, expected_labels, n in (
        (m4.X_train_seq, m4.y_train, m3.y_train, 280),
        (m4.X_val_seq, m4.y_val, m3.y_validation, 60),
        (m4.X_test_seq, m4.y_test, m3.y_test, 60),
    ):
        assert sequences.shape == (n, 5, 4)  # [N, T, F]
        assert sequences.dtype == np.float32
        assert np.isfinite(sequences).all()
        assert labels.shape == (n,)  # [N]
        assert np.issubdtype(labels.dtype, np.integer)
        np.testing.assert_array_equal(labels, expected_labels)


def test_model_features_exclude_identifiers_time_and_target(pipeline):
    _, m4 = pipeline
    excluded = {"TransactionID", "isFraud", "TransactionDT", "card1"}
    assert excluded.isdisjoint(m4.model_feature_names)
    assert m4.model_feature_names == FEATURES


def test_sequences_match_continuous_card_history(pipeline):
    m3, m4 = pipeline
    # A single chronological reference keeps history across both split boundaries.
    rows = np.concatenate((m3.X_train_final, m3.X_validation_final, m3.X_test_final))  # [400, 6]
    expected, lengths, current = _reference_windows(m3, rows, include_current=True)
    actual = np.concatenate((m4.X_train_seq, m4.X_val_seq, m4.X_test_seq))  # [400, 5, 4]
    actual_lengths = np.concatenate((m4.train_lens, m4.val_lens, m4.test_lens))  # [400]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_lengths, lengths)
    np.testing.assert_array_equal(actual[:, -1, :], current)  # [400, 4]


def test_future_test_rows_cannot_change_history(
    pipeline, make_transactions, run_pipeline, pipeline_root
):
    _, baseline = pipeline
    df = make_transactions()
    k = 17  # Index within the 60-row test split.
    df.loc[340 + k :, FEATURES] = [1e6, -1e4, 1e4, "future"]
    _, changed = run_pipeline(df, pipeline_root)

    np.testing.assert_array_equal(changed.X_train_seq, baseline.X_train_seq)
    np.testing.assert_array_equal(changed.X_val_seq, baseline.X_val_seq)
    np.testing.assert_array_equal(changed.X_test_seq[:k], baseline.X_test_seq[:k])  # [k, 5, 4]
    assert not np.array_equal(changed.X_test_seq[k], baseline.X_test_seq[k])


def test_excluding_current_uses_only_prior_rows(pipeline):
    m3, m4 = pipeline
    rows = m3.X_train_final.copy()  # [280, 6]
    expected, expected_lengths, _ = _reference_windows(m3, rows, include_current=False)
    sequences, _, lengths, _, _ = m4.build_sequences(rows, {}, {}, include_current=False)

    first_seen = expected_lengths == 0  # [280]
    assert first_seen.sum() == 8
    assert (lengths[first_seen] == 0).all()
    assert (sequences[first_seen] == 0).all()
    np.testing.assert_array_equal(lengths, expected_lengths)
    np.testing.assert_array_equal(sequences, expected)  # [280, 5, 4]


def test_saved_sequence_artifacts(pipeline):
    _, m4 = pipeline
    artifacts = Path(m4.__file__).parent / "artifacts"
    expected = {
        "X_train_seq": m4.X_train_seq,
        "y_train": m4.y_train,
        "X_validation_seq": m4.X_val_seq,
        "y_validation": m4.y_val,
        "X_test_seq": m4.X_test_seq,
        "y_test": m4.y_test,
    }
    with np.load(artifacts / "sequences_lstm.npz", allow_pickle=False) as saved:
        assert set(saved.files) == set(expected)
        for key, values in expected.items():
            np.testing.assert_array_equal(saved[key], values, strict=True)
    metadata = joblib.load(artifacts / "sequence_metadata.joblib")
    assert metadata["seq_len"] == 5
