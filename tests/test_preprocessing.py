"""Chronological splits, training-only fits, and feature selection."""

import numpy as np


def _columns(m3):
    return m3.scale_cols + m3.no_scale + m3.cat_cols


def _splits(m3):
    return (
        (m3.X_train_final, m3.y_train),
        (m3.X_validation_final, m3.y_validation),
        (m3.X_test_final, m3.y_test),
    )


def test_chronological_splits(pipeline, make_transactions):
    m3, _ = pipeline
    ordered = make_transactions().sort_values("TransactionDT")
    keys = ["TransactionDT", "card1"]
    key_indices = [_columns(m3).index(name) for name in keys]
    start = 0
    for (features, labels), n in zip(_splits(m3), (280, 60, 60), strict=True):
        expected = ordered.iloc[start : start + n]
        assert features.shape == (n, 6)  # [N, 6]
        assert features.dtype == np.float64
        assert np.isfinite(features).all()
        assert labels.shape == (n,)  # [N]
        assert np.issubdtype(labels.dtype, np.integer)
        np.testing.assert_array_equal(labels, expected["isFraud"].to_numpy())
        np.testing.assert_array_equal(features[:, key_indices], expected[keys].to_numpy())  # [N, 2]
        start += n


def test_shuffled_input_preserves_splits(
    pipeline, make_transactions, run_pipeline, pipeline_root
):
    baseline, _ = pipeline
    shuffled = make_transactions().sample(frac=1, random_state=42)
    actual, _ = run_pipeline(shuffled, pipeline_root)
    for (x, y), (expected_x, expected_y) in zip(_splits(actual), _splits(baseline), strict=True):
        np.testing.assert_array_equal(x, expected_x)
        np.testing.assert_array_equal(y, expected_y)


def test_statistics_match_training_rows(pipeline, make_transactions):
    m3, _ = pipeline
    train = make_transactions().iloc[:280]
    numeric = train[m3.scale_cols]  # [280, 3]
    medians = numeric.median()
    imputed = numeric.fillna(medians)  # [280, 3]

    np.testing.assert_allclose(m3.num_imp.statistics_, medians.to_numpy())
    np.testing.assert_allclose(m3.unscaled_imp.statistics_, train[m3.no_scale].median().to_numpy())
    np.testing.assert_allclose(m3.scaler.mean_, imputed.mean().to_numpy())
    np.testing.assert_allclose(m3.scaler.scale_, imputed.std(ddof=0).to_numpy())


def test_future_values_cannot_change_training(
    pipeline, make_transactions, run_pipeline, pipeline_root
):
    baseline, _ = pipeline
    df = make_transactions()
    df.loc[280:, ["TransactionAmt", "V1"]] = [1e8, -1e6]
    changed, _ = run_pipeline(df, pipeline_root)

    assert not np.array_equal(changed.X_validation_final, baseline.X_validation_final)
    assert not np.array_equal(changed.X_test_final, baseline.X_test_final)
    np.testing.assert_array_equal(changed.X_train_final, baseline.X_train_final)  # [280, 6]
    for name in ("mean_", "scale_", "var_", "n_samples_seen_"):
        np.testing.assert_array_equal(getattr(changed.scaler, name), getattr(baseline.scaler, name))
    for name in ("num_imp", "unscaled_imp", "cat_imp"):
        np.testing.assert_array_equal(
            getattr(changed, name).statistics_, getattr(baseline, name).statistics_
        )
    for actual, expected in zip(
        changed.encoder.categories_, baseline.encoder.categories_, strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


def test_unseen_category_encodes_as_minus_one(make_transactions, run_pipeline, pipeline_root):
    df = make_transactions()
    df.loc[[280, 340], "ProductCD"] = "unseen"
    m3, _ = run_pipeline(df, pipeline_root)
    column = _columns(m3).index("ProductCD")
    assert (m3.X_train_final[:, column] >= 0).all()
    for features in (m3.X_validation_final, m3.X_test_final):
        np.testing.assert_array_equal(np.flatnonzero(features[:, column] == -1), [0])


def test_preprocessing_excludes_id_and_target(pipeline):
    m3, _ = pipeline
    assert {"TransactionID", "isFraud"}.isdisjoint(_columns(m3))
