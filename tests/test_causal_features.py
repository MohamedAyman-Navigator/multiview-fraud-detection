"""Independent prefix-based checks for both causal feature families."""

import math

import numpy as np
import pandas as pd
import pytest

from Member_03_Preprocessing.causal_features import causal_features, entity_ids


@pytest.fixture
def events():
    times = np.array([0, 0, 0, 1, 3600, 3600, 3601, 86400, 86401, 604800, 604801, 604802])
    return pd.DataFrame({
        "TransactionID": np.arange(len(times)) + 10,
        "TransactionDT": times,
        "TransactionAmt": [4.25, 9, 4.25, 8.5, 200, 9, 0, 77, 13, 20, 3, 1],
        "card1": [1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1],
        "card2": [2, None, 2, 3, 2, None, 2, 2, 2, 2, 2, 2],
        "addr1": [None, 1, None, None, None, 1, None, None, 9, None, None, None],
        "D1": [0, None, 0, 0, 0, None, None, 1, 1, 7, None, 7.5],
        "isFraud": np.arange(len(times)) % 2,
    }, index=np.arange(101, 101 + len(times)))  # [N, C], non-default index


def _keys(row):
    card, code, address = (None if pd.isna(v) else v for v in (row.card1, row.card2, row.addr1))
    broad = (card, code, address)
    if pd.isna(row.D1):
        return ("fallback", *broad), broad
    return ("day", card, address, math.floor(row.TransactionDT / 86400 - row.D1)), broad


def _reference(df):
    """Deliberately scan all earlier rows, independent of grouped operations."""
    rows = list(df.itertuples())
    output = []
    for i, current in enumerate(rows):
        features = {}
        for j, key in enumerate(("uid", "broad")):
            past = [r for r in rows[:i] if _keys(r)[j] == _keys(current)[j]]
            amounts = np.array([r.TransactionAmt for r in past], dtype=np.float64)
            features[f"{key}_n_past"] = len(past)
            for window, seconds in (("1h", 3600), ("24h", 86400), ("7d", 604800)):
                features[f"{key}_cnt_{window}"] = sum(
                    current.TransactionDT - seconds <= r.TransactionDT for r in past
                )
            features[f"{key}_gap_seconds"] = (
                current.TransactionDT - past[-1].TransactionDT if past else np.nan
            )
            features[f"{key}_amt_log_ratio"] = (
                math.log((current.TransactionAmt + 1) / (amounts.mean() + 1)) if past else np.nan
            )
            features[f"{key}_amt_z"] = (
                (current.TransactionAmt - amounts.mean()) / (amounts.std() + 0.05 * amounts.mean() + 1)
                if len(past) >= 2 else np.nan
            )
        output.append(features)
    return pd.DataFrame(output, index=df.index, dtype=np.float64)  # [N, 14]


def test_both_entities_ties_nulls_and_inclusive_window_edges(events):
    features = causal_features(events)
    assert features.shape == (len(events), 14)
    pd.testing.assert_frame_equal(features, _reference(events), rtol=1e-13, atol=1e-13)
    assert features.iloc[2].uid_n_past == 1 and features.iloc[2].uid_gap_seconds == 0
    assert features.iloc[4].uid_cnt_1h == 3
    assert features.iloc[7].uid_cnt_24h == 4
    assert features.iloc[9].uid_cnt_7d == 5
    assert causal_features(events.iloc[:0]).shape == (0, 14)


def test_prefix_is_unchanged_by_any_later_row_or_label(events):
    original = events.copy(deep=True)
    expected = causal_features(events)
    for end in (1, 4, 5, 9):
        changed = events.copy()
        changed.loc[changed.index[end:], ["card1", "card2", "D1", "TransactionAmt"]] = [
            42, 2, np.nan, 1e12,
        ]
        for frame in (changed, events.iloc[:end]):
            pd.testing.assert_frame_equal(
                causal_features(frame).iloc[:end], expected.iloc[:end], check_exact=True
            )
            for key, numbers in entity_ids(frame).items():
                np.testing.assert_array_equal(numbers[:end], entity_ids(events)[key][:end])
    for frame in (events.drop(columns="isFraud"), events.assign(isFraud=1 - events.isFraud)):
        pd.testing.assert_frame_equal(causal_features(frame), expected, check_exact=True)
    pd.testing.assert_frame_equal(events, original)


def test_live_history_needs_only_rows_matching_either_key(events):
    expected = causal_features(events)
    keys = [_keys(row) for row in events.itertuples()]
    for i, (uid, broad) in enumerate(keys):
        live = [j for j, (u, b) in enumerate(keys[:i + 1]) if u == uid or b == broad]
        actual = causal_features(events.iloc[live].drop(columns="isFraud"))
        pd.testing.assert_series_equal(actual.iloc[-1], expected.iloc[i], check_exact=True)


def test_fallback_namespace_and_null_components(events):
    result = entity_ids(events)
    assert set(result) == {"uid", "broad"}
    keys = [_keys(row) for row in events.itertuples()]
    for j, name in enumerate(("uid", "broad")):
        numbers = result[name]
        assert numbers.dtype == np.int64 and numbers.shape == (len(events),)
        expected = [[a[j] == b[j] for b in keys] for a in keys]
        np.testing.assert_array_equal(numbers[:, None] == numbers[None, :], expected)
    assert result["uid"][6] == result["uid"][10] != result["uid"][0]
    assert result["broad"][6] == result["broad"][0]


def test_uid_uses_card2_only_when_d1_is_missing():
    frame = pd.DataFrame({
        "TransactionID": np.arange(9),
        "TransactionDT": np.arange(9) * 86400,
        "card1": 101,
        "addr1": 202,
        "card2": [11, 22, np.nan] * 3,
        "D1": [np.nan] * 6 + [6, 7, 8],  # The last three rows all have start day zero.
    })
    uid = entity_ids(frame)["uid"]  # [9]
    assert len(set(uid[:3])) == 3
    np.testing.assert_array_equal(uid[3:6], uid[:3])
    assert uid[6] == uid[7] == uid[8]
    assert uid[6] not in uid[:3]


@pytest.mark.parametrize("pair", [(0, 1), (3, 4)])
def test_unsorted_times_or_transaction_ids_raise(events, pair):
    order = np.arange(len(events))
    i, j = pair
    order[i], order[j] = order[j], order[i]
    for function in (entity_ids, causal_features):
        with pytest.raises(ValueError, match="sorted"):
            function(events.iloc[order])


def test_unrelated_large_amounts_do_not_change_running_moments(events):
    changed = events.copy()
    changed.loc[changed.card1 == 2, "TransactionAmt"] = 1e28
    only_small = events[events.card1 == 1]
    actual = causal_features(changed).loc[only_small.index]
    pd.testing.assert_frame_equal(actual, causal_features(only_small), check_exact=True)
    pd.testing.assert_frame_equal(actual, _reference(only_small), rtol=1e-13, atol=1e-13)


def test_integer_order_and_gaps_survive_large_values_with_nullable_keys():
    base = 2**54
    frame = pd.DataFrame({
        "TransactionDT": [base, base, base + 1],
        "TransactionID": [base, base + 1, 1],
        "card1": [7, 7, 7], "card2": [pd.NA] * 3, "addr1": [pd.NA] * 3,
        "D1": [pd.NA] * 3, "TransactionAmt": [5, 10, 15],
    })
    actual = causal_features(frame)
    pd.testing.assert_frame_equal(actual, _reference(frame), rtol=1e-13, atol=1e-13)
    for key in ("uid", "broad"):
        np.testing.assert_array_equal(actual[f"{key}_gap_seconds"], [np.nan, 0, 1])
