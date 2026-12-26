"""Label-free transaction histories in (TransactionDT, TransactionID) order."""

import numpy as np
import pandas as pd


ENTITY_COLUMNS = ("TransactionDT", "TransactionID", "card1", "card2", "addr1", "D1")
WINDOWS = {"cnt_1h": 3600, "cnt_24h": 86400, "cnt_7d": 7 * 86400}
HISTORY_COLUMNS = ("n_past", *WINDOWS, "gap_seconds", "amt_log_ratio", "amt_z")
CAUSAL_COLUMNS = [
    f"{key}_{name}" for key in ("uid", "broad") for name in HISTORY_COLUMNS
]


def entity_ids(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Assign first-seen group numbers [N] to ordered rows [N, C], including null keys."""
    times, ids = df["TransactionDT"], df["TransactionID"]  # [N]
    # Compare adjacent values directly. Shifting int64 IDs with an empty first
    # element can promote them to float64 and collapse distinct IDs above 2**53.
    seconds, txids = times.to_numpy(), ids.to_numpy()
    if (times.isna().any() or ids.isna().any() or not times.is_monotonic_increasing
            or ((seconds[1:] == seconds[:-1]) & (txids[1:] <= txids[:-1])).any()):
        raise ValueError("Rows must be sorted by TransactionDT, then increasing TransactionID")

    def numbers(keys: list[pd.Series]) -> np.ndarray:
        # dropna=False keeps a missing component distinct from every observed value.
        return times.groupby(keys, sort=False, dropna=False).ngroup().to_numpy(dtype=np.int64)

    card, address = df["card1"], df["addr1"]
    broad = numbers([card, df["card2"], address])
    d1 = pd.to_numeric(df["D1"]).to_numpy(dtype=np.float64, na_value=np.nan)
    start_day = np.floor(times / 86400 - d1)  # [N]
    # A null start day and a broad ID form the fallback namespace. Normal groups
    # always have a day and ignore card2, even when the broad group changes.
    fallback = pd.Series(np.where(start_day.isna(), broad, -1), index=df.index)
    uid = numbers([card, address, start_day, fallback])
    return {"uid": uid, "broad": broad}


def _amount_history(amount: pd.Series, group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute past-only log ratios and standardized deviations [N] per entity."""
    previous = amount.groupby(group, sort=False).shift()  # [N], exclude current before summing
    count = previous.notna().groupby(group, sort=False).cumsum()
    total = previous.fillna(0).groupby(group, sort=False).cumsum()
    mean = total / count.where(count > 0)  # [N]

    # Sum Welford increments within each group. Neither a global prefix difference
    # nor E[x^2] - E[x]^2 is accurate for small variations near a large amount.
    delta = previous - mean.groupby(group, sort=False).shift()
    increment = delta.pow(2) * (count - 1) / count.where(count > 0)
    m2 = increment.fillna(0).groupby(group, sort=False).cumsum()
    std = np.sqrt(m2 / count.where(count >= 2))  # [N], population standard deviation
    ratio = np.log((amount + 1) / (mean + 1))
    z = (amount - mean) / (std + 0.05 * mean + 1)
    return ratio.to_numpy(), z.to_numpy()


def causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return [N, 14] float64 features. Supply the union of both histories for live use."""
    entities = entity_ids(df)
    times = df["TransactionDT"].to_numpy(dtype=np.int64)  # [N]
    amount = (pd.to_numeric(df["TransactionAmt"]).astype(np.float64) if "TransactionAmt" in df
              else pd.Series(np.nan, index=df.index))
    rows = np.arange(len(df), dtype=np.int64)
    # Left-inclusive bounds in global row order, including ties at the cutoff.
    bounds = {name: np.searchsorted(times, times - seconds) for name, seconds in WINDOWS.items()}
    features = {}
    for key, group in entities.items():
        grouped = df["TransactionDT"].groupby(group, sort=False)
        past = grouped.cumcount().to_numpy()  # [N]
        features[f"{key}_n_past"] = past

        # Consecutive blocks of N integer keys encode (entity, global row).
        # The current position excludes this row and all later timestamp ties.
        offsets = group * len(df)
        order = np.argsort(group, kind="stable")
        sorted_keys = (offsets + rows)[order]
        position = np.empty_like(rows)
        position[order] = rows
        for name, first in bounds.items():
            features[f"{key}_{name}"] = position - np.searchsorted(sorted_keys, offsets + first)
        previous = grouped.shift(fill_value=0).to_numpy(dtype=np.int64)
        features[f"{key}_gap_seconds"] = np.where(past > 0, times - previous, np.nan)
        ratio, z = _amount_history(amount, group)
        features[f"{key}_amt_log_ratio"] = ratio
        features[f"{key}_amt_z"] = z
    return pd.DataFrame(features, index=df.index, dtype=np.float64)
