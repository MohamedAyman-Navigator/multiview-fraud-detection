"""Build causal card histories as row indices into the flat v2 table."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


SEQ_LEN, PAD_INDEX = 5, -1
OUTPUT_FILES = ("seq_idx.npy", "seq_len.npy", "demo_scenarios.joblib", "sequence_metadata.json")
SCENARIO_NAMES = {
    "stable": "Stable Behavior",
    "rapid_activity": "Rapid Activity",
    "sudden_spike": "Sudden Spike",
}


def build_sequence_index(
    card1: np.ndarray, transaction_dt: np.ndarray, seq_len: int = SEQ_LEN
) -> tuple[np.ndarray, np.ndarray]:
    """Map [N] cards and ordered times to right-padded [N, T] indices and [N] lengths."""
    if card1.ndim != 1 or transaction_dt.ndim != 1 or len(card1) != len(transaction_dt):
        raise ValueError("card1 and transaction_dt must be vectors of the same length")
    if not isinstance(seq_len, (int, np.integer)) or seq_len <= 0:
        raise ValueError("seq_len must be a positive integer")
    if not np.isfinite(card1).all():
        raise ValueError("card1 cannot contain NaN or infinity")
    if not np.isfinite(transaction_dt).all() or np.any(transaction_dt[1:] < transaction_dt[:-1]):
        raise ValueError("transaction_dt must be finite and non-decreasing")

    n = len(card1)
    seq_idx = np.empty((n, seq_len), dtype=np.int32)  # [N, T]
    seq_lengths = np.empty(n, dtype=np.int64)  # [N]
    if not n:
        return seq_idx, seq_lengths

    # Stable grouping preserves chronological row order, including ties in time.
    order = np.argsort(card1, kind="stable")  # [N] grouped position -> original row
    cards = card1[order]
    positions = np.arange(n, dtype=np.int64)
    first = np.r_[True, cards[1:] != cards[:-1]]
    group_starts = np.maximum.accumulate(np.where(first, positions, 0))
    lengths = np.minimum(positions - group_starts + 1, seq_len)  # [N] in grouped order

    # Clamp padded lookups to the current position before mapping back to flat rows.
    offsets = np.arange(seq_len)  # [T]
    starts = positions - lengths + 1
    lookup = np.minimum(starts[:, None] + offsets, positions[:, None])  # [N, T]
    seq_idx[order] = np.where(offsets < lengths[:, None], order[lookup], PAD_INDEX)
    seq_lengths[order] = lengths
    return seq_idx, seq_lengths


def gather_windows(
    values: np.ndarray, seq_idx: np.ndarray, pad_value: float | int = 0
) -> np.ndarray:
    """Gather [N_total, F] with [B, T] indices into [B, T, F] of the same dtype."""
    if values.ndim != 2 or seq_idx.ndim != 2 or not np.issubdtype(seq_idx.dtype, np.integer):
        raise ValueError("Expected a feature matrix and a matrix of integer row indices")
    if np.any(seq_idx < PAD_INDEX) or np.any(seq_idx >= len(values)):
        raise ValueError("seq_idx contains a row outside the flat table or below -1")
    # Never index values[-1]. It is the final test row, not padding.
    valid = seq_idx != PAD_INDEX  # [B, T]
    if valid.all():
        return values[seq_idx]  # [B, T, F] advanced indexing already returns a copy
    windows = np.full((*seq_idx.shape, values.shape[1]), pad_value, dtype=values.dtype)
    windows[valid] = values[seq_idx[valid]]
    return windows  # [B, T, F]


def _select_scenarios(labels: np.ndarray, spans: np.ndarray, amounts: np.ndarray) -> dict:
    """Apply v1 preferences to [K] labels and spans and [K, T] full test histories."""
    choices = {}
    stable = np.flatnonzero((labels == 0) & (spans > 3600) & (amounts.mean(axis=1) > 20))
    if not stable.size:
        stable = np.flatnonzero(labels == 0)
    if stable.size:
        choices["stable"] = stable[np.argmin(amounts[stable].std(axis=1))]

    rapid = np.flatnonzero((labels == 1) & (spans > 0))
    if not rapid.size:
        rapid = np.flatnonzero(spans > 0)
    if rapid.size:
        choices["rapid_activity"] = rapid[np.argmin(spans[rapid])]

    spike = np.flatnonzero(labels == 1)
    if not spike.size:
        spike = np.arange(len(labels))
    if spike.size:
        previous_mean = amounts[spike, :-1].mean(axis=1)
        ratio = (amounts[spike, -1] - previous_mean) / (previous_mean + 1.0)
        choices["sudden_spike"] = spike[np.argmax(ratio)]
    return choices


def _demo_scenarios(
    schema: dict, state: dict, seq_idx: np.ndarray, lengths: np.ndarray,
    cards: np.ndarray, times: np.ndarray, labels: np.ndarray,
    x_num: np.ndarray, x_cat: np.ndarray,
) -> dict:
    """Select full histories from [N, T] and gather [T, F] features only for winners."""
    start, stop = schema["splits"]["test"]
    rows = start + np.flatnonzero(lengths[start:stop] == SEQ_LEN)  # [K] global row numbers
    if "TransactionAmt" not in state["numeric_columns"]:
        for key in SCENARIO_NAMES:
            print(f"Skipping {key}: TransactionAmt is unavailable")
        return {}
    histories = seq_idx[rows]  # [K, T] full histories only, no -1
    spans = times[rows] - times[histories[:, 0]]  # [K]
    j = state["numeric_columns"].index("TransactionAmt")
    amounts = x_num[histories, j].astype(np.float64)  # [K, T]
    amounts *= state["scales"][j]
    amounts += state["means"][j]
    choices = _select_scenarios(labels[rows], spans, amounts)

    scenarios = {}
    for key, name in SCENARIO_NAMES.items():
        if key not in choices:
            print(f"Skipping {key}: no qualifying test row with full history")
            continue
        k = choices[key]
        row = rows[k]
        indices = histories[k]  # [T]
        scenarios[key] = {
            "name": name,
            "row_index": int(row),
            "card1": int(cards[row]),
            "label": int(labels[row]),
            "amounts_usd": amounts[k].tolist(),
            "time_deltas_sec": np.diff(times[indices]).tolist(),  # [T - 1]
            "seq_idx": indices.copy(),
            "X_num": x_num[indices],  # [T, F_num]
            "X_cat": x_cat[indices],  # [T, F_cat]
        }
    return scenarios


def _check_output_dir(artifact_dir: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    for module in ("Member_03_Preprocessing", "Member_04_Sequence_Engineering"):
        if artifact_dir.is_relative_to((root / module / "artifacts").resolve()):
            raise ValueError(f"Refusing to write inside a v1 artifact directory: {artifact_dir}")
    for name in OUTPUT_FILES:
        path = artifact_dir / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {path}")


def run(artifact_dir: Path) -> None:
    artifact_dir = artifact_dir.resolve()
    _check_output_dir(artifact_dir)
    with (artifact_dir / "feature_schema.json").open(encoding="utf-8") as stream:
        schema = json.load(stream)
    state = joblib.load(artifact_dir / "preprocessor.joblib")
    if schema["format_version"] != 2 or state["format_version"] != 2:
        raise ValueError("Expected v2 preprocessing artifacts")

    # Memory-map the flat arrays. Never materialize an [N_total, T, F] feature tensor.
    def load_array(filename: str) -> np.ndarray:
        return np.load(artifact_dir / filename, mmap_mode="r", allow_pickle=False)

    cards = load_array("card1.npy")  # [N_total]
    times = load_array("transaction_dt.npy")  # [N_total]
    labels = load_array("y.npy")  # [N_total]
    x_num = load_array("X_num.npy")  # [N_total, F_num]
    x_cat = load_array("X_cat.npy")  # [N_total, F_cat]
    if any(len(a) != schema["n_rows"] for a in (cards, times, labels, x_num, x_cat)):
        raise ValueError("Flat table lengths disagree with feature_schema.json")

    seq_idx, lengths = build_sequence_index(cards, times)  # [N_total, T], [N_total]
    scenarios = _demo_scenarios(schema, state, seq_idx, lengths, cards, times, labels, x_num, x_cat)
    metadata = {
        "format_version": 2,
        "n_rows": len(cards),
        "seq_len": SEQ_LEN,
        "pad_index": PAD_INDEX,
        "padding_side": "right",
        "include_current_tx": True,
        "current_row_position": "seq_len[i] - 1",
        "pad_values": {"X_num": 0.0, "X_cat": 0},
        "gather_windows": (
            "Use gather_windows to fill padded slots with the pad values. "
            "Direct indexing with -1 reads the final test row and leaks future data."
        ),
    }
    with (artifact_dir / "seq_idx.npy").open("xb") as stream:
        np.save(stream, seq_idx, allow_pickle=False)
    with (artifact_dir / "seq_len.npy").open("xb") as stream:
        np.save(stream, lengths, allow_pickle=False)
    with (artifact_dir / "demo_scenarios.joblib").open("xb") as stream:
        joblib.dump(scenarios, stream)
    with (artifact_dir / "sequence_metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=root / "artifacts" / "v2")
    args = parser.parse_args(argv)
    run(args.artifact_dir)


if __name__ == "__main__":
    main()
