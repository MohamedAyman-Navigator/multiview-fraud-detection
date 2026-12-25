"""Validate a v3 flat table and gather the selected causal windows on device."""

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from Member_03_Preprocessing.preprocessing import (
    AMOUNT, CYCLICAL, METADATA_ONLY_COLUMNS, MIN_COUNT, numeric_groups, split_slices,
)
from Member_04_Sequence_Engineering.sequence_eng import (
    PAD_INDEX, SEQUENCE_KEYS, SEQ_LEN, build_sequence_index,
)


TIME_GAP_SCALE = math.log1p(30 * 24 * 60 * 60)


@dataclass
class Batch:
    x_num: Tensor    # [B, T, F_num] float32
    x_cat: Tensor    # [B, T, F_cat] int32
    gaps: Tensor     # [B, T] float32
    ages: Tensor     # [B, T] float32
    lengths: Tensor  # [B] int64, always on CPU
    y: Tensor        # [B] float32


def encode_time_features(
    times: Tensor, lengths: Tensor, *, _order_verified: bool = False
) -> tuple[Tensor, Tensor]:
    """From int64 seconds [B, T] and lengths [B], encode gaps and ages [B, T] in one pass."""
    if times.ndim != 2 or times.dtype != torch.int64:
        raise ValueError("times must be an int64 matrix [B, T]")
    if lengths.shape != (times.size(0),) or lengths.dtype != torch.int64:
        raise ValueError("lengths must be an int64 vector [B]")
    if ((lengths < 1) | (lengths > times.size(1))).any():
        raise ValueError("lengths must be between 1 and T")
    end = lengths.to(times.device, non_blocking=True)[:, None] - 1  # [B, 1]
    valid = torch.arange(times.size(1), device=times.device) <= end  # [B, T]
    # Repeating the current event makes both quantities zero on padding. Keep
    # subtractions in int64 so a one-second interval survives large absolute times.
    ordered = torch.where(valid, times, times.gather(1, end))
    deltas = ordered.diff(dim=1, prepend=ordered[:, :1])  # [B, T]
    ages = ordered[:, -1:] - ordered  # [B, T]
    if not _order_verified:
        if (ordered[:, 1:] < ordered[:, :-1]).any():
            raise ValueError("Negative time gap between valid transactions")
        if (ages[:, 0] < 0).any():
            raise ValueError("Time span exceeds the int64 range")
    return torch.log1p(deltas.float()) / TIME_GAP_SCALE, torch.log1p(ages.float()) / TIME_GAP_SCALE


def encode_time_gaps(
    times: Tensor, lengths: Tensor, *, _order_verified: bool = False
) -> Tensor:
    """Encode [B, T] int64 seconds and [B] real lengths as [B, T] float32 gaps."""
    return encode_time_features(times, lengths, _order_verified=_order_verified)[0]


def encode_time_ages(
    times: Tensor, lengths: Tensor, *, _order_verified: bool = False
) -> Tensor:
    """Encode seconds before the current event [B, T] on the same fixed scale as gaps."""
    return encode_time_features(times, lengths, _order_verified=_order_verified)[1]


def iter_batches(
    rows: Tensor, batch_size: int, generator: torch.Generator | None
) -> Iterator[Tensor]:
    """Split CPU rows [N_split] into [B] batches, optionally shuffling once."""
    if rows.device.type != "cpu" or rows.ndim != 1 or rows.dtype != torch.int64:
        raise ValueError("rows must be a CPU int64 vector")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if generator is not None:
        rows = rows[torch.randperm(len(rows), generator=generator, device="cpu")]
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]


def validate_schema(schema: dict) -> None:
    """Check v3 model feature roles and chronological split boundaries."""
    if (not isinstance(schema, dict) or type(schema.get("format_version")) is not int
            or schema["format_version"] != 3):
        raise ValueError("Expected feature_schema.json format_version 3")
    n = schema.get("n_rows")
    if type(n) is not int or n <= 0:
        raise ValueError("Invalid feature_schema.json n_rows")
    expected = {name: list(bounds) for name, bounds in split_slices(n).items()}
    if schema.get("splits") != expected or any(
        type(i) is not int for bounds in schema["splits"].values() for i in bounds
    ):
        raise ValueError("Invalid chronological splits for n_rows")
    try:
        numeric, categorical = schema["numeric"], schema["categorical"]
        names, specs = numeric["columns"], categorical["columns"]
        scaled = numeric["scaled_range"][1]
        flag_start = len(names) - len(numeric["flags"])
        if (type(scaled) is not int or not 0 <= scaled <= flag_start
                or numeric["scaled_range"] != [0, scaled]
                or numeric["passthrough_range"] != [scaled, flag_start]
                or numeric["flag_range"] != [flag_start, len(names)]
                or names[flag_start:] != [flag["name"] for flag in numeric["flags"]]):
            raise ValueError("Inconsistent numeric columns or ranges")
        passthrough = names[scaled:flag_start]
        if (numeric["transform"] != "signed_log1p" or passthrough not in (CYCLICAL, CYCLICAL + AMOUNT)
                or categorical["min_count"] != MIN_COUNT):
            raise ValueError("Invalid v3 numeric transform, passthrough columns or min_count")
        if numeric["groups"] != numeric_groups(names[:scaled], passthrough, numeric["flags"]):
            raise ValueError("Inconsistent numeric groups")
        features = names + [spec["name"] for spec in specs]
        if (not all(isinstance(name, str) and name for name in features)
                or "card1" in names
                or set(schema["metadata_only_columns"]) != set(METADATA_ONLY_COLUMNS)
                or not set(features).isdisjoint(METADATA_ONLY_COLUMNS)
                or len(set(features)) != len(features)):
            raise ValueError("Duplicate or metadata-only columns in feature schema")
        if categorical["reserved_ids"] != {"pad": 0, "missing": 1, "unknown": 2}:
            raise ValueError("Invalid reserved_ids for categorical features")
        if not any(c["name"] == "card1" and c["kind"] == "numeric_code" for c in specs):
            raise ValueError("Expected card1 as a categorical numeric code")
        if any(type(c["cardinality"]) is not int or c["cardinality"] < 3 for c in specs):
            raise ValueError("Invalid categorical cardinality")
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"Malformed feature_schema.json: {error}") from error


def _validate_sequence(sequence: dict, n: int) -> None:
    """Enforce the same padding and length conventions for both sequence keys."""
    required = {
        "format_version": 3, "n_rows": n, "seq_len": SEQ_LEN, "pad_index": PAD_INDEX,
        "sequence_keys": list(SEQUENCE_KEYS),
        "padding_side": "right", "include_current_tx": True,
        "current_row_position": "seq_len[i] - 1", "pad_values": {"X_num": 0.0, "X_cat": 0},
    }
    for key, expected_value in required.items():
        if (not isinstance(sequence, dict) or type(sequence.get(key)) is not type(expected_value)
                or sequence[key] != expected_value):
            raise ValueError(f"Invalid sequence_metadata.json field {key}, expected {expected_value}")


def select_numeric_columns(numeric: dict, drop_groups: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve group ablations in schema order, including each source's flags."""
    groups = numeric["groups"]
    if len(set(drop_groups)) != len(drop_groups) or set(drop_groups) - groups.keys():
        raise ValueError(f"Unknown or repeated numeric groups in drop_groups: {drop_groups}")
    dropped = {name for group in drop_groups for name in groups[group]}
    return tuple(name for name in numeric["columns"] if name not in dropped)


def plr_column_indices(numeric: dict, columns: tuple[str, ...]) -> tuple[int, ...]:
    """Positions in [F_num] of retained scaled columns and amt_cents."""
    continuous = set(numeric["columns"][slice(*numeric["scaled_range"])])
    continuous.add("amt_cents")
    return tuple(i for i, name in enumerate(columns) if name in continuous)


@dataclass
class DeviceTable:
    schema: dict
    schema_sha256: str
    sequence_key: str
    drop_groups: tuple[str, ...]
    numeric_columns: tuple[str, ...]  # [F_num] after ablation, in original order
    x_num: Tensor           # [N, F_num] float32
    x_cat: Tensor           # [N, F_cat] int32
    y: Tensor               # [N] int64
    seq_idx: Tensor         # [N, T] int32
    transaction_dt: Tensor  # [N] int64
    seq_len: Tensor         # [N] int64 on CPU

    @property
    def device(self) -> torch.device:
        return self.x_num.device

    @property
    def cardinalities(self) -> tuple[int, ...]:
        return tuple(spec["cardinality"] for spec in self.schema["categorical"]["columns"])

    @property
    def plr_indices(self) -> tuple[int, ...]:
        return plr_column_indices(self.schema["numeric"], self.numeric_columns)

    @classmethod
    def load(
        cls, data_dir: Path, device: torch.device, sequence_key: str = "uid",
        drop_groups: tuple[str, ...] = (),
    ) -> "DeviceTable":
        if sequence_key not in SEQUENCE_KEYS:
            raise ValueError(f"Invalid sequence_key {sequence_key}")
        raw_schema = (data_dir / "feature_schema.json").read_bytes()
        schema = json.loads(raw_schema)
        validate_schema(schema)
        n = schema["n_rows"]
        sequence = json.loads((data_dir / "sequence_metadata.json").read_bytes())
        _validate_sequence(sequence, n)
        numeric = schema["numeric"]
        columns = select_numeric_columns(numeric, drop_groups)

        def read(name: str, dtype, *shape: int) -> np.ndarray:
            array = np.load(data_dir / f"{name}.npy", allow_pickle=False)
            if array.shape != shape or array.dtype != dtype:
                raise ValueError(
                    f"{name}.npy expected shape {shape} and dtype {np.dtype(dtype)}, "
                    f"got {array.shape} and {array.dtype}"
                )
            return array

        times = read("transaction_dt", np.int64, n)  # [N]
        ids = read("transaction_id", np.int64, n)  # [N], tie-order check only
        entities = read(sequence_key, np.int64, n)  # [N], history check only
        if int(times[-1]) - int(times[0]) > np.iinfo(np.int64).max:
            raise ValueError("transaction_dt span exceeds the int64 range")
        if np.any((times[1:] == times[:-1]) & (ids[1:] <= ids[:-1])):
            raise ValueError("transaction_id must increase for tied transaction_dt")
        idx = read(f"seq_idx_{sequence_key}", np.int32, n, sequence["seq_len"])
        lengths = read(f"seq_len_{sequence_key}", np.int64, n)
        # Compare only [N, T] indices and [N] lengths. This also checks cross-split
        # histories, right padding and causality without building [N, T, F] windows.
        expected_idx, expected_lengths = build_sequence_index(entities, times)
        if not np.array_equal(lengths, expected_lengths) or not np.array_equal(idx, expected_idx):
            raise ValueError(
                f"seq_idx_{sequence_key} or seq_len_{sequence_key} disagrees with causal histories"
            )

        specs = schema["categorical"]["columns"]
        x_cat = read("X_cat", np.int32, n, len(specs))
        limits = np.array([spec["cardinality"] for spec in specs])  # [F_cat]
        if np.any(x_cat.min(axis=0) < 1) or np.any(x_cat.max(axis=0) >= limits):
            raise ValueError("X_cat contains an ID outside the schema vocabulary")
        x_num = read("X_num", np.float32, n, len(numeric["columns"]))
        if drop_groups:
            retained = set(columns)
            keep = [i for i, name in enumerate(numeric["columns"]) if name in retained]
            x_num = np.take(x_num, keep, axis=1)  # [N, F_num] before any device transfer
        y = read("y", np.int64, n)
        return cls(
            schema=schema, schema_sha256=hashlib.sha256(raw_schema).hexdigest(),
            sequence_key=sequence_key, drop_groups=tuple(drop_groups), numeric_columns=columns,
            x_num=torch.from_numpy(x_num).to(device), x_cat=torch.from_numpy(x_cat).to(device),
            y=torch.from_numpy(y).to(device), seq_idx=torch.from_numpy(idx).to(device),
            transaction_dt=torch.from_numpy(times).to(device), seq_len=torch.from_numpy(lengths),
        )

    def split_rows(self, split: str) -> Tensor:
        """Return chronological [N_split] global row indices on CPU."""
        start, stop = self.schema["splits"][split]
        return torch.arange(start, stop, device="cpu", dtype=torch.int64)

    def batch(self, rows: Tensor) -> Batch:
        """Gather [B] CPU row numbers into device windows without reading row -1."""
        if rows.device.type != "cpu" or rows.ndim != 1 or rows.dtype != torch.int64:
            raise ValueError("rows must be a CPU int64 vector")
        lengths = self.seq_len.index_select(0, rows)  # [B] on CPU, rejects negative rows
        rows = rows.to(self.device, non_blocking=True)
        idx = self.seq_idx[rows]  # [B, T]
        pad = idx < 0
        safe = idx.clamp(min=0)
        x_num = self.x_num[safe].masked_fill_(pad.unsqueeze(-1), 0.0)  # [B, T, F_num]
        x_cat = self.x_cat[safe].masked_fill_(pad.unsqueeze(-1), 0)  # [B, T, F_cat]
        times = self.transaction_dt[safe].masked_fill_(pad, 0)  # [B, T]
        # The loader checked all histories on CPU. Avoid a CUDA scalar read per batch.
        gaps, ages = encode_time_features(times, lengths, _order_verified=times.is_cuda)
        return Batch(x_num, x_cat, gaps, ages, lengths, self.y[rows].float())
