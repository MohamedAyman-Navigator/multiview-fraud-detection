"""Validate the v2 flat table and gather causal, right-padded windows on device."""

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from Member_03_Preprocessing.preprocessing import METADATA_ONLY_COLUMNS, split_slices
from Member_04_Sequence_Engineering.sequence_eng import PAD_INDEX, SEQ_LEN, build_sequence_index


TIME_GAP_SCALE = math.log1p(30 * 24 * 60 * 60)


@dataclass
class Batch:
    x_num: Tensor    # [B, T, F_num] float32
    x_cat: Tensor    # [B, T, F_cat] int32
    gaps: Tensor     # [B, T] float32
    lengths: Tensor  # [B] int64, always on CPU
    y: Tensor        # [B] float32


def encode_time_gaps(
    times: Tensor, lengths: Tensor, *, _order_verified: bool = False
) -> Tensor:
    """Encode [B, T] int64 seconds and [B] real lengths as [B, T] float32 gaps."""
    if times.ndim != 2 or times.dtype != torch.int64:
        raise ValueError("times must be an int64 matrix [B, T]")
    if lengths.shape != (times.size(0),) or lengths.dtype != torch.int64:
        raise ValueError("lengths must be an int64 vector [B]")
    if ((lengths < 1) | (lengths > times.size(1))).any():
        raise ValueError("lengths must be between 1 and T")
    steps = torch.arange(1, times.size(1), device=times.device)
    valid = steps < lengths.to(times.device, non_blocking=True)[:, None]  # [B, T-1]
    deltas = times.diff(dim=1).masked_fill_(~valid, 0)  # [B, T-1] subtract before casting
    if not _order_verified and (deltas < 0).any():
        raise ValueError("Negative time gap between valid transactions")
    gaps = torch.zeros_like(times, dtype=torch.float32)  # [B, T]
    gaps[:, 1:] = torch.log1p(deltas.float()) / TIME_GAP_SCALE
    return gaps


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


def _validate_metadata(schema: dict, sequence: dict) -> None:
    """Check model feature roles, split boundaries and the v2 padding convention."""
    if (not isinstance(schema, dict) or type(schema.get("format_version")) is not int
            or schema["format_version"] != 2):
        raise ValueError("Expected feature_schema.json format_version 2")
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
        scaled = len(names) - len(numeric["flags"])
        if (numeric["scaled_range"] != [0, scaled]
                or numeric["flag_range"] != [scaled, len(names)]
                or names[scaled:] != [flag["name"] for flag in numeric["flags"]]):
            raise ValueError("Inconsistent numeric columns or ranges")
        features = names + [spec["name"] for spec in specs]
        if (not all(isinstance(name, str) and name for name in features)
                or set(schema["metadata_only_columns"]) != set(METADATA_ONLY_COLUMNS)
                or not set(features).isdisjoint(METADATA_ONLY_COLUMNS)
                or len(set(features)) != len(features)):
            raise ValueError("Duplicate or metadata-only columns in feature schema")
        if categorical["reserved_ids"] != {"pad": 0, "missing": 1, "unknown": 2}:
            raise ValueError("Invalid reserved_ids for categorical features")
        if any(type(c["cardinality"]) is not int or c["cardinality"] < 3 for c in specs):
            raise ValueError("Invalid categorical cardinality")
    except (KeyError, TypeError) as error:
        raise ValueError(f"Malformed feature_schema.json: {error}") from error

    required = {
        "format_version": 2, "n_rows": n, "seq_len": SEQ_LEN, "pad_index": PAD_INDEX,
        "padding_side": "right", "include_current_tx": True,
        "current_row_position": "seq_len[i] - 1", "pad_values": {"X_num": 0.0, "X_cat": 0},
    }
    for key, expected_value in required.items():
        if (not isinstance(sequence, dict) or type(sequence.get(key)) is not type(expected_value)
                or sequence[key] != expected_value):
            raise ValueError(f"Invalid sequence_metadata.json field {key}")


@dataclass
class DeviceTable:
    schema: dict
    schema_sha256: str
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

    @classmethod
    def load(cls, data_dir: Path, device: torch.device) -> "DeviceTable":
        raw_schema = (data_dir / "feature_schema.json").read_bytes()
        schema = json.loads(raw_schema)
        sequence = json.loads((data_dir / "sequence_metadata.json").read_bytes())
        _validate_metadata(schema, sequence)
        n = schema["n_rows"]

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
        cards = read("card1", np.int64, n)  # [N], history check only
        if np.any((times[1:] == times[:-1]) & (ids[1:] <= ids[:-1])):
            raise ValueError("transaction_id must increase for tied transaction_dt")
        idx = read("seq_idx", np.int32, n, sequence["seq_len"])
        lengths = read("seq_len", np.int64, n)
        # Compare only [N, T] indices and [N] lengths. This also checks cross-split
        # histories, right padding and causality without building [N, T, F] windows.
        expected_idx, expected_lengths = build_sequence_index(cards, times)
        if not np.array_equal(lengths, expected_lengths) or not np.array_equal(idx, expected_idx):
            raise ValueError("seq_idx or seq_len disagrees with causal card histories")

        specs = schema["categorical"]["columns"]
        x_cat = read("X_cat", np.int32, n, len(specs))
        limits = np.array([spec["cardinality"] for spec in specs])  # [F_cat]
        if np.any(x_cat.min(axis=0) < 1) or np.any(x_cat.max(axis=0) >= limits):
            raise ValueError("X_cat contains an ID outside the schema vocabulary")
        x_num = read("X_num", np.float32, n, len(schema["numeric"]["columns"]))
        y = read("y", np.int64, n)
        return cls(
            schema=schema, schema_sha256=hashlib.sha256(raw_schema).hexdigest(),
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
        gaps = encode_time_gaps(times, lengths, _order_verified=times.is_cuda)
        return Batch(x_num, x_cat, gaps, lengths, self.y[rows].float())
