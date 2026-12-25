"""Portable model checkpoints and validation-only reload checks."""

import os
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import Tensor

from .data import (
    SEQUENCE_KEYS, DeviceTable, iter_batches, plr_column_indices, select_numeric_columns,
    validate_schema,
)
from .metrics import calibrated_probs
from .model import FraudModel, ModelConfig, build_model


CHECKPOINT_VERSION = 3


def cpu_state(model: FraudModel) -> dict[str, Tensor]:
    """Snapshot each parameter, including independent storage when training on CPU."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def _input_metadata(meta: dict, config: ModelConfig) -> dict:
    """Validate the mapping between a saved v3 schema and model input dimensions."""
    schema = meta["feature_schema"]
    validate_schema(schema)
    key = meta.get("sequence_key", "uid")
    if key not in SEQUENCE_KEYS:
        raise ValueError("Invalid checkpoint sequence_key")
    dropped = tuple(meta.get("drop_groups", ()))
    numeric = schema["numeric"]
    columns = select_numeric_columns(numeric, dropped)
    cards = tuple(c["cardinality"] for c in schema["categorical"]["columns"])
    if len(columns) != config.n_num or cards != config.cardinalities:
        raise ValueError("Checkpoint input widths or cardinalities disagree with model config")
    if config.plr_dim and config.plr_indices != plr_column_indices(numeric, columns):
        raise ValueError("Checkpoint PLR indices disagree with ordered numeric columns")
    retained = set(columns)
    return {
        "sequence_key": key, "drop_groups": list(dropped), "numeric_columns": list(columns),
        "dropped_columns": [name for name in numeric["columns"] if name not in retained],
    }


def save_checkpoint(path: Path, model: FraudModel, meta: dict) -> None:
    """Write a complete checkpoint beside its destination, then atomically publish it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite checkpoint {path}")
    payload = {
        **meta,
        **(_input_metadata(meta, model.config) if "feature_schema" in meta else {}),
        "format_version": CHECKPOINT_VERSION,
        "arch": model.config.arch,
        "state_dict": cpu_state(model),
        "model_config": asdict(model.config),
        "time_gap_scale": model.config.time_gap_scale,
        "torch_version": str(torch.__version__),
    }
    temp = NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False)
    try:
        with temp:
            torch.save(payload, temp)
        # Close first so the rename also works on Windows.
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def load_checkpoint(
    path: Path, device: str | torch.device = "cpu"
) -> tuple[FraudModel, dict]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Expected checkpoint format_version {CHECKPOINT_VERSION}")
    config = ModelConfig(**payload["model_config"])
    if payload.get("arch") != config.arch:
        raise ValueError("Checkpoint arch disagrees with model config")
    if "feature_schema" in payload:
        for field, expected in _input_metadata(payload, config).items():
            if payload.get(field) != expected:
                raise ValueError(f"Checkpoint {field} disagrees with feature schema")
    if payload["time_gap_scale"] != config.time_gap_scale:
        raise ValueError("Checkpoint time-gap scale disagrees with model config")
    model = build_model(config).to(device)
    model.load_state_dict(payload.pop("state_dict"))
    return model.eval(), payload


@contextmanager
def tf32_mode(device: torch.device, enabled: bool):
    """Set the PyTorch 2.11 matmul and cuDNN precision controls for this scope."""
    if device.type != "cuda":
        yield
        return
    cudnn = torch.backends.cudnn
    backends = (torch.backends.cuda.matmul, cudnn, cudnn.rnn, cudnn.conv)
    previous = [backend.fp32_precision for backend in backends]
    try:
        for backend in backends:
            backend.fp32_precision = "tf32" if enabled else "ieee"
        yield
    finally:
        for backend, precision in zip(backends, previous):
            backend.fp32_precision = precision


@torch.inference_mode()
def predict_logits(
    model: FraudModel, table: DeviceTable, rows: Tensor, batch_size: int
) -> np.ndarray:
    """Evaluate [N_split] CPU row numbers in order and return [N_split] float32 logits."""
    model.eval()
    device = next(model.parameters()).device
    outputs = []
    with torch.autocast(device_type=device.type, enabled=False):
        for indices in iter_batches(rows, batch_size, None):
            batch = table.batch(indices)
            # Only the CPU reload of a CUDA run transfers already-gathered windows.
            outputs.append(model(
                batch.x_num.to(device), batch.x_cat.to(device),
                batch.gaps.to(device), batch.ages.to(device), batch.lengths,
            ))  # [B]
    return torch.cat(outputs).cpu().numpy()  # [N_split]


def _cpu_parity_rows(rows: Tensor, lengths: Tensor, width: int) -> Tensor:
    """Sample [K] from [N_val] row IDs, retaining short histories from [N] lengths."""
    limit = 4096
    if len(rows) <= limit:
        return rows
    sample = rows[torch.linspace(0, len(rows) - 1, steps=limit).long()]
    if not (lengths[sample] < width).any():
        short = rows[lengths[rows] < width]
        if len(short):
            sample[-1] = short[0]
    return sample


def _max_diff(a: np.ndarray, b: np.ndarray) -> float | None:
    """Keep a failed non-finite comparison of [N] vectors representable in strict JSON."""
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    return float(np.max(np.abs(a.astype(np.float64) - b)))


@torch.no_grad()
def reload_parity(
    path: Path, model: FraudModel, table: DeviceTable, threshold: float,
    platt: tuple[float, float], batch_size: int = 2048, *,
    validation_logits: np.ndarray | None = None,
) -> dict:
    """Compare live validation outputs with the on-disk model and decision rule."""
    rows = table.split_rows("val")  # [N_val]
    if validation_logits is None:
        validation_logits = predict_logits(model, table, rows, batch_size)
    reloaded, saved = load_checkpoint(path, table.device)
    if "feature_schema" in saved and (
        saved["schema_sha256"] != table.schema_sha256 or saved["sequence_key"] != table.sequence_key
        or tuple(saved["numeric_columns"]) != table.numeric_columns
    ):
        raise ValueError("Checkpoint input selection disagrees with the validation table")
    same = predict_logits(reloaded, table, rows, batch_size)  # [N_val]
    same_diff = _max_diff(validation_logits, same)

    sample = _cpu_parity_rows(rows, table.seq_len, table.seq_idx.size(1))  # [K]
    if table.device.type == "cpu":
        # Both full validation passes already ran in float32 on CPU. The split is
        # contiguous, so convert global row IDs to offsets into the two predictions.
        offsets = (sample - rows[0]).numpy()  # [K]
        reference, cpu = validation_logits[offsets], same[offsets]
    else:
        cpu_model, saved = load_checkpoint(path, "cpu")
        with tf32_mode(table.device, enabled=False):
            reference = predict_logits(model, table, sample, batch_size)  # [K]
            cpu = predict_logits(cpu_model, table, sample, batch_size)  # [K]
    saved_threshold = saved["threshold"]["logit"]
    saved_platt = (saved["platt"]["slope"], saved["platt"]["intercept"])
    cpu_diff = _max_diff(reference, cpu)
    prob_diff = _max_diff(calibrated_probs(reference, platt), calibrated_probs(cpu, saved_platt))
    # A midpoint between adjacent float32 scores must not round to the lower score.
    reference, cpu = reference.astype(np.float64), cpu.astype(np.float64)  # [K]
    changed = (reference >= threshold) != (cpu >= saved_threshold)
    near = (np.abs(reference - threshold) <= 1e-3) | (np.abs(cpu - saved_threshold) <= 1e-3)
    mismatches = int(np.count_nonzero(changed & ~near))
    rule_matches = saved_threshold == threshold and saved_platt == platt
    passed = (
        same_diff is not None and same_diff <= 1e-5
        and cpu_diff is not None and cpu_diff <= 1e-3
        and prob_diff is not None and prob_diff <= 1e-3
        and mismatches == 0 and rule_matches
    )
    return {
        "passed": bool(passed),
        "same_device_rows": len(rows),
        "same_device_max_logit_diff": same_diff,
        "cpu_rows": len(sample),
        "cpu_short_rows": int((table.seq_len[sample] < table.seq_idx.size(1)).sum()),
        "cpu_max_logit_diff": cpu_diff,
        "cpu_max_calibrated_probability_diff": prob_diff,
        "decision_mismatches": mismatches,
        "decision_rule_matches": bool(rule_matches),
    }
