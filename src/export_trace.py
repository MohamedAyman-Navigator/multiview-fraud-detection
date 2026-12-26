"""Export a frozen v3 residual-attention ensemble and verify a CPU-only TRACE replay."""

import argparse
import hashlib
import json
import math
import platform
import re
import shutil
from collections.abc import Iterable
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.special import expit
from torch import Tensor, nn

from Member_03_Preprocessing.preprocessing import FIRST_CATEGORY_ID
from Member_04_Sequence_Engineering.sequence_eng import (
    SEQ_LEN, SEQUENCE_KEYS, build_sequence_index, gather_windows,
)
from .hybrid.checkpoint import load_checkpoint
from .hybrid.data import encode_time_features, validate_schema
from .hybrid.model import ModelConfig, ResidualAttention


ROOT = Path(__file__).resolve().parents[1]
OPSET = 17
LOGIT_TOL = 1e-4
PROB_TOL = 1e-5
SOURCES = {"val": "Validation replay", "test": "Test replay"}
CHOICES = {
    "card4": {"visa", "mastercard", "discover", "american express"},
    "card6": {"credit", "debit"},
    "ProductCD": {"W", "C", "R", "H", "S"},
    "DeviceType": {"mobile", "desktop"},
}
DOMAIN = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _input_specs(config: ModelConfig) -> list[dict]:
    return [
        {"name": "x_num", "dtype": "float32", "shape": ["batch", SEQ_LEN, config.n_num]},
        {"name": "x_cat", "dtype": "int32", "shape": ["batch", SEQ_LEN, len(config.cardinalities)]},
        {"name": "gaps", "dtype": "float32", "shape": ["batch", SEQ_LEN]},
        {"name": "ages", "dtype": "float32", "shape": ["batch", SEQ_LEN]},
        {"name": "lengths", "dtype": "int64", "shape": ["batch"]},
    ]


def _last(values: Tensor, ends: Tensor) -> Tensor:
    """Gather [B, T, D] at the last real step [B], keeping a dynamic batch axis."""
    index = ends[:, None, None].expand(-1, 1, values.size(2))  # [B, 1, D]
    return values.gather(1, index).squeeze(1)  # [B, D]


class TraceEnsemble(nn.Module):
    """Share the trained layers, replacing only the packed recurrence for export."""

    def __init__(self, models: list[ResidualAttention], slope: float, intercept: float):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.slope, self.intercept = slope, intercept
        self.config = models[0].config
        self.eval()

    def _seed(
        self, model: ResidualAttention, numeric: Tensor, ids: Tensor,
        timing: Tensor, ends: Tensor, padded: Tensor,
    ) -> Tensor:
        # [B, T, F_num] and [B, T, F_cat] -> [B, T, D]. Dropout is identity in eval.
        embedded = [layer(ids[:, :, j]) for j, layer in enumerate(model.embeddings)]
        features = torch.cat([numeric, *embedded], dim=-1)
        projected = model.step_projection(torch.cat((features, timing), dim=-1))
        # A unidirectional LSTM cannot see right padding from a valid step.
        states, _ = model.lstm(projected)  # [B, T, H]
        last = _last(states, ends)  # [B, H]
        pooled = model.attention(states, last, timing, padded)  # [B, H]
        history = torch.cat((last, pooled), dim=-1)  # [B, 2H]
        current = _last(features, ends)  # [B, D]
        if model.plr is not None:
            periodic = model.plr(current[:, :self.config.n_num])  # [B, F_plr, d]
            current = torch.cat((current, periodic.flatten(1)), dim=-1)
        if model.adapter is not None:
            current = model.adapter(current)  # [B, k, D_tab]
            history = history[:, None, :].expand(-1, self.config.tabm_k, -1)
        fused = model.fusion(torch.cat((history, model.mlp(current)), dim=-1))
        return model.output(fused).mean(dim=1)  # [B, k] -> [B]

    def forward(
        self, x_num: Tensor, x_cat: Tensor, gaps: Tensor, ages: Tensor, lengths: Tensor
    ) -> Tensor:
        """[B, 16, F_num/F_cat], [B, 16] gaps and ages, [B] lengths -> [B] logits."""
        ends = lengths - 1
        padded = torch.arange(SEQ_LEN, device="cpu") > ends[:, None]  # [B, T]
        clip = self.config.clip
        numeric = x_num.clamp(-clip, clip).masked_fill(padded[..., None], 0)
        ids = x_cat.masked_fill(padded[..., None], 0)
        # Mask every step when disabled, retaining both inputs in the ONNX contract.
        mask = padded if self.config.use_time_gaps else torch.ones_like(padded)
        timing = torch.stack((gaps, ages), dim=-1).masked_fill(mask[..., None], 0)
        logits = [self._seed(m, numeric, ids, timing, ends, padded) for m in self.models]
        return self.slope * torch.stack(logits).mean(dim=0) + self.intercept  # [B]


def _load_run(run_dir: Path) -> tuple[TraceEnsemble, dict, float, dict]:
    report = json.loads((run_dir / "comparison.json").read_bytes())
    ensemble = report.get("ensemble")
    if not isinstance(ensemble, dict):
        raise ValueError("comparison.json requires a finished ensemble")
    seeds = report.get("seeds")
    if not isinstance(seeds, dict) or not seeds or any(
        seed.get("status") != "success" for seed in seeds.values()
    ):
        raise ValueError("Every seed must have status success")
    paths = ensemble.get("member_checkpoints")
    if not isinstance(paths, list) or len(paths) != len(seeds):
        raise ValueError("Expected one distinct ensemble checkpoint per seed")
    platt = ensemble["platt"]
    slope, intercept = float(platt["slope"]), float(platt["intercept"])
    threshold = float(ensemble["threshold"]["calibrated_probability"])
    if not 0 < slope < math.inf or not math.isfinite(intercept) or not 0 < threshold < 1:
        raise ValueError("Invalid ensemble calibration or threshold")

    models, hashes, seen = [], {}, set()
    for relative in paths:
        path = (run_dir / relative).resolve()
        if not path.is_relative_to(run_dir.resolve()) or path in seen:
            raise ValueError(f"Checkpoint outside run directory or repeated: {relative}")
        seen.add(path)
        model, saved = load_checkpoint(path, "cpu")
        if model.config.arch != "resattn":
            raise ValueError(f"Unsupported arch={model.config.arch!r}. TRACE requires resattn")
        if models:
            if model.config != models[0].config:
                raise ValueError("Ensemble members disagree on model config")
            for field in ("sequence_key", "numeric_columns", "schema_sha256"):
                if saved[field] != first[field]:
                    raise ValueError(f"Ensemble members disagree on {field}")
        else:
            first = saved
        models.append(model.eval())
        hashes[relative] = _sha256(path)
    return TraceEnsemble(models, slope, intercept), first, threshold, hashes


def _vocabulary(state: dict, specs: list[dict]) -> dict:
    """Map each displayed field to its X_cat column and train-only ID lookup."""
    if state.get("format_version") != 3:
        raise ValueError("Expected a v3 preprocessor")
    trained = {col["name"]: col for col in state["categorical"]}
    columns = {col["name"]: j for j, col in enumerate(specs)}
    lookup = {}
    for name in (*CHOICES, "P_emaildomain"):
        j = columns[name]
        categories = trained[name]["categories"]
        if len(categories) + FIRST_CATEGORY_ID != specs[j]["cardinality"]:
            raise ValueError(f"Train vocabulary disagrees with schema for {name}")
        values = [None] * FIRST_CATEGORY_ID  # padding, missing and unknown
        for value in categories:
            if name == "P_emaildomain":
                valid = len(value) <= 120 and DOMAIN.fullmatch(value) is not None
            else:
                valid = value in CHOICES[name]
            values.append(value if valid else None)
        lookup[name] = j, values
    return lookup


class ReplayTable:
    """Label-free prefix ending at the split boundary, including earlier history."""

    def __init__(self, data_dir: Path, split: str, saved: dict, config: ModelConfig):
        raw = (data_dir / "feature_schema.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != saved["schema_sha256"]:
            raise ValueError("feature_schema.json hash disagrees with checkpoint schema_sha256")
        schema = json.loads(raw)
        validate_schema(schema)
        self.start, self.stop = schema["splits"][split]
        key = saved["sequence_key"]
        if key not in SEQUENCE_KEYS:
            raise ValueError(f"Invalid sequence_key: {key}")
        numeric = schema["numeric"]["columns"]
        specs = schema["categorical"]["columns"]
        self.keep = [numeric.index(name) for name in saved["numeric_columns"]]
        if (len(self.keep) != config.n_num or self.keep != sorted(set(self.keep))
                or tuple(c["cardinality"] for c in specs) != config.cardinalities):
            raise ValueError("Checkpoint input selection disagrees with feature_schema.json")

        def read(name, dtype, *dims):
            array = np.load(data_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if array.shape != (schema["n_rows"], *dims) or array.dtype != dtype:
                raise ValueError(f"Unexpected shape or dtype for {name}.npy")
            return array[:self.stop]  # [N_prefix, ...] before indexing or reductions

        self.times = read("transaction_dt", np.int64)  # [N_prefix]
        self.ids = read("transaction_id", np.int64)
        self.cards = read("card1", np.int64)
        self.amounts = read("transaction_amt", np.float64)
        self.indices = read(f"seq_idx_{key}", np.int32, SEQ_LEN)  # [N_prefix, T]
        self.lengths = read(f"seq_len_{key}", np.int64)
        # Verify the latest same-entity steps, including padding and cross-split history.
        if np.any((self.times[1:] == self.times[:-1]) & (self.ids[1:] <= self.ids[:-1])):
            raise ValueError("Expected increasing transaction IDs for tied times")
        indices, lengths = build_sequence_index(read(key, np.int64), self.times)
        if not np.array_equal(self.indices, indices) or not np.array_equal(self.lengths, lengths):
            raise ValueError(f"Invalid causal histories for {key}")
        self.x_num = read("X_num", np.float32, len(numeric))  # [N_prefix, F_all]
        self.x_cat = read("X_cat", np.int32, len(specs))  # [N_prefix, F_cat]
        self.lookup = _vocabulary(joblib.load(data_dir / "preprocessor.joblib"), specs)

    def eligible(self) -> np.ndarray:
        """Return [M, 6] global indices, five prior rows followed by the current one."""
        valid = (
            (self.amounts > 0) & (self.amounts <= 10_000_000)
            & (self.times >= 0) & (self.times <= 2_147_483_647)
            & (self.cards >= 1) & (self.cards <= 999_999)
        )  # [N_prefix]
        for j, values in self.lookup.values():
            ids = self.x_cat[:, j]  # [N_prefix]
            allowed = np.array([v is not None for v in values])
            if np.any((ids < 0) | (ids >= len(allowed))):
                raise ValueError("X_cat contains an ID outside the train vocabulary")
            valid &= allowed[ids]
        rows = self.start + np.flatnonzero(self.lengths[self.start:] >= 6)  # [R]
        steps = self.lengths[rows, None] - 6 + np.arange(6)
        six = self.indices[rows[:, None], steps]  # [R, 6], never padded
        times = self.times[six]
        keep = (valid[six].all(axis=1)
                & (self.cards[six] == self.cards[rows, None]).all(axis=1)
                & (times[:, 1:] > times[:, :-1]).all(axis=1))
        return six[keep]

    def sample(self, six: np.ndarray) -> dict:
        """Convert six eligible indices [6] to the public, unlabeled TRACE sample."""
        def row(i):
            return {
                "TransactionAmt": float(self.amounts[i]), "TransactionDT": int(self.times[i]),
                "card1": int(self.cards[i]),
                **{name: values[self.x_cat[i, j]] for name, (j, values) in self.lookup.items()},
            }

        return {
            "TransactionID": str(self.ids[six[-1]]), "current": row(six[-1]),
            "history": [row(i) for i in six[:-1]],
        }

    def windows(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        """Gather [B] current rows with their full, zero-padded [B, T, ...] model history."""
        index = self.indices[rows]  # [B, T]
        lengths = self.lengths[rows]  # [B]
        times = gather_windows(self.times[:, None], index).squeeze(-1)  # [B, T]
        gaps, ages = encode_time_features(torch.from_numpy(times), torch.from_numpy(lengths))
        return {
            "x_num": np.take(gather_windows(self.x_num, index), self.keep, axis=2),  # [B, T, F_num]
            "x_cat": gather_windows(self.x_cat, index),  # [B, T, F_cat]
            "gaps": gaps.numpy(), "ages": ages.numpy(), "lengths": lengths,
        }


def _check_graph(path: Path, specs: list[dict]) -> None:
    model = onnx.load(path, load_external_data=False)
    if [(item.domain, item.version) for item in model.opset_import] != [("", OPSET)]:
        raise ValueError(f"Expected ONNX opset {OPSET}")
    graph = model.graph
    if any(t.external_data or t.data_location == onnx.TensorProto.EXTERNAL
           for t in graph.initializer):
        raise ValueError("ONNX external data is not allowed")
    onnx.checker.check_model(model)

    def signature(value):
        tensor = value.type.tensor_type
        return {
            "name": value.name,
            "dtype": str(onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)),
            "shape": [d.dim_param or d.dim_value for d in tensor.shape.dim],
        }

    output = {"name": "score", "dtype": "float32", "shape": ["batch"]}
    if ([signature(v) for v in graph.input] != specs
            or [signature(v) for v in graph.output] != [output]):
        raise ValueError("ONNX inputs or output disagree with the TRACE contract")


@torch.no_grad()
def _export_graph(path: Path, model: TraceEnsemble, example: dict) -> ort.InferenceSession:
    """Trace one [1, T, ...] example and check the dynamic graph before running it."""
    specs = _input_specs(model.config)
    names = [spec["name"] for spec in specs]
    args = tuple(torch.from_numpy(example[name][:1]) for name in names)
    torch.onnx.export(
        model.eval(), args, str(path), input_names=names, output_names=["score"],
        dynamic_axes={name: {0: "batch"} for name in [*names, "score"]},
        opset_version=OPSET, dynamo=False, external_data=False,
    )
    _check_graph(path, specs)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def _parity(
    model: TraceEnsemble, session: ort.InferenceSession,
    batches: Iterable[dict[str, np.ndarray]], threshold: float,
) -> tuple[np.ndarray, dict]:
    """Compare CPU ONNX to the original packed forwards, never the export wrapper."""
    model.eval()
    references, outputs = [], []
    names = [spec["name"] for spec in _input_specs(model.config)]
    for batch in batches:
        args = tuple(torch.from_numpy(batch[name]) for name in names)
        # Each original forward averages its own TabM logits [B, k] -> [B].
        mean = torch.stack([member(*args) for member in model.models]).mean(0)  # [B]
        reference = model.slope * mean.numpy().astype(np.float64) + model.intercept
        output, = session.run(["score"], batch)  # [B] float32
        if (reference.shape != batch["lengths"].shape or output.shape != reference.shape
                or not np.isfinite(reference).all() or not np.isfinite(output).all()):
            raise ValueError("Parity check requires finite logit vectors of shape [B]")
        references.append(reference)
        outputs.append(output)

    reference = np.concatenate(references)  # [K]
    actual = np.concatenate(outputs).astype(np.float64)  # [K]
    p, q = expit(reference), expit(actual)
    changed = (p >= threshold) != (q >= threshold)
    near = np.abs(p - threshold) <= PROB_TOL
    result = {
        "rows": len(reference),
        "max_logit_diff": float(np.max(np.abs(reference - actual))),
        "max_probability_diff": float(np.max(np.abs(p - q))),
        "decision_mismatches": int(np.count_nonzero(changed & ~near)),
        "near_threshold_changes": int(np.count_nonzero(changed & near)),
    }
    if (result["max_logit_diff"] > LOGIT_TOL or result["max_probability_diff"] > PROB_TOL
            or result["decision_mismatches"]):
        raise ValueError(f"ONNX parity failed: {result}")
    return reference.astype(np.float32), {"passed": True, **result}


def _evenly_spaced(rows: np.ndarray, limit: int) -> np.ndarray:
    """Keep complete rows in chronological order, evenly subsampling the first axis."""
    if len(rows) <= limit:
        return rows
    return rows[np.linspace(0, len(rows) - 1, limit, dtype=np.int64)]


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _destination(out_dir: Path) -> Path:
    protected = {"artifacts", "runs", "member_03_preprocessing", "member_04_sequence_engineering"}
    if out_dir.is_symlink() or out_dir.exists():
        raise FileExistsError(f"Output already exists: {out_dir}")
    path = out_dir.resolve()
    if any(part.casefold() in protected for part in path.parts):
        raise ValueError(f"Refusing to write inside a protected directory: {path}")
    return path


def export_bundle(
    run_dir: Path, out_dir: Path, *, data_dir: Path = ROOT / "artifacts" / "v3",
    split: str = "val", max_rows: int = 500, name: str | None = None,
    confirm_test_split: bool = False,
) -> dict:
    """Publish exactly one verified, self-contained bundle, or leave no output."""
    if split not in SOURCES or max_rows < 1:
        raise ValueError("Expected split val or test and positive --max-rows")
    if split == "test" and not confirm_test_split:
        raise ValueError("--split test requires --confirm-test-split")
    out_dir = _destination(out_dir)
    run_dir = run_dir.resolve()
    model, saved, threshold, hashes = _load_run(run_dir)
    table = ReplayTable(data_dir, split, saved, model.config)
    eligible = table.eligible()  # [M, 6]
    if not len(eligible):
        raise ValueError(f"No eligible TRACE samples in {split}")
    selected = _evenly_spaced(eligible, max_rows)  # [K, 6]
    rows = selected[:, -1]  # [K]
    ids = table.ids[rows].astype(str)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate replay TransactionID")
    windows = table.windows(rows)
    features = {
        "format": "trace-v3", "name": name or run_dir.name, "source": SOURCES[split],
        "split": split, "threshold": threshold, "output": "logit",
        "sequence_key": saved["sequence_key"], "schema_sha256": saved["schema_sha256"],
        "inputs": _input_specs(model.config), "n_rows": len(rows),
    }
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # Inherit the parent's ACL. Windows can deny access to mode-0700 temp folders.
    stage = out_dir.with_name(f".{out_dir.name}-{uuid4().hex}")
    stage.mkdir()
    try:
        session = _export_graph(stage / "hybrid.onnx", model, windows)
        replay = ({k: v[i:i + 1] for k, v in windows.items()} for i in range(len(rows)))
        reference, single = _parity(model, session, replay, threshold)
        # Cover the whole split without applying TRACE's validity or length filters.
        checks = _evenly_spaced(np.arange(table.start, table.stop), 2048)  # [N_check]
        batches = (table.windows(checks[i:i + 128]) for i in range(0, len(checks), 128))
        _, batched = _parity(model, session, batches, threshold)
        del session

        _write_json(stage / "features.json", features)
        with (stage / "test.jsonl").open("x", encoding="utf-8") as stream:
            for six in selected:
                print(json.dumps(table.sample(six), allow_nan=False), file=stream)
        np.savez(stage / "windows.npz", TransactionID=ids, **windows, reference_logit=reference)
        files = ("hybrid.onnx", "features.json", "test.jsonl", "windows.npz")
        if {p.name for p in stage.iterdir()} != set(files):
            raise ValueError("Unexpected files in TRACE bundle, ONNX must be self-contained")
        verification = {
            "run": run_dir.name, "member_checkpoint_sha256": hashes,
            "git_commit": saved.get("git_commit"),
            "versions": {
                "python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__, "onnx": onnx.__version__,
                "onnxruntime": ort.__version__, "joblib": joblib.__version__,
            },
            "eligible_rows": len(eligible), "exported_rows": len(rows),
            "parity": {"replay": single, "split": batched},
            "sha256": {filename: _sha256(stage / filename) for filename in files},
        }
        _write_json(stage / "verification.json", verification)
        stage.rename(_destination(out_dir))
    except BaseException:
        shutil.rmtree(stage)
        raise
    return verification


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "artifacts" / "v3")
    parser.add_argument("--split", choices=SOURCES, default="val")
    parser.add_argument("--max-rows", type=int, default=500)
    parser.add_argument("--name")
    parser.add_argument("--confirm-test-split", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = export_bundle(**vars(args))
    except KeyError as error:
        parser.exit(1, f"TRACE export failed: missing field {error}\n")
    except Exception as error:
        parser.exit(1, f"TRACE export failed: {error}\n")
    print(f"Verified {report['exported_rows']} replay rows in {args.out_dir}")
    return 0


if __name__ == "__main__":
    torch.set_num_threads(1)  # Avoid thread pool overhead in the one-row parity pass.
    raise SystemExit(main())
