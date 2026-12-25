"""Fit train-only statistics and write the flat v3 transaction table."""

import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__:
    from .causal_features import CAUSAL_COLUMNS, ENTITY_COLUMNS, causal_features, entity_ids
else:  # Direct invocation of preprocessing.py
    from causal_features import CAUSAL_COLUMNS, ENTITY_COLUMNS, causal_features, entity_ids


PAD_ID, MISSING_ID, UNKNOWN_ID, FIRST_CATEGORY_ID = 0, 1, 2, 3
MIN_COUNT = 10
METADATA_ONLY_COLUMNS = ("TransactionID", "isFraud", "TransactionDT", "uid", "broad")
CYCLICAL = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
AMOUNT = ["amt_cents", "amt_subcent"]
STRING_CATEGORICAL_COLUMNS = (
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29",
    "id_30", "id_31", "id_33", "id_34", "id_35", "id_36", "id_37",
    "id_38", "DeviceType", "DeviceInfo",
)
NUMERIC_CODE_COLUMNS = (
    "card2", "card3", "card5", "addr1", "addr2", "id_13", "id_14",
    "id_17", "id_18", "id_19", "id_20", "id_21", "id_22", "id_24",
    "id_25", "id_26", "id_32", "card1",
)
CATEGORICAL_COLUMNS = STRING_CATEGORICAL_COLUMNS + NUMERIC_CODE_COLUMNS
METADATA_FILES = {
    "isFraud": "y.npy",
    "TransactionDT": "transaction_dt.npy",
    "card1": "card1.npy",
    "TransactionID": "transaction_id.npy",
}
OUTPUT_FILES = (
    "X_num.npy", "X_cat.npy", *METADATA_FILES.values(),
    "uid.npy", "broad.npy", "transaction_amt.npy",
    "preprocessor.joblib", "feature_schema.json",
)


def sort_and_limit(df: pd.DataFrame, max_rows: int | None = None) -> pd.DataFrame:
    """Order ties by transaction ID before limiting the chronological prefix."""
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive")
    ordered = df.sort_values(["TransactionDT", "TransactionID"], ignore_index=True)
    return ordered.iloc[:max_rows]  # [N, C]


def split_slices(n: int) -> dict[str, tuple[int, int]]:
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    if not 0 < train_end < val_end < n:
        raise ValueError("train, val and test splits must all be nonempty")
    return {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, n)}


def _numeric(column: pd.Series) -> pd.Series:
    """Validate a numeric feature, code or metadata column without imputing it."""
    try:
        values = pd.to_numeric(column, errors="raise")  # [N]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Cannot convert {column.name} to numeric") from exc
    # pandas can silently turn an empty string into NaN even with errors="raise".
    if values.dtype != column.dtype and (values.isna() & column.notna()).any():
        raise ValueError(f"Cannot convert {column.name} to numeric")
    if np.iscomplexobj(values) or np.isinf(values).any():
        raise ValueError(f"{column.name} contains complex or infinite values")
    return values


def _float_values(column: pd.Series) -> np.ndarray:
    # A private [N] buffer lets us impute in place without modifying the input.
    return _numeric(column).to_numpy(dtype=np.float64, na_value=np.nan, copy=True)


def signed_log1p(values: np.ndarray) -> np.ndarray:
    """Compress both tails of a numeric column [N] before train-only imputation."""
    return np.sign(values) * np.log1p(np.abs(values))


def _passthrough(df: pd.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
    """Unscaled time and amount features, one [N] array per column."""
    output = {}
    if "hour_sin" in columns:
        seconds = _float_values(df["TransactionDT"])  # [N]
        hour = 2 * np.pi * (seconds % 86400) / 86400
        weekday = 2 * np.pi * (np.floor(seconds / 86400) % 7) / 7
        output.update(hour_sin=np.sin(hour), hour_cos=np.cos(hour),
                      weekday_sin=np.sin(weekday), weekday_cos=np.cos(weekday))
    if "amt_cents" in columns:
        amounts = _float_values(df["TransactionAmt"])  # [N]
        cents = amounts * 100
        output.update(amt_cents=amounts - np.floor(amounts),
                      amt_subcent=np.abs(cents - np.rint(cents)) > 1e-6)
    return output


def numeric_groups(scaled: list[str], passthrough: list[str], flags: list[dict]) -> dict:
    """Partition ordered numeric names, assigning each flag to its mask source."""
    groups = {"base": [], "causal_uid": [], "causal_broad": [], "cyclical": [], "amount": []}
    for name in scaled:
        group = f"causal_{name.split('_')[0]}" if name in CAUSAL_COLUMNS else "base"
        groups[group].append(name)
    for name in passthrough:
        groups["cyclical" if name in CYCLICAL else "amount"].append(name)
    for flag in flags:
        source = flag["source"]
        if source not in scaled:
            raise ValueError(f"Invalid flag source {source}")
        group = next(names for names in groups.values() if source in names)
        group.append(flag["name"])
    return groups


def _category_levels(column: pd.Series, kind: str) -> tuple[np.ndarray, list[str]]:
    """Canonicalize distinct values once. Local codes [N] are -1 for missing."""
    if kind == "numeric_code":
        codes, levels = pd.factorize(_numeric(column), sort=True)
        # Sort numerically before formatting, including for negative codes.
        categories = [
            str(int(x)) if float(x).is_integer() else repr(float(x)) for x in levels
        ]
    else:
        if column.isin([np.inf, -np.inf]).any():
            raise ValueError(f"{column.name} contains infinite values")
        codes, levels = pd.factorize(column.astype("string"), sort=True)
        categories = levels.tolist()
    return codes, categories


def fit_preprocessor(train_df: pd.DataFrame) -> dict:
    """Learn statistics, missing-mask groups and vocabularies from [N_train, C]."""
    if train_df.empty:
        raise ValueError("Training data must be nonempty")
    base = [
        name for name in train_df
        if name not in METADATA_ONLY_COLUMNS and name not in CATEGORICAL_COLUMNS
    ]
    # Also support fitting isolated columns without requiring a transaction history.
    history = (causal_features(train_df) if set(ENTITY_COLUMNS).issubset(train_df)
               else pd.DataFrame(index=train_df.index))  # [N_train, 14] or [N_train, 0]
    numeric = base + list(history)
    passthrough = (CYCLICAL if "TransactionDT" in train_df else []) + (
        AMOUNT if "TransactionAmt" in train_df else []
    )
    medians = np.zeros(len(numeric), dtype=np.float64)  # [F_scaled]
    means = np.zeros_like(medians)
    scales = np.ones_like(medians)
    groups = {}
    for j, name in enumerate(numeric):
        column = history[name] if name in history else train_df[name]
        values = signed_log1p(_float_values(column))  # [N_train]
        missing = np.isnan(values)
        if missing.all():
            continue  # The defaults are median 0, mean 0 and scale 1.
        if missing.any():
            key = np.packbits(missing).tobytes()
            group = groups.setdefault(
                key, {"name": f"{name}__missing", "source": name, "columns": []}
            )
            group["columns"].append(name)
        medians[j] = np.nanmedian(values)
        values[missing] = medians[j]
        if (values == values[0]).all():
            # A rounded mean can give a constant like 0.1 a spurious nonzero std.
            means[j] = values[0]
        else:
            means[j] = values.mean()
            scales[j] = values.std(ddof=0) or 1.0
        if not np.isfinite([medians[j], means[j], scales[j]]).all():
            raise ValueError(f"Non-finite training statistics for {name}")

    categorical = []
    # Keep v2 categorical order and append the encoded card, separate from raw metadata.
    for name in [c for c in train_df if c != "card1"] + ["card1"]:
        if name in CATEGORICAL_COLUMNS and name in train_df:
            kind = "numeric_code" if name in NUMERIC_CODE_COLUMNS else "string"
            codes, levels = _category_levels(train_df[name], kind)
            counts = np.bincount(codes + 1, minlength=len(levels) + 1)[1:]  # [n_levels]
            categories = [level for level, count in zip(levels, counts) if count >= MIN_COUNT]
            categorical.append({
                "name": name,
                "kind": kind,
                "categories": categories,
                "cardinality": FIRST_CATEGORY_ID + len(categories),
            })

    return {
        "format_version": 3,
        "numeric_columns": numeric,
        "passthrough_columns": passthrough,
        "transform": "signed_log1p",
        "min_count": MIN_COUNT,
        "medians": medians,
        "means": means,
        "scales": scales,
        "flags": list(groups.values()),
        "categorical": categorical,
    }


def transform(df: pd.DataFrame, state: dict) -> tuple[np.ndarray, np.ndarray]:
    """Transform ordered [N, C] rows. Include past rows for a live transaction's history."""
    if state.get("format_version") != 3:
        raise ValueError("Expected v3 preprocessor (format_version 3)")
    numeric, flags, categorical = state["numeric_columns"], state["flags"], state["categorical"]
    passthrough = state["passthrough_columns"]
    required = [name for name in numeric if name not in CAUSAL_COLUMNS]
    needs_history = len(required) != len(numeric)
    required.extend(spec["name"] for spec in categorical)
    if needs_history:
        required.extend(ENTITY_COLUMNS)
    if "hour_sin" in passthrough:
        required.append("TransactionDT")
    missing_columns = [name for name in dict.fromkeys(required) if name not in df]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    history = causal_features(df) if needs_history else {}
    flag_start = len(numeric) + len(passthrough)
    x_num = np.empty((len(df), flag_start + len(flags)), dtype=np.float32)  # [N, F_num]
    flag_indices = {flag["source"]: flag_start + i for i, flag in enumerate(flags)}
    for j, name in enumerate(numeric):
        column = history[name] if name in history else df[name]
        values = signed_log1p(_float_values(column))  # [N]
        missing = np.isnan(values)
        if name in flag_indices:
            # Group members can diverge after training. Only the source supplies the flag.
            x_num[:, flag_indices[name]] = missing
        values[missing] = state["medians"][j]
        with np.errstate(over="ignore"):
            values -= state["means"][j]
            values /= state["scales"][j]
            scaled = values.astype(np.float32)  # [N] contiguous for the finite check
        if not np.isfinite(scaled).all():
            raise ValueError(f"Non-finite float32 output for {name}")
        x_num[:, j] = scaled

    raw = _passthrough(df, passthrough)
    for j, name in enumerate(passthrough, start=len(numeric)):
        if not np.isfinite(raw[name]).all():
            raise ValueError(f"Non-finite passthrough feature {name}")
        x_num[:, j] = raw[name]  # [N]

    x_cat = np.empty((len(df), len(categorical)), dtype=np.int32)  # [N, F_cat]
    for j, spec in enumerate(categorical):
        codes, levels = _category_levels(df[spec["name"]], spec["kind"])
        known = {value: i for i, value in enumerate(spec["categories"], FIRST_CATEGORY_ID)}
        # Translate local codes to training IDs. Slot zero handles the local -1.
        lookup = np.array([MISSING_ID] + [known.get(x, UNKNOWN_ID) for x in levels], dtype=np.int32)
        x_cat[:, j] = lookup[codes + 1]
    return x_num, x_cat


def build_schema(state: dict, splits: dict, n_rows: int) -> dict:
    numeric = state["numeric_columns"]
    passthrough = state["passthrough_columns"]
    flags = state["flags"]
    flag_start = len(numeric) + len(passthrough)
    return {
        "format_version": state["format_version"],
        "n_rows": n_rows,
        "splits": {key: list(bounds) for key, bounds in splits.items()},
        "numeric": {
            "columns": numeric + passthrough + [flag["name"] for flag in flags],
            "transform": state["transform"],
            "groups": numeric_groups(numeric, passthrough, flags),
            "scaled_range": [0, len(numeric)],
            "passthrough_range": [len(numeric), flag_start],
            "flag_range": [flag_start, flag_start + len(flags)],
            "flags": flags,
        },
        "categorical": {
            "min_count": state["min_count"],
            "columns": [
                {key: spec[key] for key in ("name", "kind", "cardinality")}
                for spec in state["categorical"]
            ],
            "reserved_ids": {"pad": PAD_ID, "missing": MISSING_ID, "unknown": UNKNOWN_ID},
        },
        "metadata_only_columns": list(METADATA_ONLY_COLUMNS),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }


def _check_output_dir(out_dir: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    if out_dir.is_relative_to((root / "artifacts" / "v2").resolve()):
        raise ValueError(f"Refusing to write inside the v2 artifact directory: {out_dir}")
    for module in ("Member_03_Preprocessing", "Member_04_Sequence_Engineering"):
        if out_dir.is_relative_to((root / module / "artifacts").resolve()):
            raise ValueError(f"Refusing to write inside a v1 artifact directory: {out_dir}")
    for name in OUTPUT_FILES:
        path = out_dir / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {path}")


def run(input_csv: Path, out_dir: Path, max_rows: int | None = None) -> None:
    out_dir = out_dir.resolve()
    _check_output_dir(out_dir)
    # Preserve string identifiers (including leading zeros) across CSV chunks.
    dtypes = {name: "string" for name in STRING_CATEGORICAL_COLUMNS}
    df = sort_and_limit(pd.read_csv(input_csv, dtype=dtypes), max_rows)  # [N_total, C]
    splits = split_slices(len(df))

    arrays = {}
    for column, filename in METADATA_FILES.items():
        values = _numeric(df[column])
        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(f"{column} must contain non-missing integers")
        arrays[filename] = values.to_numpy(dtype=np.int64)  # [N_total]

    for key, ids in entity_ids(df).items():
        arrays[f"{key}.npy"] = ids  # [N_total] int64, never a feature
    arrays["transaction_amt.npy"] = (
        _float_values(df["TransactionAmt"]) if "TransactionAmt" in df
        else np.full(len(df), np.nan, dtype=np.float64)
    )  # [N_total], untransformed USD for demo selection

    train_start, train_stop = splits["train"]
    state = fit_preprocessor(df.iloc[train_start:train_stop])
    # [N_total, F_num], [N_total, F_cat]
    arrays["X_num.npy"], arrays["X_cat.npy"] = transform(df, state)
    schema = build_schema(state, splits, len(df))

    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, array in arrays.items():
        with (out_dir / filename).open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
    with (out_dir / "preprocessor.joblib").open("xb") as stream:
        joblib.dump(state, stream)
    # Consumers use this last file as the completion marker.
    with (out_dir / "feature_schema.json").open("x", encoding="utf-8") as stream:
        json.dump(schema, stream, indent=2)


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv", type=Path, default=root / "results" / "merged_train_data.csv"
    )
    parser.add_argument("--out-dir", type=Path, default=root / "artifacts" / "v3")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args(argv)
    run(args.input_csv, args.out_dir, args.max_rows)


if __name__ == "__main__":
    main()
