"""Run unmodified copies of the two import-time scripts on synthetic data."""

import atexit
import importlib.util
import random
import shutil
from pathlib import Path
from tempfile import gettempdir
from types import ModuleType
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING = Path("Member_03_Preprocessing/preprocessing.py")
SEQUENCE_ENG = Path("Member_04_Sequence_Engineering/sequence_eng.py")


@pytest.fixture(autouse=True)
def seed_randomness():
    random.seed(0)
    np.random.seed(0)


def make_transactions(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = np.arange(n)  # [N]
    df = pd.DataFrame(
        {
            "TransactionID": 1_000_000 + rows,
            "isFraud": ((rows + 1) % 10 == 0).astype(np.int64),
            "TransactionDT": rng.integers(60, 600, size=n).cumsum(),
            "TransactionAmt": rng.uniform(5, 500, size=n).round(2),
            "card1": 1000 + rng.permutation(rows % 8),
            "V1": rng.normal(size=n),
            "V2": rng.normal(size=n),
            "ProductCD": rng.choice(["W", "C", "R", "H", "S"], size=n),
        }
    )  # [N, 8]
    for column in ("V1", "ProductCD"):
        df.loc[rng.choice(n, size=n // 5, replace=False), column] = np.nan
    return df


def _load_copy(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{path.stem}_{uuid4().hex}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_pipeline(df: pd.DataFrame, root: Path) -> tuple[ModuleType, ModuleType]:
    root = root.resolve()
    assert not root.is_relative_to(REPO_ROOT)
    results = root / "results"
    results.mkdir()
    df.to_csv(results / "merged_train_data.csv", index=False)

    # Both scripts derive all data and artifact paths from their own __file__.
    for relative in (PREPROCESSING, SEQUENCE_ENG):
        dest = root / relative
        dest.parent.mkdir()
        shutil.copyfile(REPO_ROOT / relative, dest)
        resolved = dest.resolve(strict=True)
        assert resolved.is_relative_to(root)
        assert not resolved.is_relative_to(REPO_ROOT)

    m3 = _load_copy(root / PREPROCESSING)
    m4 = _load_copy(root / SEQUENCE_ENG)
    m4.splits.close()  # The arrays are in memory. Release the temp NPZ on Windows.
    return m3, m4


@pytest.fixture(name="make_transactions")
def transactions_factory():
    return make_transactions


@pytest.fixture(name="run_pipeline")
def pipeline_runner():
    return run_pipeline


def _new_root(tmp_path_factory) -> Path:
    try:
        return tmp_path_factory.mktemp("pipeline")
    except PermissionError as error:
        # Restricted Windows accounts can be denied access to pytest's 0700 dirs.
        if getattr(error, "winerror", None) != 5:
            raise
        root = Path(gettempdir()).resolve() / f"ieee-smoke-{uuid4().hex}"
        assert not root.is_relative_to(REPO_ROOT)
        root.mkdir()
        atexit.register(shutil.rmtree, root)
        return root


@pytest.fixture
def pipeline_root(tmp_path_factory) -> Path:
    return _new_root(tmp_path_factory)


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory) -> tuple[ModuleType, ModuleType]:
    return run_pipeline(make_transactions(), _new_root(tmp_path_factory))
