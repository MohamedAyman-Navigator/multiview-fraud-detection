"""Seeded synthetic transactions and temporary v3 artifacts."""

import atexit
import random
import shutil
import sys
from pathlib import Path
from tempfile import gettempdir
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Member_03_Preprocessing import preprocessing
from Member_04_Sequence_Engineering import sequence_eng


@pytest.fixture(autouse=True)
def seed_randomness():
    random.seed(0)
    np.random.seed(0)


@pytest.fixture(scope="session")
def transactions() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    rows = np.arange(n)  # [N]
    times = rng.integers(60, 600, size=n).cumsum()
    times[[21, 280, 340]] = times[[20, 279, 339]]  # Include ties across split boundaries.
    cards = 1000 + rows % 8
    # Card 1007 returns in test after being absent throughout validation.
    cards[280:340] = 1000 + rows[280:340] % 7
    df = pd.DataFrame({
        "TransactionID": 1_000_000 + rows,
        "isFraud": ((rows + 1) % 10 == 0).astype(np.int64),
        "TransactionDT": times,
        "card1": cards,
        "V1": rng.normal(size=n).round(5),
        "card2": rng.choice([-300.0, 2.0, 3.25, 10.0, 150.0], size=n),
        "TransactionAmt": rng.uniform(5, 500, size=n).round(3),
        "ProductCD": rng.choice(["W", "C", "R"], size=n),
        "V2": rng.normal(size=n).round(5),
        "V3": rng.normal(size=n).round(5),
        "V4": rng.normal(size=n).round(5),
        "id_01": -7.0,
        "addr1": 142,
        "D1": times // 86400,  # Stable start day, including across midnight.
    })  # [N, C]
    df.loc[rows % 7 == 0, ["V1", "V2"]] = np.nan
    df.loc[rows % 11 == 2, "V3"] = np.nan
    df.loc[:279, "V4"] = np.nan  # Always missing in train.
    df.loc[280, "V2"] = 12.0  # Only V1 is missing here.
    df.loc[341, "V2"] = np.nan  # Only V2 is missing here.
    df.loc[rows % 13 == 0, ["ProductCD", "card2"]] = np.nan
    df.loc[[281, 342], ["ProductCD", "card2"]] = ["unseen", 9999.0]
    df.loc[330:333, "D1"] = 42  # Four new UIDs for short validation and reload checks.
    df.loc[379, "TransactionAmt"] = 5000.25
    return df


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


def _preprocess(df: pd.DataFrame, root: Path, max_rows: int | None = None) -> Path:
    input_csv = root / "synthetic.csv"
    df.to_csv(input_csv, index=False)
    out_dir = root / "artifacts" / "v3"
    preprocessing.run(input_csv, out_dir, max_rows)
    return out_dir


@pytest.fixture
def run_preprocessing(pipeline_root):
    def run(df: pd.DataFrame, max_rows: int | None = None) -> Path:
        return _preprocess(df, pipeline_root, max_rows)

    return run


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory, transactions) -> Path:
    out_dir = _preprocess(transactions, _new_root(tmp_path_factory))
    sequence_eng.run(out_dir)
    return out_dir


@pytest.fixture(scope="session")
def short_pipeline(tmp_path_factory, transactions) -> Path:
    """One-batch CLI fixture with both labels per split and some short validation histories."""
    frame = transactions.iloc[:100].copy()
    frame["card1"] = 1000 + np.arange(len(frame)) % 5
    out_dir = _preprocess(frame, _new_root(tmp_path_factory))
    sequence_eng.run(out_dir)
    return out_dir


@pytest.fixture(scope="session")
def single_threaded_torch():
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def hybrid_seed(single_threaded_torch, seed_randomness):
    import torch

    torch.manual_seed(0)


@pytest.fixture
def cpu_table(pipeline, hybrid_seed):
    import torch

    from src.hybrid.data import DeviceTable

    return DeviceTable.load(pipeline, torch.device("cpu"))
