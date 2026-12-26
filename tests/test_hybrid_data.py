"""Check v3 loading, leakage boundaries and synthetic window gathering."""

import hashlib
import json
import math

import numpy as np
import pytest
import torch

from Member_04_Sequence_Engineering.sequence_eng import gather_windows
from src.hybrid.data import DeviceTable, encode_time_ages, encode_time_gaps, iter_batches, validate_schema


pytestmark = pytest.mark.usefixtures("hybrid_seed")


def test_device_batch_matches_numpy(pipeline, cpu_table):
    table = cpu_table
    schema = (pipeline / "feature_schema.json").read_bytes()
    assert table.schema == json.loads(schema)
    assert table.schema_sha256 == hashlib.sha256(schema).hexdigest()
    assert table.cardinalities == (8, 6, 4, 11)
    assert table.sequence_key == "uid" and not table.drop_groups
    assert table.numeric_columns == tuple(table.schema["numeric"]["columns"])
    rows = torch.tensor([0, 9, 33, 278, 280, 341, 399])  # [B]
    batch = table.batch(rows)
    idx = np.load(pipeline / "seq_idx_uid.npy")[rows.numpy()]  # [B, T]
    assert batch.x_num.shape == (7, 16, 33) and batch.x_num.dtype == torch.float32
    assert batch.x_cat.shape == (7, 16, 4) and batch.x_cat.dtype == torch.int32
    assert batch.gaps.shape == batch.ages.shape == (7, 16)
    assert batch.gaps.dtype == batch.ages.dtype == torch.float32
    assert batch.y.shape == batch.lengths.shape == (7,) and batch.y.dtype == torch.float32
    assert batch.lengths.dtype == torch.int64 and batch.lengths.device.type == "cpu"
    for filename, actual in (("X_num", batch.x_num), ("X_cat", batch.x_cat)):
        expected = gather_windows(np.load(pipeline / f"{filename}.npy"), idx)  # [B, T, F]
        np.testing.assert_array_equal(actual.numpy(), expected, strict=True)
    np.testing.assert_array_equal(batch.lengths.numpy(), (idx >= 0).sum(axis=1))
    np.testing.assert_array_equal(batch.y.numpy(), np.load(pipeline / "y.npy")[rows.numpy()])
    times = gather_windows(np.load(pipeline / "transaction_dt.npy")[:, None], idx)[:, :, 0]
    expected = np.zeros_like(times, dtype=np.float32)  # [B, T]
    ages = np.zeros_like(expected)
    for i, length in enumerate(batch.lengths.tolist()):
        expected[i, 1:length] = np.log1p(np.diff(times[i, :length])) / math.log1p(2592000)
        ages[i, :length] = np.log1p(times[i, length-1] - times[i, :length]) / math.log1p(2592000)
    np.testing.assert_allclose(batch.gaps.numpy(), expected, rtol=1e-6)
    np.testing.assert_allclose(batch.ages.numpy(), ages, rtol=1e-6)
    assert (idx[4, :-1] < 280).all() and (idx[5, :-1] < 340).all()


def test_padding_is_safe_when_first_and_last_rows_change(cpu_table):
    table = cpu_table
    rows = torch.tensor([0, 1, 8, 9, 17, 40, 198, 399])
    idx = table.seq_idx[rows]  # [B, T]
    pad = idx < 0
    untouched = ~((idx == 0) | (idx == 399)).any(dim=1)  # [B]
    assert pad[untouched].any() and (~untouched).any()
    before = table.batch(rows)
    table.x_num[[0, 399]] = 12345.0
    table.x_cat[[0, 399]] = 6789
    table.transaction_dt[0] = -10 ** 12
    table.transaction_dt[399] = 10 ** 12
    after = table.batch(rows)
    for name in ("x_num", "x_cat", "gaps", "ages"):
        original, changed = getattr(before, name), getattr(after, name)
        assert (original[pad] == 0).all() and (changed[pad] == 0).all()
        assert torch.equal(original[untouched], changed[untouched])
        assert not torch.equal(original[~untouched], changed[~untouched])
    with pytest.raises((IndexError, RuntimeError)):
        table.batch(torch.tensor([-1]))


def test_gap_transform_one_row_ties_arbitrary_padding_and_negative_gap():
    base = 10 ** 12
    times = torch.tensor([[base, base, base + 1, base + 2592001, -111]])  # [1, T]
    lengths = torch.tensor([4])
    expected = torch.tensor([[0.0, 0.0, math.log1p(1) / math.log1p(2592000), 1.0, 0.0]])
    gaps = encode_time_gaps(times, lengths)
    torch.testing.assert_close(gaps, expected)
    ages = encode_time_ages(times, lengths)
    before = math.log1p(2592001) / math.log1p(2592000)
    torch.testing.assert_close(ages, torch.tensor([[before, before, 1.0, 0.0, 0.0]]))
    assert (gaps[0, [0, 1, 4]] == 0).all()
    times[0, 4] = torch.iinfo(torch.int64).max
    assert torch.equal(gaps, encode_time_gaps(times, lengths))
    assert torch.equal(ages, encode_time_ages(times, lengths))
    assert (encode_time_ages(times, torch.tensor([1])) == 0).all()
    assert (encode_time_gaps(times, torch.tensor([1])) == 0).all()
    times[0, 2] = base - 1
    for function in (encode_time_gaps, encode_time_ages):
        with pytest.raises(ValueError, match="egative"):
            function(times, lengths)
        for length in (0, 6):
            with pytest.raises(ValueError, match="lengths"):
                function(times, torch.tensor([length]))
        with pytest.raises(ValueError, match="int64"):
            function(times.float(), lengths)
        with pytest.raises(ValueError, match="int64"):
            function(times, lengths.int())
        limits = torch.iinfo(torch.int64)
        with pytest.raises(ValueError, match="int64"):
            function(torch.tensor([[limits.min, limits.max]]), torch.tensor([2]))


@pytest.mark.parametrize("key", ["uid", "broad"])
@pytest.mark.parametrize("dropped", [("causal_uid", "cyclical"), ("causal_broad", "amount")])
def test_selected_index_only_and_plr_columns_after_dropping(pipeline, key, dropped, monkeypatch):
    load = np.load
    used = []

    def observe(path, **kwargs):
        used.append(path.stem)
        return load(path, **kwargs)

    monkeypatch.setattr(np, "load", observe)
    table = DeviceTable.load(pipeline, torch.device("cpu"), key, dropped)
    assert table.sequence_key == key and table.drop_groups == dropped
    assert set(used) == {
        "transaction_id", "transaction_dt", key, "X_cat", "X_num", "y",
        f"seq_idx_{key}", f"seq_len_{key}",
    }
    numeric = table.schema["numeric"]
    removed = set(sum((numeric["groups"][g] for g in dropped), []))
    expected = tuple(name for name in numeric["columns"] if name not in removed)
    assert table.numeric_columns == expected
    selected = [numeric["columns"].index(name) for name in expected]
    np.testing.assert_array_equal(table.x_num, load(pipeline / "X_num.npy")[:, selected])
    np.testing.assert_array_equal(table.seq_idx, load(pipeline / f"seq_idx_{key}.npy"))
    continuous = set(numeric["columns"][:21] + ["amt_cents"]) - removed
    assert [expected[i] for i in table.plr_indices] == [name for name in expected if name in continuous]
    assert all("missing" not in expected[i] for i in table.plr_indices)


def test_invalid_group_or_sequence_key_rejected(pipeline):
    with pytest.raises(ValueError, match="sequence_key"):
        DeviceTable.load(pipeline, torch.device("cpu"), "card1")
    for groups in (("absent",), ("amount", "amount")):
        with pytest.raises(ValueError, match="groups"):
            DeviceTable.load(pipeline, torch.device("cpu"), drop_groups=groups)


def test_schema_rejects_overlapping_groups_flags_and_leaking_columns(pipeline):
    encoded = (pipeline / "feature_schema.json").read_bytes()
    schema = json.loads(encoded)
    schema["numeric"]["groups"]["amount"].append("V1")
    with pytest.raises(ValueError, match="groups"):
        validate_schema(schema)
    schema = json.loads(encoded)
    schema["numeric"]["groups"]["causal_uid"].pop()  # An orphaned history flag.
    with pytest.raises(ValueError, match="groups"):
        validate_schema(schema)
    for name in ("TransactionDT", "TransactionID", "isFraud", "uid", "broad", "card1"):
        schema = json.loads(encoded)
        schema["numeric"]["columns"][1] = schema["numeric"]["groups"]["base"][1] = name
        with pytest.raises(ValueError, match="metadata"):
            validate_schema(schema)
    schema = json.loads(encoded)
    schema["categorical"]["columns"][-1]["kind"] = "string"
    with pytest.raises(ValueError, match="card1"):
        validate_schema(schema)


def test_train_shuffle_is_reproducible_and_never_crosses_split(cpu_table):
    rows = cpu_table.split_rows("train")  # [N_train]
    assert rows.device.type == "cpu" and rows.dtype == torch.int64

    def shuffled(seed):
        batches = list(iter_batches(rows, 37, torch.Generator().manual_seed(seed)))
        assert len(batches[-1]) == 21
        for batch in batches:
            assert (cpu_table.seq_idx[batch] <= batch[:, None]).all()
            assert (cpu_table.seq_idx[batch] < 280).all()
        return torch.cat(batches)

    first = shuffled(13)
    assert torch.equal(first, shuffled(13))
    assert not torch.equal(first, shuffled(14))
    assert torch.equal(first.sort().values, torch.arange(280))
    assert torch.equal(torch.cat(list(iter_batches(rows, 37, None))), rows)
    assert torch.equal(cpu_table.split_rows("val"), torch.arange(280, 340))
    assert torch.equal(cpu_table.split_rows("test"), torch.arange(340, 400))


@pytest.mark.parametrize(("filename", "field", "bad"), [
    ("feature_schema.json", "format_version", 1),
    ("feature_schema.json", "format_version", 2),
    ("feature_schema.json", "splits", {"train": [0, 300], "val": [280, 340], "test": [340, 400]}),
    ("feature_schema.json", "splits", {"train": [0, 280.0], "val": [280, 340], "test": [340, 400]}),
    ("sequence_metadata.json", "format_version", 1),
    ("sequence_metadata.json", "format_version", 2),
    ("sequence_metadata.json", "sequence_keys", ["uid"]),
    ("sequence_metadata.json", "n_rows", 399),
    ("sequence_metadata.json", "pad_index", 0),
    ("sequence_metadata.json", "seq_len", 4),
    ("sequence_metadata.json", "padding_side", "left"),
    ("sequence_metadata.json", "include_current_tx", False),
    ("sequence_metadata.json", "include_current_tx", 1),
])
def test_reject_bad_metadata(pipeline, pipeline_root, filename, field, bad):
    for name in ("feature_schema.json", "sequence_metadata.json"):
        metadata = json.loads((pipeline / name).read_bytes())
        if name == filename:
            metadata[field] = bad
        (pipeline_root / name).write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        DeviceTable.load(pipeline_root, torch.device("cpu"))


@pytest.mark.parametrize("name", [
    "X_num", "X_cat", "y", "seq_len_uid", "seq_idx_uid", "transaction_dt",
    "seq_len_broad", "seq_idx_broad", "uid", "broad",
])
def test_reject_corrupt_arrays(pipeline, name, monkeypatch):
    load = np.load

    def corrupted(path, **kwargs):
        array = load(path, **kwargs)
        if path.stem != name:
            return array
        if name.startswith("seq_idx"):
            array[10, 0] = 399  # A future test row in a training history.
        elif name.startswith("seq_len"):
            array[0] = 5
        elif name in ("X_cat", "y"):
            return array.astype(np.float32)
        else:
            return array[:-1]
        return array

    monkeypatch.setattr(np, "load", corrupted)
    with pytest.raises(ValueError, match=name):
        DeviceTable.load(pipeline, torch.device("cpu"), "broad" if name.endswith("broad") else "uid")
