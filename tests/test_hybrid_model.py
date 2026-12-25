"""Synthetic shape, masking, gradient and precision checks for both branches."""

from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence

from src.hybrid.model import HybridMLPLSTM, ModelConfig
from src.hybrid.train import build_optimizer


pytestmark = pytest.mark.usefixtures("hybrid_seed")
CONFIG = ModelConfig(n_num=6, cardinalities=(8, 6, 17))
# Training-prefix distinct counts plus three reserved IDs, in source column order.
REAL_CARDINALITIES = (
    8, 503, 108, 7, 113, 7, 321, 70, 62, 63, 5, 5, 5, 6, 5, 5,
    5, 5, 5, 5, 54, 28, 6, 5, 104, 21, 506, 368, 424, 26, 6, 13,
    310, 88, 5, 5, 5, 74, 111, 7, 186, 7, 5, 5, 5, 5, 5, 1549,
)


@torch.inference_mode()
def test_real_widths_with_synthetic_inputs():
    model = HybridMLPLSTM(ModelConfig(415, REAL_CARDINALITIES)).eval()
    assert len(model.embeddings) == 48
    assert sum(layer.embedding_dim for layer in model.embeddings) == 590
    assert sum(param.numel() for param in model.parameters()) == 1_207_394
    assert model.step_projection[0].in_features == 1006
    assert model.mlp[0][0].in_features == 1005
    numeric = torch.randn(2, 5, 415)  # [B, T, F_num]
    ids = torch.full((2, 5, 48), 3, dtype=torch.int32)  # [B, T, F_cat]
    logits = model(numeric, ids, torch.zeros(2, 5), torch.tensor([5, 1]))
    assert logits.shape == (2,) and logits.dtype == torch.float32


@pytest.fixture
def inputs(hybrid_seed):
    lengths = torch.tensor([3, 1, 5, 2])  # [B] unsorted
    padded = torch.arange(5) >= lengths[:, None]  # [B, T]
    numeric = torch.randn(4, 5, CONFIG.n_num)  # [B, T, F_num]
    ids = torch.stack([
        torch.randint(3, card, (4, 5), dtype=torch.int32) for card in CONFIG.cardinalities
    ], dim=-1)  # [B, T, F_cat]
    ids[0, 0] = torch.tensor([0, 1, 2])
    gaps = torch.rand(4, 5)  # [B, T]
    gaps[:, 0] = 0
    numeric[padded], ids[padded], gaps[padded] = 0.0, 0, 0.0
    return numeric, ids, gaps, lengths


@pytest.mark.parametrize("use_gaps", [True, False])
@torch.inference_mode()
def test_branch_shapes_and_shared_current_features(inputs, use_gaps):
    model = HybridMLPLSTM(replace(CONFIG, use_time_gaps=use_gaps)).eval()
    numeric, ids, gaps, lengths = inputs
    numeric[0, 0, 0] = 1000
    calls = {}

    def capture(layer, args, output):
        assert layer not in calls
        calls[layer] = (args[0], output)

    layers = [*model.embeddings, model.step_projection, model.lstm, *model.mlp,
              model.fusion, model.output]
    for layer in layers:
        layer.register_forward_hook(capture)
    logits = model(*inputs)
    assert logits.shape == (4,) and logits.dtype == torch.float32
    embedded = []
    for j, layer in enumerate(model.embeddings):
        observed_ids, out = calls[layer]
        assert torch.equal(observed_ids, ids[:, :, j])
        assert layer.padding_idx == 0 and layer.num_embeddings == CONFIG.cardinalities[j]
        assert out.shape == (4, 5, min(32, round(1.6 * layer.num_embeddings ** 0.56)))
        embedded.append(out)
    features = torch.cat([numeric.clamp(-10, 10), *embedded], dim=-1)  # [B, T, D]
    width = features.size(-1)
    history, projected = calls[model.step_projection]
    assert history.shape == (4, 5, width + int(use_gaps))
    assert torch.equal(history[:, :, :width], features)
    if use_gaps:
        assert torch.equal(history[:, :, -1], gaps)
    assert projected.shape == (4, 5, 192)
    packed, (_, (hidden, _)) = calls[model.lstm]
    assert isinstance(packed, PackedSequence) and packed.data.shape == (11, 192)
    assert hidden.shape == (1, 4, 128)
    current, first = calls[model.mlp[0]]
    assert current.shape == (4, width)
    assert torch.equal(current, features[torch.arange(4), lengths - 1])
    assert first.shape == (4, 512)
    assert calls[model.mlp[1]][1].shape == (4, 256)
    joined, fused = calls[model.fusion]
    assert joined.shape == (4, 384) and fused.shape == (4, 128)
    assert torch.equal(joined, torch.cat((hidden[-1], calls[model.mlp[1]][1]), dim=-1))
    assert calls[model.output][1].shape == (4, 1)
    assert torch.equal(logits, calls[model.output][1].squeeze(-1))


@pytest.mark.parametrize(("training", "probability"), [(True, 1.0), (False, 1.0), (True, 0.0)])
@torch.inference_mode()
def test_unknown_dropout_preserves_reserved_ids_and_input(inputs, training, probability):
    model = HybridMLPLSTM(replace(CONFIG, unknown_p=probability)).train(training)
    original = inputs[1].clone()  # [B, T, F_cat]
    observed = []
    for layer in model.embeddings:
        layer.register_forward_pre_hook(lambda _, args: observed.append(args[0].clone()))
    model(*inputs)
    expected = original.masked_fill(original >= 3, 2) if training and probability else original
    assert torch.equal(torch.stack(observed, dim=-1), expected)
    assert torch.equal(inputs[1], original)
    assert all((original == value).any() for value in [0, 1, 2, 3])


def test_all_gradients_and_padding_row_after_adamw(inputs):
    model = HybridMLPLSTM(replace(CONFIG, unknown_p=1.0))
    optimizer = build_optimizer(model)
    loss = nn.BCEWithLogitsLoss()(model(*inputs), torch.tensor([1.0, 0.0, 0.0, 1.0]))
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for layer in model.embeddings:
        assert layer.weight.grad[2].abs().sum() > 0
        assert (layer.weight.grad[0] == 0).all() and (layer.weight[0] == 0).all()
    optimizer.step()
    for layer in model.embeddings:
        assert (layer.weight[0] == 0).all() and (layer.weight.grad[0] == 0).all()


@torch.inference_mode()
def test_mismatched_inputs_cannot_silently_broadcast(inputs):
    model = HybridMLPLSTM(CONFIG).eval()
    numeric, ids, gaps, lengths = inputs
    with pytest.raises(ValueError, match="x_num"):
        model(numeric[:, :, :-1], ids, gaps, lengths)
    with pytest.raises(ValueError, match="x_cat"):
        model(numeric, ids[:1], gaps, lengths)
    with pytest.raises(ValueError, match="gaps"):
        model(numeric, ids, gaps[:, :1], lengths)
    for invalid in (lengths[:1], lengths * 0, lengths + 1):
        with pytest.raises(ValueError, match="lengths"):
            model(numeric, ids, gaps, invalid)


@torch.inference_mode()
def test_numeric_clipping_and_gap_ablation(inputs):
    numeric, ids, gaps, lengths = inputs
    model = HybridMLPLSTM(CONFIG).eval()
    numeric[:, 0, :2] = torch.tensor([10.0, -10.0])
    clipped = model(*inputs)
    numeric[:, 0, :2] *= 100
    assert torch.equal(model(*inputs), clipped)
    assert numeric[0, 0, 0] == 1000
    different = gaps.clone()
    different[2, 2] += 10
    assert not torch.equal(clipped, model(numeric, ids, different, lengths))
    ablated = HybridMLPLSTM(replace(CONFIG, use_time_gaps=False)).eval()
    assert torch.equal(ablated(*inputs), ablated(numeric, ids, different, lengths))


@torch.inference_mode()
def test_arbitrary_padding_and_individual_unsorted_histories(inputs):
    numeric, ids, gaps, lengths = inputs
    model = HybridMLPLSTM(CONFIG).eval()
    grouped = model(*inputs)
    padded = torch.arange(5) >= lengths[:, None]
    numeric[padded], ids[padded], gaps[padded] = -10000.0, 9999, 1e6
    assert torch.equal(grouped, model(*inputs))
    for i, length in enumerate(lengths):
        single = model(
            numeric[i:i + 1, :length], ids[i:i + 1, :length],
            gaps[i:i + 1, :length], lengths[i:i + 1],
        )
        assert single.shape == (1,)
        torch.testing.assert_close(single, grouped[i:i + 1], atol=1e-6, rtol=1e-5)


@torch.inference_mode()
def test_packed_hidden_equals_unpacked_last_valid_and_history_matters(inputs):
    model = HybridMLPLSTM(CONFIG).eval()
    projected, hidden, current = [], [], []
    model.step_projection.register_forward_hook(lambda _, args, out: projected.append(out))
    hook = model.lstm.register_forward_hook(lambda _, args, out: hidden.append(out[1][0][-1]))
    model.mlp.register_forward_pre_hook(lambda _, args: current.append(args[0]))
    before = model(*inputs)
    hook.remove()
    unpacked, _ = model.lstm(projected[0])  # [B, T, H]
    torch.testing.assert_close(hidden[0], unpacked[torch.arange(4), inputs[-1] - 1])
    inputs[0][2, 0] += 5.0  # Change only an earlier valid transaction.
    after = model(*inputs)
    assert not torch.isclose(before[2], after[2])
    assert torch.equal(current[0], current[1])


@torch.inference_mode()
def test_cpu_autocast_keeps_lstm_and_output_float32(inputs):
    model = HybridMLPLSTM(CONFIG).eval()
    baseline = model(*inputs)
    observed = []

    def capture(layer, args):
        tensor = args[0].data if isinstance(args[0], PackedSequence) else args[0]
        observed.append((tensor.dtype, torch.is_autocast_enabled("cpu")))

    model.lstm.register_forward_pre_hook(capture)
    model.output.register_forward_pre_hook(capture)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model(*inputs)
    assert observed == [(torch.float32, False), (torch.float32, False)]
    assert actual.dtype == torch.float32
    assert (baseline.sigmoid() - actual.sigmoid()).abs().max() <= 0.02
