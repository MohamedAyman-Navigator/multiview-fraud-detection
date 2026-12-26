"""Synthetic shape, masking, gradient and precision checks for both branches."""

from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence

from src.hybrid.model import ModelConfig, build_model
from src.hybrid.train import build_optimizer


pytestmark = pytest.mark.usefixtures("hybrid_seed")
CONFIG = ModelConfig(n_num=6, cardinalities=(8, 6, 17), arch="hybrid")
RESATTN = ModelConfig(n_num=6, cardinalities=(8, 6, 17))
TABM = replace(RESATTN, tabm_k=4)
PLR = replace(TABM, plr_dim=4, plr_indices=(0, 2, 5))
# Synthetic vocabularies with the specified aggregate width and embedding parameter
# budget. Only card1's individual v3 cardinality was supplied in the task.
WIDE_CARDS = (6, 6, 7, 8, 10, 12, 14, 16, 17, 20, 21, 26, 32, 36) * 3 + (
    23, 40, 300, 350, 400, 480, 3488,
)


@pytest.mark.parametrize(("arch", "k", "dim", "count"), [
    ("hybrid", 1, 0, 1_172_898), ("resattn", 1, 0, 1_184_546),
    ("resattn", 16, 0, 1_216_337), ("resattn", 16, 4, 1_680_165),
])
@torch.inference_mode()
def test_real_widths_with_synthetic_inputs(arch, k, dim, count):
    model = build_model(ModelConfig(
        439, WIDE_CARDS, arch=arch, tabm_k=k, plr_dim=dim,
        plr_indices=(*range(396), 400) if dim else (),
    )).eval()
    assert len(model.embeddings) == 49
    assert sum(layer.embedding_dim for layer in model.embeddings) == 494
    assert sum(param.numel() for param in model.parameters()) == count
    assert model.step_projection[0].in_features == (934 if arch == "hybrid" else 935)
    assert model.mlp[0][0].in_features == (2521 if dim else 933)
    numeric = torch.randn(2, 16, 439)  # [B, T, F_num]
    ids = torch.full((2, 16, 49), 3, dtype=torch.int32)  # [B, T, F_cat]
    calls = {}

    def capture(layer, args, out):
        assert layer not in calls  # The LSTM and attention must run only once for all views.
        calls[layer] = (args, out)

    if arch == "resattn":
        for layer in (model.feature_dropout, model.step_projection, model.lstm, model.attention,
                      *model.mlp, model.fusion, model.output, model.plr, model.adapter):
            if layer is not None:
                layer.register_forward_hook(capture)
    gaps, ages = torch.rand(2, 16), torch.rand(2, 16)
    logits = model(numeric, ids, gaps, ages, torch.tensor([16, 1]))
    assert logits.shape == (2,) and logits.dtype == torch.float32
    if arch == "resattn":
        assert calls[model.feature_dropout][1][0].shape == (2, 16, 933)
        timing = calls[model.step_projection][0][0]
        assert timing.shape == (2, 16, 935)
        assert torch.equal(timing[0, :, -2:], torch.stack((gaps[0], ages[0]), dim=1))
        assert calls[model.step_projection][1].shape == (2, 16, 160)
        assert calls[model.lstm][0][0].data.shape == (17, 160)
        states, last, _, _ = calls[model.attention][0]
        assert states.shape == (2, 16, 128) and last.shape == (2, 128)
        assert torch.equal(last, states[torch.arange(2), [15, 0]])
        pooled = calls[model.attention][1]
        assert pooled.shape == (2, 128)
        if dim:
            assert calls[model.plr][1].shape == (2, 397, 4)
        if k > 1:
            assert calls[model.adapter][1].shape == (2, k, 2521 if dim else 933)
            assert torch.equal(calls[model.adapter][1], calls[model.mlp[0]][0][0])
        prefix = (2, k) if k > 1 else (2,)
        for layer in model.mlp:
            assert calls[layer][1].shape == (*prefix, 256)
        joined = calls[model.fusion][0][0]
        assert joined.shape == (*prefix, 512)
        history = torch.cat((last, pooled), dim=1)
        if k > 1:
            history = history[:, None, :].expand(-1, k, -1)
        assert torch.equal(joined, torch.cat((history, calls[model.mlp[-1]][1]), dim=-1))
        assert calls[model.fusion][1].shape == (*prefix, 128)
        assert calls[model.output][1].shape == (2, k)
        torch.testing.assert_close(logits, calls[model.output][1].mean(dim=1))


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
    ages = torch.rand(4, 5)
    ages[torch.arange(4), lengths - 1] = 0
    numeric[padded], ids[padded], gaps[padded], ages[padded] = 0.0, 0, 0.0, 0.0
    return numeric, ids, gaps, ages, lengths


@pytest.mark.parametrize("use_gaps", [True, False])
@torch.inference_mode()
def test_branch_shapes_and_shared_current_features(inputs, use_gaps):
    model = build_model(replace(CONFIG, use_time_gaps=use_gaps)).eval()
    numeric, ids, gaps, ages, lengths = inputs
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
    model = build_model(replace(CONFIG, unknown_p=probability)).train(training)
    original = inputs[1].clone()  # [B, T, F_cat]
    observed = []
    for layer in model.embeddings:
        layer.register_forward_pre_hook(lambda _, args: observed.append(args[0].clone()))
    model(*inputs)
    expected = original.masked_fill(original >= 3, 2) if training and probability else original
    assert torch.equal(torch.stack(observed, dim=-1), expected)
    assert torch.equal(inputs[1], original)
    assert all((original == value).any() for value in [0, 1, 2, 3])


@pytest.mark.parametrize("config", [CONFIG, RESATTN, TABM, PLR])
def test_all_gradients_and_padding_row_after_adamw(inputs, config):
    model = build_model(replace(config, unknown_p=1.0))
    optimizer = build_optimizer(model)
    loss = nn.BCEWithLogitsLoss()(model(*inputs), torch.tensor([1.0, 0.0, 0.0, 1.0]))
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for layer in model.embeddings:
        assert layer.weight.grad[2].abs().sum() > 0
        assert (layer.weight.grad[0] == 0).all() and (layer.weight[0] == 0).all()
    if config.tabm_k > 1:
        for param in (model.adapter.scale, model.adapter.shift, model.output.weight):
            assert (param.grad.abs().sum(dim=1) > 0).all()
        assert (model.output.bias.grad != 0).all()
    if config.plr_dim:
        assert (model.plr.freq.grad.abs().sum(dim=1) > 0).all()
    optimizer.step()
    for layer in model.embeddings:
        assert (layer.weight[0] == 0).all() and (layer.weight.grad[0] == 0).all()


@torch.inference_mode()
def test_mismatched_inputs_cannot_silently_broadcast(inputs):
    model = build_model(CONFIG).eval()
    numeric, ids, gaps, ages, lengths = inputs
    with pytest.raises(ValueError, match="x_num"):
        model(numeric[:, :, :-1], ids, gaps, ages, lengths)
    with pytest.raises(ValueError, match="x_cat"):
        model(numeric, ids[:1], gaps, ages, lengths)
    with pytest.raises(ValueError, match="gaps"):
        model(numeric, ids, gaps[:, :1], ages, lengths)
    with pytest.raises(ValueError, match="ages"):
        model(numeric, ids, gaps, ages[:, :1], lengths)
    for invalid in (lengths[:1], lengths * 0, lengths + 1):
        with pytest.raises(ValueError, match="lengths"):
            model(numeric, ids, gaps, ages, invalid)


@pytest.mark.parametrize("config", [CONFIG, RESATTN, PLR])
@torch.inference_mode()
def test_numeric_clipping_and_gap_ablation(inputs, config):
    numeric, ids, gaps, ages, lengths = inputs
    model = build_model(config).eval()
    numeric[:, 0, :2] = torch.tensor([10.0, -10.0])
    clipped = model(*inputs)
    numeric[:, 0, :2] *= 100
    assert torch.equal(model(*inputs), clipped)
    assert numeric[0, 0, 0] == 1000
    different = gaps.clone()
    different[2, 2] += 10
    assert not torch.equal(clipped, model(numeric, ids, different, ages, lengths))
    ablated = build_model(replace(config, use_time_gaps=False)).eval()
    assert torch.equal(ablated(*inputs), ablated(numeric, ids, different, ages + 1, lengths))


@pytest.mark.parametrize("config", [CONFIG, RESATTN, TABM, PLR])
@torch.inference_mode()
def test_arbitrary_padding_and_individual_unsorted_histories(inputs, config):
    numeric, ids, gaps, ages, lengths = inputs
    model = build_model(config).eval()
    grouped = model(*inputs)
    padded = torch.arange(5) >= lengths[:, None]
    numeric[padded], ids[padded], gaps[padded] = -10000.0, 9999, 1e6
    ages[padded] = float("nan")
    assert torch.equal(grouped, model(*inputs))
    for i, length in enumerate(lengths):
        single = model(
            numeric[i:i + 1, :length], ids[i:i + 1, :length],
            gaps[i:i + 1, :length], ages[i:i + 1, :length], lengths[i:i + 1],
        )
        assert single.shape == (1,)
        torch.testing.assert_close(single, grouped[i:i + 1], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("config", [CONFIG, RESATTN])
@torch.inference_mode()
def test_packed_hidden_equals_unpacked_last_valid_and_history_matters(inputs, config):
    model = build_model(config).eval()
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


@pytest.mark.parametrize("config", [CONFIG, RESATTN, TABM, PLR])
@torch.inference_mode()
def test_cpu_autocast_keeps_lstm_and_output_float32(inputs, config):
    model = build_model(config).eval()
    baseline = model(*inputs)
    observed = []

    def capture(layer, args):
        tensor = args[0].data if isinstance(args[0], PackedSequence) else args[0]
        observed.append((tensor.dtype, torch.is_autocast_enabled("cpu")))

    model.lstm.register_forward_pre_hook(capture)
    model.output.register_forward_pre_hook(capture)
    if config.arch == "resattn":
        model.attention.softmax.register_forward_pre_hook(capture)
    if config.plr_dim:
        model.plr.projection.register_forward_pre_hook(capture)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model(*inputs)
    count = 2 + int(config.arch == "resattn") + int(config.plr_dim > 0)
    assert observed == [(torch.float32, False)] * count
    assert actual.dtype == torch.float32
    assert (baseline.sigmoid() - actual.sigmoid()).abs().max() <= 0.02


@torch.inference_mode()
def test_attention_formula_and_exact_padding_mask(inputs):
    model = build_model(RESATTN).eval()
    captured = []
    model.attention.register_forward_hook(lambda _, args, out: captured.append((args, out)))
    weights = []
    model.attention.softmax.register_forward_hook(lambda _, args, out: weights.append(out))
    model(*inputs)
    (states, last, timing, padded), pooled = captured[0]
    assert torch.equal(padded, torch.arange(5) >= inputs[-1][:, None])
    attention = model.attention
    assert attention.step.out_features == attention.query.out_features == 64
    scores = torch.tanh(attention.step(torch.cat((states, timing), dim=2))
                        + attention.query(last)[:, None]) @ attention.score.weight[0]
    expected = torch.softmax(scores.masked_fill(padded, -torch.inf), dim=1)
    torch.testing.assert_close(weights[0], expected)
    torch.testing.assert_close(weights[0].sum(dim=1), torch.ones(4))
    assert (weights[0][padded] == 0).all() and weights[0][1, 0] == 1
    torch.testing.assert_close(pooled, (states * expected[..., None]).sum(dim=1))


@torch.inference_mode()
def test_feature_dropout_shared_across_time_and_embedding_blocks(inputs):
    model = build_model(replace(RESATTN, feature_dropout=0.5)).train()
    features = torch.rand(8, 16, model.width) + 1  # [B, T, D]
    original = features.clone()
    masked, multipliers = model.feature_dropout(features)
    assert torch.equal(features, original)
    assert set(multipliers.unique().tolist()) == {0.0, 2.0}
    assert multipliers.unique(dim=0).size(0) > 1
    widths = [1] * CONFIG.n_num + [emb.embedding_dim for emb in model.embeddings]
    expanded = multipliers.repeat_interleave(torch.tensor(widths), dim=1)
    assert torch.equal(masked, original * expanded[:, None, :])
    before = [x.clone() for x in inputs]
    model(*inputs)
    assert all(torch.equal(x, y) for x, y in zip(inputs, before))
    model.eval()
    after, multipliers = model.feature_dropout(features)
    assert torch.equal(after, original) and (multipliers == 1).all()


@pytest.mark.parametrize("config", [CONFIG, RESATTN, TABM, PLR])
@torch.inference_mode()
def test_member_structure_initialization_and_batch_permutation(inputs, config):
    model = build_model(config).eval()
    members = model.forward_members(*inputs)  # [B, k]
    assert members.shape == (4, config.tabm_k)
    assert torch.equal(model(*inputs), members.mean(dim=1))
    order = torch.tensor([3, 1, 0, 2])
    permuted = model.forward_members(*(x[order] for x in inputs))
    torch.testing.assert_close(permuted, members[order], atol=1e-6, rtol=1e-5)
    if config.tabm_k == 1:
        assert getattr(model, "adapter", None) is None
        assert not any("adapter" in name for name, _ in model.named_parameters())
        return

    k = config.tabm_k
    assert members.unique(dim=1).size(1) == k
    scale, shift = model.adapter.scale, model.adapter.shift
    assert scale.shape == shift.shape == (k, model.width + len(config.plr_indices) * config.plr_dim)
    assert scale.unique(dim=0).size(0) == k and (shift == 0).all() and (scale.abs() == 1).all()
    start = config.n_num
    for layer in model.embeddings:
        block = scale[:, start:start + layer.embedding_dim]
        assert (block == block[:, :1]).all()
        start += layer.embedding_dim
    if config.plr_dim:
        blocks = scale[:, start:].reshape(k, len(config.plr_indices), config.plr_dim)
        assert (blocks == scale[:, config.plr_indices, None]).all()
    assert model.output.weight.shape == (k, 128) and model.output.bias.shape == (k,)
    assert model.output.weight.unique(dim=0).size(0) == k
    assert model.mlp[0][0].weight.shape == (256, scale.size(1))
    assert model.fusion[0].weight.shape == (128, 512)
    for parameter in (shift, scale, model.output.weight, model.output.bias):
        parameter[1].add_(0.5)
        updated = model.forward_members(*inputs)
        assert not torch.equal(members[:, 1], updated[:, 1])
        assert torch.equal(members[:, [0, 2, 3]], updated[:, [0, 2, 3]])
        parameter[1].sub_(0.5)


@torch.inference_mode()
def test_plr_math_frequency_isolation_and_precision():
    model = build_model(PLR).eval()
    plr = model.plr
    x = torch.randn(7, 6)  # [B, F_num]
    assert plr.freq.shape == (3, 16) and plr.projection.weight.shape == (4, 32)
    z = x[:, PLR.plr_indices, None] * (2 * torch.pi) * plr.freq
    waves = torch.cat([torch.sin(z), torch.cos(z)], dim=-1)
    linear = waves @ plr.projection.weight.T + plr.projection.bias
    expected = linear * torch.sigmoid(linear)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = plr(x)  # [B, F_plr, 4]
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    for row in range(3):
        original = plr.freq[row].clone()
        plr.freq[row].add_(0.2)
        changed = plr(x)
        others = [i for i in range(3) if i != row]
        assert torch.equal(actual[:, others], changed[:, others])
        assert not torch.equal(actual[:, row], changed[:, row])
        plr.freq[row].copy_(original)


@torch.no_grad()
def test_plr_uses_clamped_values_and_same_rescaled_feature_mask(inputs):
    model = build_model(replace(PLR, tabm_k=1, feature_dropout=0.5)).train()
    masks, current, periodic_inputs = [], [], []
    model.feature_dropout.register_forward_hook(lambda _, args, out: masks.append(out[1]))
    model.mlp.register_forward_pre_hook(lambda _, args: current.append(args[0]))
    model.plr.register_forward_pre_hook(lambda _, args: periodic_inputs.append(args[0]))
    raw, _, _, _, lengths = inputs
    raw[0, 2, 0] = -999.0
    model(*inputs)
    base = raw[torch.arange(4), lengths - 1].clamp(-10, 10)  # [B, F_num]
    assert torch.equal(periodic_inputs[0], base)
    assert torch.equal(current[0][:, :6], base * masks[0][:, :6])
    multiplier = masks[0][:, PLR.plr_indices]
    assert (multiplier == 0).any() and (multiplier == 2).any()
    blocks = current[0][:, model.width:].reshape(4, 3, 4)
    assert torch.equal(blocks, model.plr(base) * multiplier[..., None])
    assert (blocks[multiplier == 0] == 0).all()


def test_adamw_exemptions_for_adapters_frequencies_and_embeddings():
    model = build_model(PLR)
    optimizer = build_optimizer(model)
    decay = {id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]}
    for name, param in model.named_parameters():
        exempt = (param.ndim < 2 or name.startswith(("embeddings.", "adapter."))
                  or name == "plr.freq")
        assert decay[id(param)] == (0 if exempt else 0.02), name
