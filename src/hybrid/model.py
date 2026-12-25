"""Packed transaction histories with a hybrid or residual-attention tabular branch."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

from .data import TIME_GAP_SCALE


@dataclass(frozen=True)
class ModelConfig:
    n_num: int
    cardinalities: tuple[int, ...]
    arch: str = "resattn"
    clip: float = 10.0
    unknown_p: float = 0.02
    use_time_gaps: bool = True
    step_dim: int | None = None
    lstm_hidden: int = 128
    mlp_dims: tuple[int, ...] | None = None
    head_dim: int = 128
    dropout: float = 0.35
    feature_dropout: float = 0.1
    tabm_k: int = 1
    plr_dim: int = 0
    plr_frequencies: int = 16
    plr_sigma: float = 0.1
    plr_indices: tuple[int, ...] = ()
    time_gap_scale: float = TIME_GAP_SCALE

    def __post_init__(self) -> None:
        if self.arch not in ("hybrid", "resattn"):
            raise ValueError("Expected arch hybrid or resattn")
        hybrid = self.arch == "hybrid"
        if self.step_dim is None:
            object.__setattr__(self, "step_dim", 192 if hybrid else 160)
        if self.mlp_dims is None:
            object.__setattr__(self, "mlp_dims", (512, 256) if hybrid else (256,))
        if len(self.mlp_dims) != (2 if hybrid else 1):
            raise ValueError("Invalid tabular layer widths for architecture")
        if self.n_num < 0 or any(card < 3 for card in self.cardinalities):
            raise ValueError("Invalid numeric width or categorical cardinalities")
        if not 0 <= self.unknown_p <= 1 or not 0 <= self.dropout <= 1:
            raise ValueError("Dropout probabilities must be in [0, 1]")
        if not math.isfinite(self.clip) or self.clip <= 0:
            raise ValueError("clip must be positive and finite")
        if not math.isclose(self.time_gap_scale, TIME_GAP_SCALE, rel_tol=1e-14):
            raise ValueError("Incompatible time-gap scale")
        if not 0 <= self.feature_dropout < 1:
            raise ValueError("feature_dropout must be in [0, 1)")
        if self.tabm_k < 1 or self.plr_dim < 0 or self.plr_frequencies < 1:
            raise ValueError("Invalid TabM or PLR dimensions")
        if not 0 < self.plr_sigma < math.inf:
            raise ValueError("plr_sigma must be positive and finite")
        if hybrid and (self.tabm_k != 1 or self.plr_dim):
            raise ValueError("TabM and PLR require arch resattn")
        if self.plr_dim and (not self.plr_indices
                             or len(set(self.plr_indices)) != len(self.plr_indices)
                             or any(i < 0 or i >= self.n_num for i in self.plr_indices)):
            raise ValueError("PLR needs unique continuous column indices within the numeric input")


def _block(in_dim: int, out_dim: int, dropout: float, activation=nn.SiLU) -> nn.Sequential:
    """Project the last axis [..., in_dim] to [..., out_dim]."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), activation(), nn.Dropout(dropout)
    )


class FraudModel(nn.Module):
    """Common embedding, input validation, recurrent precision and inference contract."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.ModuleList(
            nn.Embedding(card, min(32, round(1.6 * card ** 0.56)), padding_idx=0)
            for card in config.cardinalities
        )
        self.width = config.n_num + sum(embedding.embedding_dim for embedding in self.embeddings)
        hybrid = config.arch == "hybrid"
        time_width = int(config.use_time_gaps) if hybrid else 2
        self.step_projection = _block(self.width + time_width, config.step_dim, config.dropout,
                                      nn.GELU if hybrid else nn.SiLU)
        self.lstm = nn.LSTM(config.step_dim, config.lstm_hidden, batch_first=True)

    def unknown_dropout(self, x_cat: Tensor) -> Tensor:
        """Replace known IDs independently in [B, T, F_cat], preserving reserved IDs."""
        if not self.training or self.config.unknown_p == 0:
            return x_cat
        replace = torch.rand(x_cat.shape, device=x_cat.device) < self.config.unknown_p
        return x_cat.masked_fill(replace & (x_cat >= 3), 2)

    def _features(
        self, x_num: Tensor, x_cat: Tensor, gaps: Tensor, ages: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Embed [B, T, F_num/F_cat] into [B, T, D] with ends [B] and padding [B, T]."""
        device = x_num.device
        if x_num.ndim != 3 or x_num.size(-1) != self.config.n_num:
            raise ValueError("Expected x_num [B, T, F_num] matching the model config")
        batch, steps, _ = x_num.shape
        if x_cat.shape != (batch, steps, len(self.embeddings)) or gaps.shape != (batch, steps):
            raise ValueError("Expected matching x_cat [B, T, F_cat] and gaps [B, T]")
        if ages.shape != (batch, steps):
            raise ValueError("Expected matching ages [B, T]")
        if (lengths.device.type != "cpu" or lengths.shape != (batch,)
                or lengths.dtype != torch.int64):
            raise ValueError("Expected CPU int64 lengths [B]")
        if ((lengths < 1) | (lengths > steps)).any():
            raise ValueError("lengths must be between 1 and T")
        ends = lengths.to(device, non_blocking=True) - 1  # [B]
        padded = torch.arange(steps, device=device) > ends[:, None]  # [B, T]
        numeric = x_num.clamp(-self.config.clip, self.config.clip).masked_fill_(padded[..., None], 0)
        # Protect embeddings even when an inference caller supplies arbitrary padding.
        ids = self.unknown_dropout(x_cat.masked_fill(padded.unsqueeze(-1), 0))
        embedded = [layer(ids[:, :, j]) for j, layer in enumerate(self.embeddings)]
        return torch.cat([numeric, *embedded], dim=-1), ends, padded

    def _recurrent(self, history: Tensor, lengths: Tensor) -> tuple[PackedSequence, Tensor]:
        """Run one packed LSTM on [B, T, D+time], returning packed states and [B, H]."""
        projected = self.step_projection(history)  # [B, T, step_dim]
        # A packed CUDA LSTM can silently use float16 under bf16 autocast.
        with torch.autocast(device_type=history.device.type, enabled=False):
            packed = pack_padded_sequence(
                projected.float(), lengths, batch_first=True, enforce_sorted=False
            )
            states, (hidden, _) = self.lstm(packed)  # [1, B, H]
        return states, hidden[-1]

    def forward(
        self, x_num: Tensor, x_cat: Tensor, gaps: Tensor, ages: Tensor, lengths: Tensor
    ) -> Tensor:
        """[B, T, F_num/F_cat], gaps and ages [B, T], lengths [B] -> logits [B]."""
        return self.forward_members(x_num, x_cat, gaps, ages, lengths).mean(dim=1)


class HybridMLPLSTM(FraudModel):
    """Original GELU hybrid. Ages are accepted for a common interface and ignored."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        first, second = config.mlp_dims
        self.mlp = nn.Sequential(
            _block(self.width, first, config.dropout, nn.GELU),
            _block(first, second, config.dropout, nn.GELU),
        )
        self.fusion = _block(config.lstm_hidden + second, config.head_dim, config.dropout, nn.GELU)
        self.output = nn.Linear(config.head_dim, 1)

    def forward_members(
        self, x_num: Tensor, x_cat: Tensor, gaps: Tensor, ages: Tensor, lengths: Tensor
    ) -> Tensor:
        """Gather the last valid transaction [B, D] and produce one logit [B, 1]."""
        features, ends, padded = self._features(x_num, x_cat, gaps, ages, lengths)
        history = features
        if self.config.use_time_gaps:
            history = torch.cat((features, gaps.masked_fill(padded, 0)[..., None]), dim=-1)
        _, last = self._recurrent(history, lengths)  # [B, H]
        current = features[torch.arange(len(ends), device=x_num.device), ends]  # [B, D]
        tabular = self.mlp(current)  # [B, mlp_dims[1]]
        fused = self.fusion(torch.cat((last, tabular), dim=-1))  # [B, head_dim]
        with torch.autocast(device_type=x_num.device.type, enabled=False):
            return self.output(fused.float())  # [B, 1]


class FeatureDropout(nn.Module):
    """Use one draw per sample and original column across all steps and embedding axes."""

    def __init__(self, widths: list[int], probability: float):
        super().__init__()
        self.probability = probability
        self.n_features = len(widths)
        index = torch.arange(len(widths)).repeat_interleave(torch.tensor(widths))
        self.register_buffer("feature_index", index, persistent=False)  # [D]

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Return masked features [B, T, D] and per-column multipliers [B, F_num+F_cat]."""
        mask = features.new_ones((features.size(0), self.n_features))
        if self.training and self.probability:
            mask = F.dropout(mask, p=self.probability)
            features = features * mask.index_select(1, self.feature_index)[:, None, :]
        return features, mask


class AttentionPool(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.step = nn.Linear(hidden + 2, 64)
        self.query = nn.Linear(hidden, 64, bias=False)
        self.score = nn.Linear(64, 1, bias=False)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, states: Tensor, last: Tensor, timing: Tensor, padded: Tensor) -> Tensor:
        """Condition valid states [B, T, H] on last [B, H] and timing [B, T, 2]."""
        step = self.step(torch.cat((states, timing), dim=-1))  # [B, T, 64]
        scores = self.score(torch.tanh(step + self.query(last)[:, None, :])).squeeze(-1)
        with torch.autocast(device_type=states.device.type, enabled=False):
            weights = self.softmax(scores.float().masked_fill(padded, -torch.inf))  # [B, T]
            return (weights[..., None] * states).sum(dim=1)  # [B, H]


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.branch(x)  # [B, 256] or [B, k, 256]


class PLREmbedding(nn.Module):
    """Feature-specific frequencies followed by a single shared projection."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.register_buffer("indices", torch.tensor(config.plr_indices), persistent=False)
        self.freq = nn.Parameter(torch.empty(len(config.plr_indices), config.plr_frequencies))
        nn.init.normal_(self.freq, std=config.plr_sigma)
        self.projection = nn.Linear(2 * config.plr_frequencies, config.plr_dim)

    def forward(self, numeric: Tensor) -> Tensor:
        """Clamped, pre-dropout current features [B, F_num] -> [B, F_plr, plr_dim]."""
        with torch.autocast(device_type=numeric.device.type, enabled=False):
            x = numeric.float().index_select(1, self.indices)  # [B, F_plr]
            z = (2 * math.pi * x[..., None]) * self.freq  # [B, F_plr, frequencies]
            return F.silu(self.projection(torch.cat((z.sin(), z.cos()), dim=-1)))


class TabMAdapter(nn.Module):
    def __init__(self, k: int, feature_index: Tensor, n_features: int):
        super().__init__()
        # Random signs are tied only at initialization. Every dimension then learns
        # its own scale and shift. Reserve enough random bits to distinguish all views.
        signs = torch.randint(2, (k, n_features))
        bits = min((k - 1).bit_length(), n_features)
        codes = torch.randperm(2 ** bits)[torch.arange(k) % (2 ** bits)]
        signs[:, torch.randperm(n_features)[:bits]] = (codes[:, None] >> torch.arange(bits)) & 1
        self.scale = nn.Parameter((2 * signs[:, feature_index] - 1).float())  # [k, D_tab]
        self.shift = nn.Parameter(torch.zeros_like(self.scale))

    def forward(self, x: Tensor) -> Tensor:
        return x[:, None, :] * self.scale + self.shift  # [B, D_tab] -> [B, k, D_tab]


class MemberHeads(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        """Apply row j of the output matrix only to view j, [B, k, H] -> [B, k]."""
        return (x * self.weight).sum(dim=-1) + self.bias


class ResidualAttention(FraudModel):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        widths = [1] * config.n_num + [layer.embedding_dim for layer in self.embeddings]
        self.feature_dropout = FeatureDropout(widths, config.feature_dropout)
        self.attention = AttentionPool(config.lstm_hidden)
        self.plr = PLREmbedding(config) if config.plr_dim else None
        tab_width = self.width + config.plr_dim * len(config.plr_indices)
        self.adapter = None
        if config.tabm_k > 1:
            index = self.feature_dropout.feature_index
            if self.plr is not None:
                index = torch.cat((index, self.plr.indices.repeat_interleave(config.plr_dim)))
            self.adapter = TabMAdapter(config.tabm_k, index, len(widths))
        width, = config.mlp_dims
        self.mlp = nn.Sequential(
            _block(tab_width, width, config.dropout),
            *(ResidualBlock(width, config.dropout) for _ in range(3)),
        )
        self.fusion = _block(2 * config.lstm_hidden + width, config.head_dim, config.dropout)
        self.output = (MemberHeads(config.head_dim, config.tabm_k) if self.adapter is not None
                       else nn.Linear(config.head_dim, 1))

    def forward_members(
        self, x_num: Tensor, x_cat: Tensor, gaps: Tensor, ages: Tensor, lengths: Tensor
    ) -> Tensor:
        """Compute history once per sample, then produce member logits [B, k]."""
        raw, ends, padded = self._features(x_num, x_cat, gaps, ages, lengths)
        features, mask = self.feature_dropout(raw)  # [B, T, D], [B, F_num+F_cat]
        timing = torch.stack((gaps, ages), dim=-1).masked_fill_(padded[..., None], 0)
        if not self.config.use_time_gaps:
            timing.zero_()
        packed, last = self._recurrent(torch.cat((features, timing), dim=-1), lengths)
        states, _ = pad_packed_sequence(packed, batch_first=True, total_length=x_num.size(1))
        pooled = self.attention(states, last, timing, padded)  # [B, H]
        history = torch.cat((last, pooled), dim=-1)  # [B, 2H]

        rows = torch.arange(len(ends), device=x_num.device)
        current = features[rows, ends]  # [B, D]
        if self.plr is not None:
            periodic = self.plr(raw[rows, ends, :self.config.n_num])  # [B, F_plr, d]
            periodic = periodic * mask.index_select(1, self.plr.indices)[..., None]
            current = torch.cat((current, periodic.flatten(1)), dim=-1)  # [B, D_tab]
        if self.adapter is not None:
            current = self.adapter(current)  # [B, k, D_tab]
            history = history[:, None, :].expand(-1, self.config.tabm_k, -1)
        tabular = self.mlp(current)  # [B, 256] or [B, k, 256]
        fused = self.fusion(torch.cat((history, tabular), dim=-1))  # [B, (k,) 128]
        with torch.autocast(device_type=x_num.device.type, enabled=False):
            return self.output(fused.float())  # [B, k], including k=1


def build_model(config: ModelConfig) -> FraudModel:
    """Use the same constructor for training, evaluation and checkpoint reloads."""
    return HybridMLPLSTM(config) if config.arch == "hybrid" else ResidualAttention(config)
