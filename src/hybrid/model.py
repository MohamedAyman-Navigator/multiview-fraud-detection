"""Shared categorical embeddings, packed card history and current-transaction MLP."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from .data import TIME_GAP_SCALE


@dataclass(frozen=True)
class ModelConfig:
    n_num: int
    cardinalities: tuple[int, ...]
    clip: float = 10.0
    unknown_p: float = 0.05
    use_time_gaps: bool = True
    step_dim: int = 192
    lstm_hidden: int = 128
    mlp_dims: tuple[int, int] = (512, 256)
    head_dim: int = 128
    dropout: float = 0.3
    time_gap_scale: float = TIME_GAP_SCALE

    def __post_init__(self) -> None:
        if self.n_num < 0 or any(card < 3 for card in self.cardinalities):
            raise ValueError("Invalid numeric width or categorical cardinalities")
        if not 0 <= self.unknown_p <= 1 or not 0 <= self.dropout <= 1:
            raise ValueError("Dropout probabilities must be in [0, 1]")
        if not math.isfinite(self.clip) or self.clip <= 0:
            raise ValueError("clip must be positive and finite")
        if not math.isclose(self.time_gap_scale, TIME_GAP_SCALE, rel_tol=1e-14):
            raise ValueError("Incompatible time-gap scale")


def _block(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    """Project the last axis [..., in_dim] to [..., out_dim]."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout)
    )


class HybridMLPLSTM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.ModuleList(
            nn.Embedding(card, min(32, round(1.6 * card ** 0.56)), padding_idx=0)
            for card in config.cardinalities
        )
        width = config.n_num + sum(embedding.embedding_dim for embedding in self.embeddings)
        self.step_projection = _block(
            width + int(config.use_time_gaps), config.step_dim, config.dropout
        )
        self.lstm = nn.LSTM(config.step_dim, config.lstm_hidden, batch_first=True)
        first, second = config.mlp_dims
        self.mlp = nn.Sequential(
            _block(width, first, config.dropout), _block(first, second, config.dropout)
        )
        self.fusion = _block(config.lstm_hidden + second, config.head_dim, config.dropout)
        self.output = nn.Linear(config.head_dim, 1)

    def unknown_dropout(self, x_cat: Tensor) -> Tensor:
        """Replace known IDs independently in [B, T, F_cat], preserving reserved IDs."""
        if not self.training or self.config.unknown_p == 0:
            return x_cat
        replace = torch.rand(x_cat.shape, device=x_cat.device) < self.config.unknown_p
        return x_cat.masked_fill(replace & (x_cat >= 3), 2)

    def forward(
        self, x_num: Tensor, x_cat: Tensor, gaps: Tensor, lengths: Tensor
    ) -> Tensor:
        """[B, T, F_num], [B, T, F_cat], [B, T], CPU [B] -> float32 logits [B]."""
        device = x_num.device
        if x_num.ndim != 3 or x_num.size(-1) != self.config.n_num:
            raise ValueError("Expected x_num [B, T, F_num] matching the model config")
        batch, steps, _ = x_num.shape
        if x_cat.shape != (batch, steps, len(self.embeddings)) or gaps.shape != (batch, steps):
            raise ValueError("Expected matching x_cat [B, T, F_cat] and gaps [B, T]")
        if (lengths.device.type != "cpu" or lengths.shape != (batch,)
                or lengths.dtype != torch.int64):
            raise ValueError("Expected CPU int64 lengths [B]")
        if ((lengths < 1) | (lengths > steps)).any():
            raise ValueError("lengths must be between 1 and T")
        ends = lengths.to(device, non_blocking=True) - 1  # [B]
        padded = torch.arange(steps, device=device) > ends[:, None]  # [B, T]
        numeric = x_num.clamp(-self.config.clip, self.config.clip)
        # Protect embeddings even when an inference caller supplies arbitrary padding.
        ids = self.unknown_dropout(x_cat.masked_fill(padded.unsqueeze(-1), 0))
        embedded = [layer(ids[:, :, j]) for j, layer in enumerate(self.embeddings)]
        features = torch.cat([numeric, *embedded], dim=-1)  # [B, T, D] shared by both branches

        history = features
        if self.config.use_time_gaps:
            history = torch.cat((features, gaps.unsqueeze(-1)), dim=-1)  # [B, T, D+1]
        projected = self.step_projection(history)  # [B, T, step_dim]
        # A packed CUDA LSTM can silently use float16 under bf16 autocast.
        with torch.autocast(device_type=device.type, enabled=False):
            packed = pack_padded_sequence(
                projected.float(), lengths, batch_first=True, enforce_sorted=False
            )
            _, (hidden, _) = self.lstm(packed)  # [1, B, lstm_hidden]

        current = features[torch.arange(batch, device=device), ends]  # [B, D]
        tabular = self.mlp(current)  # [B, mlp_dims[1]]
        fused = self.fusion(torch.cat((hidden[-1], tabular), dim=-1))  # [B, head_dim]
        # Keep closely ranked logits distinct for average precision and threshold tuning.
        with torch.autocast(device_type=device.type, enabled=False):
            return self.output(fused.float()).squeeze(-1)  # [B], including B=1
