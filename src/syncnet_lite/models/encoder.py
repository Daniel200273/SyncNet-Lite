"""Shared phoneme encoder.

This is the part of the network both heads read from. Whatever linguistic structure
lives here has to serve speech and face alike, which is the entire bet of the
project: articulation and acoustics are two projections of one underlying gesture,
so one encoder should be able to feed both.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class PositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positions, applied to ``(B, T, D)`` tensors."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pe[:, : x.size(1)]


class PhonemeEncoder(nn.Module):
    """Embed a phoneme sequence and contextualise it.

    Args:
        vocab_size: size of the phoneme symbol table.
        d_model: hidden width shared across the whole network.
        n_heads / d_ff / n_layers / dropout: transformer hyperparameters.
        pad_id: symbol id used for padding; masked out of attention.

    Shapes:
        input  ``(B, L)`` int64 phoneme ids
        output ``(B, L, D)`` float
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 2,
        d_ff: int = 1024,
        n_layers: int = 4,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.positions = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, phonemes: Tensor) -> tuple[Tensor, Tensor]:
        """Returns ``(encoded, padding_mask)`` where the mask is True at pad positions."""
        padding_mask = phonemes.eq(self.pad_id)

        x = self.embedding(phonemes) * math.sqrt(self.d_model)
        x = self.dropout(self.positions(x))
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        return self.norm(x), padding_mask
