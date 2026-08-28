"""Duration prediction and length regulation.

This module is where phoneme time becomes frame time. Because both heads consume the
*same* expanded sequence, a duration error shifts audio and face together rather than
sliding them apart -- the failure mode degrades gracefully into "slightly wrong
pacing" instead of "visibly out of sync".
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DurationPredictor(nn.Module):
    """Predict log-domain frame counts per phoneme.

    Log domain because durations are strictly positive and roughly log-normal;
    regressing them directly makes the loss dominated by long vowels.

    Shapes:
        input  ``(B, L, D)``
        output ``(B, L)`` log-durations
    """

    def __init__(
        self,
        d_model: int = 256,
        kernel_size: int = 3,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # LayerNorm over channels needs a transpose, which is done explicitly in
        # forward rather than smuggled into a Sequential -- so the stack is held as
        # parallel conv/norm lists.
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2)
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(d_model, 1)

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        h = x
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h = conv(h.transpose(1, 2)).transpose(1, 2)
            h = self.dropout(torch.relu(norm(h)))
        log_durations = self.projection(h).squeeze(-1)
        if padding_mask is not None:
            log_durations = log_durations.masked_fill(padding_mask, 0.0)
        return log_durations


class LengthRegulator(nn.Module):
    """Repeat each phoneme state by its duration to reach frame resolution.

    Shapes:
        encoded   ``(B, L, D)``
        durations ``(B, L)`` int64, frames per phoneme
        output    ``(B, T, D)`` with ``T = max(sum(durations))``
    """

    def __init__(self, max_frames: int = 2000) -> None:
        super().__init__()
        self.max_frames = max_frames

    def forward(self, encoded: Tensor, durations: Tensor) -> tuple[Tensor, Tensor]:
        durations = durations.clamp(min=0).long()
        lengths = durations.sum(dim=1)

        if int(lengths.max()) > self.max_frames:
            raise ValueError(
                f"length regulator asked for {int(lengths.max())} frames, "
                f"limit is {self.max_frames}; the duration predictor has likely diverged"
            )

        expanded = [
            torch.repeat_interleave(seq, dur, dim=0)
            for seq, dur in zip(encoded, durations, strict=True)
        ]
        padded = nn.utils.rnn.pad_sequence(expanded, batch_first=True)
        return padded, lengths


def durations_from_log(log_durations: Tensor, min_frames: int = 1) -> Tensor:
    """Inference-time conversion: exponentiate, round, floor at ``min_frames``.

    Every phoneme gets at least one frame. Dropping a phoneme entirely is worse than
    rushing it -- a missing consonant is audible and visible.
    """
    return torch.clamp(torch.round(torch.exp(log_durations) - 1.0), min=min_frames).long()
