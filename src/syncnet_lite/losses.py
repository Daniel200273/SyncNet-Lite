"""Multitask objective.

    L = w_mel * L_mel + w_face * L_face + w_dur * L_dur + w_sync * L_sync

The first three are ordinary reconstruction terms. The fourth is the interesting
one and the only one that couples the heads, so it is documented at length below.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import LossConfig
from .models.model import SyncNetOutput


@dataclass
class LossBreakdown:
    total: Tensor
    mel: Tensor
    face: Tensor
    duration: Tensor
    sync: Tensor

    def to_log(self) -> dict[str, float]:
        return {k: float(v.detach()) for k, v in self.__dict__.items()}


def masked_l1(pred: Tensor, target: Tensor, padding_mask: Tensor) -> Tensor:
    """L1 over valid frames only. ``padding_mask`` is True where padded."""
    valid = (~padding_mask).unsqueeze(-1).float()
    denominator = valid.sum() * pred.size(-1)
    return (torch.abs(pred - target) * valid).sum() / denominator.clamp(min=1.0)


def mouth_openness(face: Tensor, jaw_open_index: int) -> Tensor:
    """Reduce blendshapes to a single scalar-per-frame aperture signal.

    ``jaw_open_index`` comes from ``FaceConfig.jaw_open_index`` and depends
    entirely on how your extractor orders channels -- there is no universal
    answer, which is why this takes it as an argument rather than defaulting.
    Get it wrong and nothing raises: the sync term simply optimises the
    correlation between loudness and some unrelated channel.
    """
    return face[..., jaw_open_index]


def mel_energy(mel: Tensor) -> Tensor:
    """Per-frame loudness proxy: mean over mel bins."""
    return mel.mean(dim=-1)


def sync_loss(mel: Tensor, face: Tensor, padding_mask: Tensor, jaw_open_index: int = 24) -> Tensor:
    """Correlation loss between acoustic energy and mouth aperture.

    WHAT THIS IS. A cheap stand-in for a learned audio-visual sync discriminator.
    It asks that loud frames coincide with open-mouth frames, after both signals are
    standardised per utterance so absolute scale does not matter.

    WHAT IT IS NOT. It cannot tell /m/ from /b/, and it will happily reward a face
    that flaps in time with the volume envelope while forming the wrong shapes. It
    buys temporal alignment, not phonetic correctness -- the reconstruction losses
    have to supply the latter.

    THE UPGRADE PATH. Replace this with a small contrastive scorer trained on
    (audio window, face window) pairs with temporally shifted negatives, i.e. the
    original SyncNet objective. Keep the signature so the swap is local.
    """
    valid = (~padding_mask).float()
    counts = valid.sum(dim=1, keepdim=True).clamp(min=2.0)

    audio_signal = mel_energy(mel) * valid
    face_signal = mouth_openness(face, jaw_open_index) * valid

    def standardise(x: Tensor) -> Tensor:
        mean = x.sum(dim=1, keepdim=True) / counts
        centred = (x - mean) * valid
        std = torch.sqrt((centred.pow(2).sum(dim=1, keepdim=True) / counts) + 1e-8)
        return centred / std

    correlation = (standardise(audio_signal) * standardise(face_signal)).sum(
        dim=1
    ) / counts.squeeze(1)
    return (1.0 - correlation).mean()


def compute_loss(
    output: SyncNetOutput,
    mel_target: Tensor,
    face_target: Tensor,
    duration_target: Tensor,
    phoneme_padding_mask: Tensor,
    weights: LossConfig,
    jaw_open_index: int = 24,
) -> LossBreakdown:
    """Assemble the multitask loss.

    Args:
        output: forward pass result.
        mel_target: ``(B, T, n_mels)``.
        face_target: ``(B, T, n_blendshapes)``.
        duration_target: ``(B, L)`` int64 ground-truth frame counts.
        phoneme_padding_mask: ``(B, L)`` True at padded phonemes.
    """
    frame_mask = output.frame_padding_mask
    produced = output.mel if output.mel is not None else output.face
    frames = min(produced.size(1), mel_target.size(1), face_target.size(1))

    zero = torch.zeros((), device=produced.device)

    # A head that was not built contributes nothing. This is what lets B1
    # (face only) and the cascade's TTS stage (audio only) run through the same
    # loss function as M, so the three are never accidentally optimising
    # differently-shaped objectives.
    if output.mel is not None:
        mel_loss = masked_l1(
            output.mel_coarse[:, :frames], mel_target[:, :frames], frame_mask[:, :frames]
        ) + masked_l1(output.mel[:, :frames], mel_target[:, :frames], frame_mask[:, :frames])
    else:
        mel_loss = zero

    if output.face is not None:
        face_loss = masked_l1(
            output.face[:, :frames], face_target[:, :frames], frame_mask[:, :frames]
        )
    else:
        face_loss = zero

    # Duration targets go through log1p to match the predictor's parameterisation.
    log_target = torch.log1p(duration_target.float())
    duration_loss = F.mse_loss(
        output.log_durations.masked_fill(phoneme_padding_mask, 0.0),
        log_target.masked_fill(phoneme_padding_mask, 0.0),
    )

    # The sync term couples the two heads, so it only exists when both are built.
    if weights.sync > 0 and output.mel is not None and output.face is not None:
        sync = sync_loss(
            output.mel[:, :frames],
            output.face[:, :frames],
            frame_mask[:, :frames],
            jaw_open_index,
        )
    else:
        sync = zero

    total = (
        weights.mel * mel_loss
        + weights.face * face_loss
        + weights.duration * duration_loss
        + weights.sync * sync
    )
    return LossBreakdown(
        total=total, mel=mel_loss, face=face_loss, duration=duration_loss, sync=sync
    )
