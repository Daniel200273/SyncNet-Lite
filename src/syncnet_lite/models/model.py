"""The full SyncNet-Lite model.

    phonemes
       |
    PhonemeEncoder            (shared)
       |
    DurationPredictor  --->  LengthRegulator
                                  |
                        +---------+---------+
                        |                   |
                    AudioHead            FaceHead
                        |                   |
                mel (B, T, 80)     blendshapes (B, T, 52)

Both outputs are indexed by the same ``T``. That is the whole trick.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..config import Config
from .encoder import PhonemeEncoder
from .heads import AudioHead, FaceHead
from .variance import DurationPredictor, LengthRegulator, durations_from_log


@dataclass
class SyncNetOutput:
    """Forward pass result.

    ``mel``/``mel_coarse`` are None when the audio head is disabled, and ``face``
    is None when the face head is. That is how B1 (face only) and B2's TTS stage
    (audio only) are expressed -- see ``ModelConfig.heads``.
    """

    mel_coarse: Tensor | None
    mel: Tensor | None
    face: Tensor | None
    log_durations: Tensor
    frame_lengths: Tensor
    frame_padding_mask: Tensor


class SyncNetLite(nn.Module):
    """End-to-end text -> (speech, facial animation).

    Training uses teacher-forced durations from forced alignment. Inference uses the
    duration predictor's own output. Passing ``durations`` selects the former.
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        m = config.model

        self.encoder = PhonemeEncoder(
            vocab_size=config.text.vocab_size,
            d_model=m.d_model,
            n_heads=m.n_heads,
            d_ff=m.d_ff,
            n_layers=m.encoder_layers,
            dropout=m.dropout,
            pad_id=config.text.pad_id,
        )
        self.duration_predictor = DurationPredictor(
            d_model=m.d_model,
            kernel_size=m.duration_predictor_kernel,
            n_layers=m.duration_predictor_layers,
            dropout=m.dropout,
        )
        self.length_regulator = LengthRegulator(max_frames=m.max_frames)

        # Heads are optional so that B1 and the cascade's TTS stage are the same
        # model under a different config, rather than separate implementations
        # that can drift apart between experiments.
        self.heads = m.heads
        self.audio_head = (
            AudioHead(
                d_model=m.d_model,
                n_mels=config.audio.n_mels,
                n_heads=m.n_heads,
                d_ff=m.d_ff,
                n_layers=m.audio_decoder_layers,
                dropout=m.dropout,
            )
            if "audio" in m.heads
            else None
        )
        self.face_head = (
            FaceHead(
                d_model=m.d_model,
                n_blendshapes=config.face.n_blendshapes,
                n_heads=m.n_heads,
                d_ff=m.d_ff,
                n_layers=m.face_decoder_layers,
                dropout=m.dropout,
            )
            if "face" in m.heads
            else None
        )

    def forward(
        self,
        phonemes: Tensor,
        durations: Tensor | None = None,
        duration_scale: float = 1.0,
    ) -> SyncNetOutput:
        """
        Args:
            phonemes: ``(B, L)`` int64 symbol ids.
            durations: ``(B, L)`` int64 ground-truth frame counts. Teacher forcing
                when given; the predictor drives expansion when omitted.
            duration_scale: inference-time speaking-rate knob. Values above 1.0 slow
                the utterance down; audio and face slow together.
        """
        encoded, phoneme_padding_mask = self.encoder(phonemes)

        # Detached input: duration gradients should not reshape the shared encoder,
        # which is being pulled in two directions already.
        log_durations = self.duration_predictor(encoded.detach(), phoneme_padding_mask)

        if durations is None:
            durations = durations_from_log(log_durations)
            durations = durations.masked_fill(phoneme_padding_mask, 0)
            if duration_scale != 1.0:
                durations = (durations * duration_scale).round().long().clamp(min=1)
                durations = durations.masked_fill(phoneme_padding_mask, 0)

        frames, frame_lengths = self.length_regulator(encoded, durations)
        frame_padding_mask = _lengths_to_mask(frame_lengths, frames.size(1))

        if self.audio_head is not None:
            mel_coarse, mel = self.audio_head(frames, frame_padding_mask)
        else:
            mel_coarse = mel = None
        face = self.face_head(frames, frame_padding_mask) if self.face_head is not None else None

        return SyncNetOutput(
            mel_coarse=mel_coarse,
            mel=mel,
            face=face,
            log_durations=log_durations,
            frame_lengths=frame_lengths,
            frame_padding_mask=frame_padding_mask,
        )

    @torch.inference_mode()
    def synthesize(self, phonemes: Tensor, duration_scale: float = 1.0) -> SyncNetOutput:
        self.eval()
        return self.forward(phonemes, durations=None, duration_scale=duration_scale)


def _lengths_to_mask(lengths: Tensor, max_len: int) -> Tensor:
    """``(B,)`` lengths -> ``(B, max_len)`` bool mask, True at padding."""
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return positions >= lengths.unsqueeze(1)
