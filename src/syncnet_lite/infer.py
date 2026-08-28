"""Inference: text in, waveform plus animation curves out.

The two outputs leave at different rates on purpose. Audio goes to a vocoder at the
mel frame rate; animation is decimated to whatever the target engine wants, usually
30 or 60 fps. Decimation happens last, after the model has done its work on the
shared grid, so nothing about the alignment depends on the export rate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data.face import smooth
from .data.text import phonemes_to_ids, text_to_phonemes
from .models import SyncNetLite, SyncNetOutput


def synthesize(
    model: SyncNetLite,
    text: str,
    config: Config,
    duration_scale: float = 1.0,
    device: str = "cpu",
) -> SyncNetOutput:
    """Run the full text -> (mel, blendshapes) path for a single utterance."""
    phonemes = text_to_phonemes(text)
    ids = phonemes_to_ids(phonemes)
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    return model.synthesize(tensor, duration_scale=duration_scale)


def mel_to_wav(mel: np.ndarray, config: Config, n_iter: int = 60) -> np.ndarray:
    """Vocode a log-mel spectrogram to a waveform with Griffin-Lim.

    Inverts the exact convention ``data.audio.wav_to_mel`` produces: natural log,
    power 1.0 (magnitude, not power), matching filterbank bounds. If you change
    one, change both.

    Griffin-Lim sounds metallic, and that is genuinely useful for now -- it
    forces you to judge the model on alignment and prosody before timbre
    distracts you. None of the comparison-table metrics need a waveform at all;
    they are computed in mel and blendshape space. Swap in HiFi-GAN
    (``jik876/hifi-gan``) only once the four systems are trained and compared.
    """
    import librosa

    magnitudes = np.exp(mel.T.astype(np.float64))  # (T, n_mels) -> (n_mels, T)
    return librosa.feature.inverse.mel_to_audio(
        M=magnitudes,
        sr=config.audio.sample_rate,
        n_fft=config.audio.n_fft,
        hop_length=config.audio.hop_length,
        win_length=config.audio.win_length,
        window="hann",
        center=True,
        power=1.0,
        n_iter=n_iter,
        fmin=config.audio.f_min,
        fmax=config.audio.f_max,
    ).astype(np.float32)


def decimate_to_fps(
    blendshapes: np.ndarray,
    source_frame_rate: float,
    target_fps: float,
) -> np.ndarray:
    """Resample animation from the model's grid to the engine's frame rate."""
    duration = len(blendshapes) / source_frame_rate
    n_target = int(round(duration * target_fps))
    source_times = np.arange(len(blendshapes)) / source_frame_rate
    target_times = np.arange(n_target) / target_fps

    return np.stack(
        [
            np.interp(target_times, source_times, blendshapes[:, c])
            for c in range(blendshapes.shape[1])
        ],
        axis=1,
    ).astype(np.float32)


def export_animation(
    blendshapes: np.ndarray,
    path: str | Path,
    fps: float = 60.0,
    smooth_window: int = 3,
    channel_names: list[str] | None = None,
) -> None:
    """Write animation curves as JSON for a downstream renderer.

    TODO: add an FBX or Alembic writer if you are handing this to a DCC tool. JSON
    is here because it is inspectable -- when the mouth does something strange you
    want to read the numbers, not open Maya.
    """
    curves = smooth(blendshapes, window=smooth_window)
    payload = {
        "fps": fps,
        "frames": len(curves),
        "channels": channel_names or [f"blendshape_{i}" for i in range(curves.shape[1])],
        "values": curves.round(5).tolist(),
    }
    Path(path).write_text(json.dumps(payload))
