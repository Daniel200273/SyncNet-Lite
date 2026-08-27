"""Mel spectrogram extraction -- the module that defines the shared time base.

Change ``hop_length`` here and you change the frame rate of the entire system,
including the face targets. Preprocessed data becomes invalid; re-run the whole
pipeline rather than trusting a partial rebuild.
"""

from __future__ import annotations

import numpy as np

from ..config import AudioConfig


def load_wav(path: str, sample_rate: int) -> np.ndarray:
    """Load a mono waveform, resampling if needed.

    TODO: implement with ``soundfile`` + ``librosa.resample``, or ``torchaudio.load``.
    Return float32 in ``[-1, 1]``, shape ``(n_samples,)``.
    """
    raise NotImplementedError


def wav_to_mel(wav: np.ndarray, config: AudioConfig) -> np.ndarray:
    """Log-mel spectrogram, shape ``(T, n_mels)``.

    TODO: implement. The conventional recipe:
      1. STFT with ``n_fft``/``hop_length``/``win_length``, centred, reflect-padded.
      2. Magnitude -> mel filterbank (``f_min``..``f_max``).
      3. ``log(clamp(mel, min=1e-5))``.

    Whatever vocoder you pair with at inference must have been trained on mels built
    the same way; mismatched normalisation is the single most common cause of a
    model that trains beautifully and synthesises noise.
    """
    raise NotImplementedError


def frames_for_samples(n_samples: int, config: AudioConfig) -> int:
    """Frame count a waveform will produce, assuming centred STFT."""
    return int(n_samples // config.hop_length) + 1


def seconds_to_frames(seconds: float, config: AudioConfig) -> int:
    return int(round(seconds * config.frame_rate))
