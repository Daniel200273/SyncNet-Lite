"""Mel spectrogram extraction -- the module that defines the shared time base.

Change ``hop_length`` here and you change the frame rate of the entire system,
including the face targets. Preprocessed data becomes invalid; re-run the whole
pipeline rather than trusting a partial rebuild.
"""

from __future__ import annotations

import numpy as np

from ..config import AudioConfig

#: Floor applied before the log. Matches the HiFi-GAN reference implementation
#: (``jik876/hifi-gan``); change it and a pretrained vocoder checkpoint will
#: receive mels on a different scale than it was trained on.
MEL_FLOOR = 1e-5


def load_wav(path: str, sample_rate: int) -> np.ndarray:
    """Load a mono waveform at ``sample_rate``, resampling if needed.

    GRID ships 25 kHz audio and the time base runs at 22050 Hz, so this resamples
    on essentially every call. ``librosa.load`` with ``sr=`` set does both steps.
    """
    import librosa

    wav, _ = librosa.load(path, sr=sample_rate, mono=True)
    return wav.astype(np.float32)


def wav_to_mel(wav: np.ndarray, config: AudioConfig) -> np.ndarray:
    """Log-mel spectrogram, shape ``(T, n_mels)``.

    Centred, reflect-padded STFT -> mel filterbank -> natural log with a floor.
    ``T`` is therefore ``frames_for_samples(len(wav), config)``, which is what the
    face resampling grid is built against.

    The mel convention here is the HiFi-GAN one: natural log, floor at
    :data:`MEL_FLOOR`, no per-utterance mean/variance normalisation. If you pair
    this with a vocoder trained on a different convention the model will train
    beautifully and synthesise noise -- that mismatch is the single most common
    cause of the symptom, and it is silent.
    """
    import librosa

    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window="hann",
        center=True,
        pad_mode="reflect",
        power=1.0,
        n_mels=config.n_mels,
        fmin=config.f_min,
        fmax=config.f_max,
    )
    log_mel = np.log(np.clip(mel, a_min=MEL_FLOOR, a_max=None))
    return log_mel.T.astype(np.float32)  # (n_mels, T) -> (T, n_mels)


def frames_for_samples(n_samples: int, config: AudioConfig) -> int:
    """Frame count a waveform will produce, assuming centred STFT."""
    return int(n_samples // config.hop_length) + 1


def seconds_to_frames(seconds: float, config: AudioConfig) -> int:
    return int(round(seconds * config.frame_rate))
