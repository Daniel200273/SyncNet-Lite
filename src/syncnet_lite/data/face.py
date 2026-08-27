"""Facial animation targets.

Capture runs at 30 or 60 fps; the model runs at ~86.13 fps. Everything in this
module exists to close that gap *once*, at preprocessing time, so that no part of
the training loop has to think about two clocks.
"""

from __future__ import annotations

import numpy as np

from ..config import AudioConfig, FaceConfig


def load_blendshapes(path: str) -> np.ndarray:
    """Load per-frame coefficients, shape ``(T_src, n_blendshapes)``.

    TODO: implement for your capture format. Common sources:
      - ARKit / Live Link Face JSON exports (52 coefficients, 60 fps)
      - MediaPipe Face Landmarker blendshape output (52 coefficients, video fps)
      - 3DMM fitting output such as DECA or EMOCA (expression parameters)

    If you extract from video with MediaPipe, keep the per-frame confidence scores
    around -- utterances with sustained low confidence are usually occlusions or
    profile views, and they are worth dropping rather than learning from.
    """
    raise NotImplementedError


def resample_to_frame_rate(
    blendshapes: np.ndarray,
    source_fps: float,
    audio_config: AudioConfig,
    n_target_frames: int,
) -> np.ndarray:
    """Linearly resample ``(T_src, C)`` onto the mel frame grid -> ``(n_target_frames, C)``.

    Linear interpolation is adequate because blendshape trajectories are already
    smooth relative to the frame rate. It is also monotone, which matters: a cubic
    spline can overshoot past the rig's valid range and produce a jaw that
    hyperextends for a frame or two on plosives.
    """
    source_times = np.arange(len(blendshapes), dtype=np.float64) / source_fps
    target_times = np.arange(n_target_frames, dtype=np.float64) / audio_config.frame_rate

    resampled = np.empty((n_target_frames, blendshapes.shape[1]), dtype=np.float32)
    for channel in range(blendshapes.shape[1]):
        resampled[:, channel] = np.interp(target_times, source_times, blendshapes[:, channel])
    return resampled


def clamp_to_valid_range(blendshapes: np.ndarray, config: FaceConfig) -> np.ndarray:
    low, high = config.clamp
    return np.clip(blendshapes, low, high).astype(np.float32)


def smooth(blendshapes: np.ndarray, window: int = 3) -> np.ndarray:
    """Centred moving average, applied at export rather than to training targets.

    Smoothing the targets teaches the model to predict smoothed motion, which reads
    as sluggish. Smoothing the *output* removes single-frame jitter without that
    cost. Keep the window short; beyond about 5 frames consonants start to blur.
    """
    if window <= 1:
        return blendshapes
    kernel = np.ones(window, dtype=np.float32) / window
    padded = np.pad(blendshapes, ((window // 2, window // 2), (0, 0)), mode="edge")
    return np.stack(
        [np.convolve(padded[:, c], kernel, mode="valid") for c in range(blendshapes.shape[1])],
        axis=1,
    )[: len(blendshapes)]
