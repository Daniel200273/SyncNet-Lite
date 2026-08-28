"""Facial animation targets.

GRID's video runs at 25 fps; the model runs at ~86.13 fps. Everything in this
module exists to close that gap *once*, at preprocessing time, so no part of the
training loop has to think about two clocks.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from ..config import AudioConfig, FaceConfig

#: Path to the MediaPipe Face Landmarker model bundle. Downloaded separately;
#: override with the ``FACE_LANDMARKER_MODEL`` environment variable.
FACE_LANDMARKER_MODEL = os.environ.get("FACE_LANDMARKER_MODEL", "models/face_landmarker.task")


#: MediaPipe's blendshape category list opens with a ``_neutral`` entry that is
#: not a blendshape -- it is the residual "no expression" score. Dropping it
#: leaves the 51 real ARKit coefficients, which is why the GRID config sets
#: ``face.n_blendshapes: 51`` rather than the 52 you might expect.
NEUTRAL_CATEGORY = "_neutral"


def load_blendshapes(path: str) -> np.ndarray:
    """Load per-frame coefficients, shape ``(T_src, n_blendshapes)``.

    Dispatches on extension:

    * a **directory** -- a folder of numbered image frames, for corpora that
      ship video that way. GRID does not; its archives hold ``.mpg``.
    * ``.npy`` -- already extracted, loaded as-is.
    * ``.json`` -- ARKit / Live Link Face export, either a list of frame objects
      or ``{"frames": [...]}``. Channel order is taken from the first frame's key
      order and must be consistent across the file.
    * anything else -- treated as a video container and decoded frame by frame.

    For the image and video paths the companion confidence scores are discarded
    here; call :func:`blendshapes_from_video` directly if you want them, and you
    should -- sustained non-detection means occlusion or a profile view, and
    those utterances are better dropped than learned from.
    """
    if Path(path).is_dir():
        coefficients, _ = blendshapes_from_video(path)
        return coefficients

    suffix = Path(path).suffix.lower()

    if suffix == ".npy":
        return np.load(path).astype(np.float32)

    if suffix == ".json":
        with open(path) as handle:
            payload = json.load(handle)
        frames = payload["frames"] if isinstance(payload, dict) else payload
        if not frames:
            raise ValueError(f"{path}: no frames")
        channels = [k for k in frames[0] if k != NEUTRAL_CATEGORY]
        return np.asarray(
            [[float(frame[c]) for c in channels] for frame in frames], dtype=np.float32
        )

    coefficients, _ = blendshapes_from_video(path)
    return coefficients


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")

_DIGITS = re.compile(r"(\d+)")


def frame_paths(directory: str | Path) -> list[Path]:
    """Image frames in a directory, ordered by the number in the filename.

    Numeric rather than lexicographic order, because ``10.jpg`` sorts before
    ``2.jpg`` as a string and a shuffled frame order produces blendshape
    trajectories that are wrong in a way no shape check would catch.
    """
    directory = Path(directory)
    frames = [p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    if not frames:
        raise ValueError(f"{directory}: no image frames ({', '.join(IMAGE_SUFFIXES)})")

    def key(path: Path) -> tuple:
        digits = _DIGITS.findall(path.stem)
        return (int(digits[-1]) if digits else -1, path.stem)

    ordered = sorted(frames, key=key)
    if any(not _DIGITS.findall(p.stem) for p in ordered):
        raise ValueError(
            f"{directory}: some frames have no number in the filename, so their "
            "order cannot be recovered. Rename them before extracting."
        )
    return ordered


def _iter_frames(path: str):
    """Yield RGB frames from either a video container or a directory of images.

    GRID ships ``.mpg``, so the container case is the normal one; the directory
    case covers corpora that distribute per-frame images.
    """
    import cv2

    target = Path(path)

    if target.is_dir():
        for frame_path in frame_paths(target):
            image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"{frame_path}: could not be decoded")
            yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return

    capture = cv2.VideoCapture(str(target))
    if not capture.isOpened():
        raise ValueError(f"{path}: OpenCV could not open this video")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def blendshapes_from_video(
    path: str, drop_neutral: bool = True, source_fps: float = 25.0
) -> tuple[np.ndarray, np.ndarray]:
    """Run MediaPipe Face Landmarker over a video or a directory of frames.

    Returns ``(coefficients, detected)``: an ``(T_src, C)`` float array and a
    ``(T_src,)`` boolean marking frames where a face was actually found. Frames
    with no detection repeat the previous frame's coefficients rather than
    dropping out, so the array stays on the source's own uniform time grid --
    :func:`resample_to_frame_rate` depends on that spacing being even.

    ``detected`` is the quality signal worth acting on: an utterance where it is
    mostly False is an occlusion or a profile view, and belongs in the drop list
    rather than the training set.

    Requires ``mediapipe`` and the ``face_landmarker.task`` model bundle, which
    is a separate download -- see ``FACE_LANDMARKER_MODEL``.

    The landmarker is built per call because VIDEO mode requires timestamps to
    increase monotonically over the landmarker's lifetime, not per clip. If you
    hoist it out to save the construction cost, give it a clock that keeps
    counting across clips or the second utterance fails.

    Requires ``mediapipe < 1.0``; see the ``face`` extra in ``pyproject.toml``.
    """
    import mediapipe as mp

    base_options = mp.tasks.BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1,
    )

    rows: list[list[float]] = []
    detected: list[bool] = []
    previous: list[float] | None = None

    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for index, rgb in enumerate(_iter_frames(path)):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(index * 1000 / source_fps))

            if result.face_blendshapes:
                values = [
                    c.score
                    for c in result.face_blendshapes[0]
                    if not (drop_neutral and c.category_name == NEUTRAL_CATEGORY)
                ]
                previous = values
                rows.append(values)
                detected.append(True)
            elif previous is not None:
                rows.append(previous)
                detected.append(False)
            else:
                # No face yet seen; the channel count is unknown until the first
                # detection, so leave a hole and back-fill below.
                rows.append([])
                detected.append(False)

    if previous is None:
        raise ValueError(f"{path}: no face detected in any frame")

    width = len(previous)
    filled = [row if row else [0.0] * width for row in rows]
    return np.asarray(filled, dtype=np.float32), np.asarray(detected, dtype=bool)


def resample_to_frame_rate(
    blendshapes: np.ndarray,
    source_fps: float,
    audio_config: AudioConfig,
    n_target_frames: int,
    source_offset: float = 0.0,
) -> np.ndarray:
    """Linearly resample ``(T_src, C)`` onto the mel frame grid -> ``(n_target_frames, C)``.

    Linear interpolation is adequate because blendshape trajectories are already
    smooth relative to the frame rate. It is also monotone, which matters: a cubic
    spline can overshoot past the rig's valid range and produce a jaw that
    hyperextends for a frame or two on plosives.

    ``source_offset`` is where mel frame 0 falls on the *source's* clock, in
    seconds. GRID's streams do not start together -- the video runs the full
    three seconds while the wav is trimmed to the speech region -- so leaving it
    at 0.0 shifts every blendshape trajectory about a second against its audio.
    The arrays still match in length and nothing raises. See
    ``scripts/preprocess.py::video_offset_seconds``.
    """
    source_times = np.arange(len(blendshapes), dtype=np.float64) / source_fps
    target_times = (
        source_offset + np.arange(n_target_frames, dtype=np.float64) / audio_config.frame_rate
    )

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
