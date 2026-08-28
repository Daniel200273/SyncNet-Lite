"""Frame ordering and blendshape loading.

The test that matters here is the ordering one. GRID's Zenodo release ships each
utterance as a directory of numbered JPEGs, and a directory listing is not
sorted -- nor is a lexicographic sort correct, since ``10.jpg`` precedes
``2.jpg`` as a string. Frames in the wrong order produce a blendshape trajectory
that is the right shape, the right length, and completely wrong, which no
downstream check would catch.
"""

from __future__ import annotations

import numpy as np
import pytest

from syncnet_lite.config import AudioConfig, FaceConfig
from syncnet_lite.data.face import (
    clamp_to_valid_range,
    frame_paths,
    load_blendshapes,
    resample_to_frame_rate,
)


def make_frames(directory, names):
    for name in names:
        (directory / name).write_bytes(b"")
    return directory


def test_frames_sort_numerically_not_lexicographically(tmp_path):
    make_frames(tmp_path, ["1.jpg", "2.jpg", "10.jpg", "11.jpg", "20.jpg"])

    ordered = [p.name for p in frame_paths(tmp_path)]

    assert ordered == ["1.jpg", "2.jpg", "10.jpg", "11.jpg", "20.jpg"]
    assert ordered != sorted(ordered), "a plain string sort would be wrong here"


def test_zero_padded_and_prefixed_frames_sort_correctly(tmp_path):
    make_frames(tmp_path, ["frame_007.jpg", "frame_010.jpg", "frame_002.jpg"])
    assert [p.name for p in frame_paths(tmp_path)] == [
        "frame_002.jpg",
        "frame_007.jpg",
        "frame_010.jpg",
    ]


def test_unnumbered_frames_raise_rather_than_guess(tmp_path):
    make_frames(tmp_path, ["a.jpg", "b.jpg"])
    with pytest.raises(ValueError, match="no number in the filename"):
        frame_paths(tmp_path)


def test_directory_without_images_raises(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing to see")
    with pytest.raises(ValueError, match="no image frames"):
        frame_paths(tmp_path)


def test_load_npy_passthrough(tmp_path):
    path = tmp_path / "s1_bbaf2n.npy"
    np.save(path, np.random.rand(75, 51).astype(np.float32))
    assert load_blendshapes(str(path)).shape == (75, 51)


def test_load_arkit_json_drops_neutral(tmp_path):
    path = tmp_path / "capture.json"
    path.write_text('[{"_neutral": 0.9, "jawOpen": 0.1, "mouthClose": 0.2}]')
    assert load_blendshapes(str(path)).shape == (1, 2)


def test_resampling_lands_on_the_shared_time_base():
    """25 fps video onto the 86.13 fps mel grid -- the 3.4x stretch."""
    audio = AudioConfig()
    source = np.random.rand(75, 51).astype(np.float32)  # GRID: 75 frames, 3 s

    n_frames = 259
    resampled = resample_to_frame_rate(source, 25.0, audio, n_frames)

    assert resampled.shape == (n_frames, 51)
    assert np.isfinite(resampled).all()
    # Linear interpolation is monotone, so it cannot overshoot the source range.
    assert resampled.min() >= source.min() - 1e-6
    assert resampled.max() <= source.max() + 1e-6


def test_source_offset_shifts_the_sampling_window():
    """GRID's wav is trimmed but its video is not, so the two streams need an
    offset. Without one, the face trajectory is about a second out of step."""
    audio = AudioConfig()
    # A ramp, so the value at any source time is that time's index.
    source = np.arange(75, dtype=np.float32).reshape(75, 1)

    at_zero = resample_to_frame_rate(source, 25.0, audio, 100, source_offset=0.0)
    at_one = resample_to_frame_rate(source, 25.0, audio, 100, source_offset=1.0)

    assert at_zero[0, 0] == pytest.approx(0.0)
    # One second in at 25 fps is source frame 25.
    assert at_one[0, 0] == pytest.approx(25.0)
    assert not np.allclose(at_zero, at_one), "offset must actually change the output"


def test_offset_sampling_stays_inside_the_source():
    """np.interp holds the endpoints, so an offset past the end must not wrap
    or produce NaN -- it should flatten onto the last real frame."""
    audio = AudioConfig()
    source = np.arange(75, dtype=np.float32).reshape(75, 1)

    resampled = resample_to_frame_rate(source, 25.0, audio, 60, source_offset=2.8)

    assert np.isfinite(resampled).all()
    assert resampled.max() <= 74.0 + 1e-6


def test_clamping_keeps_coefficients_in_rig_range():
    face = FaceConfig()
    values = np.array([[-0.5, 0.5, 1.7]], dtype=np.float32)
    clamped = clamp_to_valid_range(values, face)
    assert clamped.min() >= face.clamp[0]
    assert clamped.max() <= face.clamp[1]
