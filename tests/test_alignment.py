"""Frame-grid arithmetic. These are the tests that catch the invisible bugs.

A duration error does not crash anything. It produces a model that trains to a
plausible-looking loss and emits animation a few frames off the audio, which is
only detectable by watching output -- long after the compute has been spent.
"""

from __future__ import annotations

import math

import pytest

from syncnet_lite.data.alignment import (
    AlignmentError,
    Interval,
    alignment_to_targets,
    enforce_minimum_duration,
    intervals_to_durations,
    normalise_labels,
    parse_grid_align,
    parse_textgrid,
    speech_bounds,
)

FRAME_RATE = 22050 / 256  # 86.1328125


def contiguous(durations_seconds: list[float], labels: list[str] | None = None) -> list[Interval]:
    """Build a contiguous interval list from a list of durations."""
    labels = labels or [f"p{i}" for i in range(len(durations_seconds))]
    intervals, cursor = [], 0.0
    for duration, label in zip(durations_seconds, labels, strict=True):
        intervals.append(Interval(cursor, cursor + duration, label))
        cursor += duration
    return intervals


def test_durations_sum_to_frame_count_exactly():
    intervals = contiguous([0.083, 0.121, 0.044, 0.210, 0.061])
    n_frames = round(intervals[-1].end * FRAME_RATE)

    durations = intervals_to_durations(intervals, FRAME_RATE, n_frames)

    assert sum(durations) == n_frames
    assert len(durations) == len(intervals)


def test_boundary_rounding_does_not_accumulate_error():
    """The invariant this whole module exists to protect.

    Sixty phones each lasting slightly over half a frame. Rounding every phone's
    duration independently rounds each one up, and the error compounds in one
    direction until the utterance is dramatically too long. Rounding shared
    boundaries cannot drift, because each boundary is used twice -- as the end of
    one phone and the start of the next.
    """
    n_phones = 60
    phone_seconds = 0.6 / FRAME_RATE  # 0.6 of a frame each
    intervals = contiguous([phone_seconds] * n_phones)

    true_total = round(n_phones * phone_seconds * FRAME_RATE)  # 36 frames
    naive_total = sum(round(phone_seconds * FRAME_RATE) for _ in range(n_phones))

    durations = intervals_to_durations(intervals, FRAME_RATE, minimum=0)

    assert naive_total != true_total, "test is vacuous unless naive rounding actually drifts"
    assert naive_total == n_phones  # every phone rounded up to 1
    assert sum(durations) == true_total


def test_no_phoneme_gets_zero_frames():
    """A zero-duration phoneme vanishes from the length regulator's output."""
    tiny = 0.2 / FRAME_RATE
    intervals = contiguous([tiny, tiny, 0.5, tiny])

    durations = intervals_to_durations(intervals, FRAME_RATE)

    assert min(durations) >= 1
    assert sum(durations) == round(intervals[-1].end * FRAME_RATE)


def test_minimum_enforcement_preserves_total():
    assert sum(enforce_minimum_duration([0, 0, 10, 3])) == 13
    assert enforce_minimum_duration([0, 0, 10, 3]) == [1, 1, 8, 3]


def test_minimum_enforcement_rejects_impossible_demand():
    with pytest.raises(AlignmentError, match="cannot give every"):
        enforce_minimum_duration([0, 0, 0, 1])


def test_alignment_disagreeing_with_audio_raises():
    intervals = contiguous([0.5, 0.5])
    honest = round(intervals[-1].end * FRAME_RATE)

    intervals_to_durations(intervals, FRAME_RATE, honest + 2)  # within tolerance
    with pytest.raises(AlignmentError, match="off by"):
        intervals_to_durations(intervals, FRAME_RATE, honest + 40)


def test_overlapping_intervals_raise():
    bad = [Interval(0.0, 0.5, "a"), Interval(0.3, 0.8, "b")]
    with pytest.raises(AlignmentError, match="overlap"):
        intervals_to_durations(bad, FRAME_RATE)


def test_silence_labels_are_folded(tmp_path):
    intervals = contiguous([0.1, 0.2, 0.1], labels=["sp", "AA1", ""])
    labels, durations = alignment_to_targets(intervals, FRAME_RATE)
    assert labels == ["sil", "AA", "sil"]
    assert len(durations) == 3


def test_stress_is_stripped_from_the_aligner_output():
    """MFA works in the stressed inventory; the model's table is unstressed."""
    intervals = contiguous([0.1, 0.1, 0.1], labels=["B", "IH1", "N"])
    labels, _ = alignment_to_targets(intervals, FRAME_RATE)
    assert labels == ["B", "IH", "N"]


def test_spn_raises_instead_of_passing_as_silence():
    """A dictionary whose phones the acoustic model does not recognise makes MFA
    mark every word out-of-vocabulary and emit ``spn``. Folded into silence that
    yields TextGrids which parse and durations which sum, over an alignment with
    no phonetic content -- invisible until the model will not learn.
    """
    intervals = contiguous([0.1, 0.2, 0.1], labels=["sil", "spn", "sil"])
    with pytest.raises(AlignmentError, match="out-of-vocabulary"):
        normalise_labels(intervals)

    with pytest.raises(AlignmentError, match="stress digits"):
        alignment_to_targets(intervals, FRAME_RATE)


def test_parse_grid_align(tmp_path):
    path = tmp_path / "bbaf2n.align"
    path.write_text("0 14500 sil\n14500 24500 bin\n24500 74500 sil\n")

    intervals = parse_grid_align(path)

    assert [iv.label for iv in intervals] == ["sil", "bin", "sil"]
    assert math.isclose(intervals[0].end, 0.58)
    assert math.isclose(intervals[-1].end, 2.98)


def test_speech_bounds_finds_the_trimmed_region():
    """GRID's wav is trimmed to the speech region; the .align file spans the
    whole video. These bounds are how the two are put back on one clock."""
    intervals = [
        Interval(0.00, 0.95, "sil"),
        Interval(0.95, 1.18, "bin"),
        Interval(1.18, 2.12, "blue"),
        Interval(2.12, 2.98, "sil"),
    ]
    start, end = speech_bounds(intervals)
    assert (start, end) == (0.95, 2.12)


def test_speech_bounds_rejects_all_silence():
    with pytest.raises(AlignmentError, match="no speech"):
        speech_bounds([Interval(0.0, 3.0, "sil")])


def test_parse_textgrid(tmp_path):
    path = tmp_path / "bbaf2n.TextGrid"
    path.write_text(
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "item [1]:\n"
        '    name = "words"\n'
        "    intervals [1]:\n"
        "        xmin = 0.0\n        xmax = 0.5\n"
        '        text = "bin"\n'
        "item [2]:\n"
        '    name = "phones"\n'
        "    intervals [1]:\n"
        "        xmin = 0.0\n        xmax = 0.2\n"
        '        text = "B"\n'
        "    intervals [2]:\n"
        "        xmin = 0.2\n        xmax = 0.5\n"
        '        text = "IH"\n'
    )

    phones = parse_textgrid(path, tier="phones")
    assert [iv.label for iv in phones] == ["B", "IH"]
    assert parse_textgrid(path, tier="words")[0].label == "bin"

    with pytest.raises(AlignmentError, match="no tier"):
        parse_textgrid(path, tier="syllables")
