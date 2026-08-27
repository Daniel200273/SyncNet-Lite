"""Tests for the data path that do not need real audio or video."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from syncnet_lite.config import AudioConfig, Config, FaceConfig
from syncnet_lite.data.dataset import Utterance, collate
from syncnet_lite.data.face import clamp_to_valid_range, resample_to_frame_rate, smooth
from syncnet_lite.data.text import PAD_ID, SYMBOLS, VOCAB_SIZE, phonemes_to_ids


def test_pad_is_index_zero():
    """The model's padding logic assumes this."""
    assert PAD_ID == 0
    assert SYMBOLS[0] == "<pad>"


def test_unknown_phonemes_map_to_unk():
    ids = phonemes_to_ids(["AA1", "NOT_A_PHONEME"], add_boundaries=False)
    assert ids[1] == SYMBOLS.index("<unk>")


def test_vocab_fits_configured_size():
    """The embedding table must be at least as large as the symbol inventory."""
    assert VOCAB_SIZE <= Config().text.vocab_size, "bump text.vocab_size in the configs"


def test_face_resampling_hits_target_frame_count():
    audio = AudioConfig()
    source = np.random.rand(60, 52).astype(np.float32)  # 1 second at 60 fps
    target_frames = int(round(audio.frame_rate))

    resampled = resample_to_frame_rate(source, 60.0, audio, target_frames)
    assert resampled.shape == (target_frames, 52)


def test_face_resampling_preserves_endpoints():
    audio = AudioConfig()
    source = np.linspace(0, 1, 60, dtype=np.float32).reshape(60, 1)
    resampled = resample_to_frame_rate(source, 60.0, audio, 86)

    assert resampled[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert resampled[-1, 0] == pytest.approx(1.0, abs=0.05)


def test_clamp_respects_rig_range():
    clamped = clamp_to_valid_range(np.array([[-0.5, 1.7]], dtype=np.float32), FaceConfig())
    assert clamped.min() >= 0.0 and clamped.max() <= 1.0


def test_smoothing_keeps_length():
    curves = np.random.rand(40, 52).astype(np.float32)
    assert smooth(curves, window=5).shape == curves.shape


def test_collate_pads_to_batch_maximum():
    def make(n_phonemes: int, n_frames: int) -> Utterance:
        return Utterance(
            id=f"u{n_phonemes}",
            phoneme_ids=torch.randint(1, 50, (n_phonemes,)),
            durations=torch.ones(n_phonemes, dtype=torch.long),
            mel=torch.randn(n_frames, 80),
            face=torch.rand(n_frames, 52),
        )

    batch = collate([make(5, 20), make(8, 35)])

    assert batch["phonemes"].shape == (2, 8)
    assert batch["mel"].shape == (2, 35, 80)
    assert batch["face"].shape == (2, 35, 52)
    assert batch["frame_lengths"].tolist() == [20, 35]
    assert batch["phoneme_padding_mask"][0, 5:].all()
