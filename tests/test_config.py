"""Configuration loading and the frame-rate invariant."""

from __future__ import annotations

import pytest

from syncnet_lite.config import AudioConfig, Config, load_config


def test_frame_rate_derives_from_hop_length():
    rate = AudioConfig(sample_rate=22050, hop_length=256).frame_rate
    assert rate == pytest.approx(86.13, abs=0.01)
    assert AudioConfig(sample_rate=16000, hop_length=200).frame_rate == 80.0


def test_grid_config_loads():
    config = load_config("configs/grid.yaml")
    assert isinstance(config, Config)
    assert config.audio.n_mels == 80
    assert config.face.n_blendshapes == 51
    assert config.face.source_fps == 25.0


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("audio:\n  hop_lenght: 256\n")  # typo
    with pytest.raises(ValueError, match="hop_lenght"):
        load_config(path)


def test_unknown_section_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("optimiser:\n  lr: 0.1\n")
    with pytest.raises(ValueError, match="optimiser"):
        load_config(path)
