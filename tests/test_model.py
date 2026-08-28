"""Shape and gradient tests on synthetic data.

These run without any dataset. They are the fastest way to confirm a refactor has
not broken the plumbing, and they should stay fast enough to run on every commit.
"""

from __future__ import annotations

import pytest
import torch

from syncnet_lite.config import Config, ModelConfig
from syncnet_lite.losses import compute_loss, sync_loss
from syncnet_lite.models import SyncNetLite
from syncnet_lite.models.variance import LengthRegulator, durations_from_log


@pytest.fixture
def config() -> Config:
    cfg = Config()
    cfg.model = ModelConfig(
        d_model=32,
        n_heads=2,
        d_ff=64,
        encoder_layers=1,
        audio_decoder_layers=1,
        face_decoder_layers=1,
        max_frames=200,
    )
    return cfg


@pytest.fixture
def batch(config: Config):
    torch.manual_seed(0)
    batch_size, n_phonemes = 3, 7

    phonemes = torch.randint(1, config.text.vocab_size, (batch_size, n_phonemes))
    phonemes[2, 5:] = config.text.pad_id  # a shorter utterance in the batch

    durations = torch.randint(1, 5, (batch_size, n_phonemes))
    durations[phonemes.eq(config.text.pad_id)] = 0

    total = int(durations.sum(dim=1).max())
    mel = torch.randn(batch_size, total, config.audio.n_mels)
    face = torch.rand(batch_size, total, config.face.n_blendshapes)
    return phonemes, durations, mel, face


def test_forward_shapes(config, batch):
    phonemes, durations, mel, face = batch
    model = SyncNetLite(config)
    output = model(phonemes, durations=durations)

    expected_frames = int(durations.sum(dim=1).max())
    assert output.mel.shape == (phonemes.size(0), expected_frames, config.audio.n_mels)
    assert output.face.shape == (phonemes.size(0), expected_frames, config.face.n_blendshapes)
    assert output.log_durations.shape == phonemes.shape


def test_audio_and_face_share_time_axis(config, batch):
    """The invariant the whole design rests on."""
    phonemes, durations, _, _ = batch
    output = SyncNetLite(config)(phonemes, durations=durations)
    assert output.mel.size(1) == output.face.size(1)


def test_blendshapes_in_valid_range(config, batch):
    phonemes, durations, _, _ = batch
    output = SyncNetLite(config)(phonemes, durations=durations)
    assert output.face.min() >= 0.0
    assert output.face.max() <= 1.0


def test_backward_reaches_all_parameters(config, batch):
    phonemes, durations, mel, face = batch
    config.loss.sync = 0.1
    model = SyncNetLite(config)

    output = model(phonemes, durations=durations)
    loss = compute_loss(
        output=output,
        mel_target=mel,
        face_target=face,
        duration_target=durations,
        phoneme_padding_mask=phonemes.eq(config.text.pad_id),
        weights=config.loss,
    )
    loss.total.backward()

    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"no gradient reached: {missing}"


def test_inference_without_durations(config, batch):
    phonemes, _, _, _ = batch
    model = SyncNetLite(config)
    output = model.synthesize(phonemes)
    assert output.mel.size(1) == output.face.size(1)
    assert output.frame_lengths.min() > 0


def test_duration_scale_stretches_both_streams(config, batch):
    phonemes, _, _, _ = batch
    model = SyncNetLite(config)

    normal = model.synthesize(phonemes, duration_scale=1.0)
    slow = model.synthesize(phonemes, duration_scale=2.0)

    assert slow.mel.size(1) > normal.mel.size(1)
    assert slow.mel.size(1) == slow.face.size(1)


def test_length_regulator_expands_correctly():
    regulator = LengthRegulator(max_frames=100)
    encoded = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    durations = torch.tensor([[2, 1, 3]])

    expanded, lengths = regulator(encoded, durations)
    assert expanded.shape == (1, 6, 2)
    assert lengths.tolist() == [6]
    assert torch.equal(expanded[0, 0], expanded[0, 1])  # first phoneme held for 2 frames


def test_length_regulator_rejects_runaway_durations():
    regulator = LengthRegulator(max_frames=10)
    with pytest.raises(ValueError, match="diverged"):
        regulator(torch.randn(1, 2, 4), torch.tensor([[50, 50]]))


def test_durations_never_drop_a_phoneme():
    log_durations = torch.tensor([[-10.0, 0.0, 5.0]])
    assert durations_from_log(log_durations).min() >= 1


def test_sync_loss_rewards_correlated_signals():
    jaw = Config().face.jaw_open_index
    channels = Config().face.n_blendshapes
    frames = 60
    t = torch.linspace(0, 6.28, frames)
    envelope = torch.sin(t)

    mel = envelope.reshape(1, frames, 1).repeat(1, 1, 80)
    aligned = torch.zeros(1, frames, channels)
    aligned[..., jaw] = envelope
    shifted = torch.zeros(1, frames, channels)
    shifted[..., jaw] = torch.sin(t + 1.57)  # quarter-cycle out of phase

    mask = torch.zeros(1, frames, dtype=torch.bool)
    assert sync_loss(mel, aligned, mask, jaw) < sync_loss(mel, shifted, mask, jaw)


def test_sync_loss_is_blind_to_the_wrong_channel():
    """Why ``face.jaw_open_index`` has to be verified against real data.

    Point the sync term at a channel the mouth does not drive and it does not
    fail -- it returns a perfectly finite loss computed against silence. There is
    no error to catch downstream, which is exactly what makes a wrong index
    expensive: the run completes and the animation is subtly wrong.
    """
    jaw = Config().face.jaw_open_index
    channels = Config().face.n_blendshapes
    frames = 60
    envelope = torch.sin(torch.linspace(0, 6.28, frames))

    mel = envelope.reshape(1, frames, 1).repeat(1, 1, 80)
    face = torch.zeros(1, frames, channels)
    face[..., jaw] = envelope
    mask = torch.zeros(1, frames, dtype=torch.bool)

    wrong = (jaw + 1) % channels
    assert torch.isfinite(sync_loss(mel, face, mask, wrong))
    assert sync_loss(mel, face, mask, jaw) < sync_loss(mel, face, mask, wrong)
