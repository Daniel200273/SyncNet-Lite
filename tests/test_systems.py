"""The four-system comparison, as far as it is expressible in code.

B1 and B2's TTS stage are M with one head removed and nothing else changed. That
is what makes the comparison interpretable, and it is worth a test: if the
configs ever drift so that B1 differs from M in some *second* way, the M vs B1
contrast stops isolating the multitask effect and the headline result becomes
unattributable.
"""

from __future__ import annotations

import pytest
import torch

from syncnet_lite.config import Config, LossConfig, load_config
from syncnet_lite.losses import compute_loss
from syncnet_lite.models import SyncNetLite


def tiny_config(heads: tuple[str, ...]) -> Config:
    config = Config()
    config.model.heads = heads
    config.model.d_model = 32
    config.model.d_ff = 64
    config.model.encoder_layers = 1
    config.model.audio_decoder_layers = 1
    config.model.face_decoder_layers = 1
    return config


def batch(config: Config, batch_size: int = 2, n_phonemes: int = 5):
    phonemes = torch.randint(1, 40, (batch_size, n_phonemes))
    durations = torch.randint(1, 4, (batch_size, n_phonemes))
    frames = int(durations.sum(dim=1).max())
    return {
        "phonemes": phonemes,
        "durations": durations,
        "mel": torch.randn(batch_size, frames, config.audio.n_mels),
        "face": torch.rand(batch_size, frames, config.face.n_blendshapes),
        "phoneme_padding_mask": torch.zeros(batch_size, n_phonemes, dtype=torch.bool),
    }


@pytest.mark.parametrize(
    ("heads", "has_mel", "has_face"),
    [
        (("audio", "face"), True, True),  # M
        (("face",), False, True),  # B1
        (("audio",), True, False),  # B2 stage 1
    ],
)
def test_each_system_builds_only_the_heads_it_declares(heads, has_mel, has_face):
    config = tiny_config(heads)
    model = SyncNetLite(config)
    data = batch(config)

    output = model(data["phonemes"], durations=data["durations"])

    assert (output.mel is not None) is has_mel
    assert (output.face is not None) is has_face
    assert (model.audio_head is not None) is has_mel
    assert (model.face_head is not None) is has_face


@pytest.mark.parametrize("heads", [("audio", "face"), ("face",), ("audio",)])
def test_every_system_trains_through_the_same_loss(heads):
    config = tiny_config(heads)
    model = SyncNetLite(config)
    data = batch(config)

    output = model(data["phonemes"], durations=data["durations"])
    breakdown = compute_loss(
        output=output,
        mel_target=data["mel"],
        face_target=data["face"],
        duration_target=data["durations"],
        phoneme_padding_mask=data["phoneme_padding_mask"],
        weights=LossConfig(mel=1.0, face=1.0, duration=0.1, sync=0.0),
        jaw_open_index=config.face.jaw_open_index,
    )
    breakdown.total.backward()

    assert torch.isfinite(breakdown.total)
    # The shared encoder must receive gradient in every configuration -- that is
    # the pathway the whole hypothesis is about.
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())


def test_b1_differs_from_m_only_in_its_heads():
    """The control's validity, asserted.

    Anything else that diverges between these two configs confounds M vs B1.
    """
    m = load_config("configs/grid.yaml")
    b1 = load_config("configs/grid_b1.yaml")

    assert m.model.heads == ("audio", "face")
    assert b1.model.heads == ("face",)

    m_model, b1_model = vars(m.model).copy(), vars(b1.model).copy()
    m_model.pop("heads"), b1_model.pop("heads")
    assert m_model == b1_model, "B1's model config must match M's apart from `heads`"

    assert vars(m.audio) == vars(b1.audio)
    assert vars(m.face) == vars(b1.face)
    assert vars(m.text) == vars(b1.text)
    assert vars(m.train) == vars(b1.train)


def test_face_only_system_has_no_audio_parameters():
    """B1 should not be quietly paying for a head it never uses."""
    m = SyncNetLite(tiny_config(("audio", "face")))
    b1 = SyncNetLite(tiny_config(("face",)))

    total = lambda model: sum(p.numel() for p in model.parameters())  # noqa: E731
    assert total(b1) < total(m)

    face_head_params = sum(p.numel() for p in m.face_head.parameters())
    assert sum(p.numel() for p in b1.face_head.parameters()) == face_head_params


def test_sync_loss_is_inert_without_both_heads():
    """The sync term couples the heads; with one head it has nothing to couple."""
    config = tiny_config(("face",))
    model = SyncNetLite(config)
    data = batch(config)

    output = model(data["phonemes"], durations=data["durations"])
    breakdown = compute_loss(
        output=output,
        mel_target=data["mel"],
        face_target=data["face"],
        duration_target=data["durations"],
        phoneme_padding_mask=data["phoneme_padding_mask"],
        weights=LossConfig(mel=1.0, face=1.0, duration=0.1, sync=0.05),
        jaw_open_index=config.face.jaw_open_index,
    )

    assert float(breakdown.sync) == 0.0
    assert torch.isfinite(breakdown.total)
