"""Configuration objects for SyncNet-Lite.

Everything the model needs is expressed as nested dataclasses so that configs are
type-checked at construction time rather than being loose dictionaries. YAML files
in ``configs/`` are loaded into these via :func:`load_config`.

THE ONE INVARIANT WORTH PROTECTING
----------------------------------
Audio frames and face frames share a single time base. The mel hop length defines
it: ``frame_rate = sample_rate / hop_length``. Face capture arrives at 30 or 60 fps
and is resampled to that rate during preprocessing, so index ``t`` in the mel tensor
and index ``t`` in the blendshape tensor refer to the same instant. Lip sync then
falls out of the architecture instead of being repaired afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0

    @property
    def frame_rate(self) -> float:
        """Frames per second of the shared time base (~86.13 Hz by default)."""
        return self.sample_rate / self.hop_length


@dataclass
class FaceConfig:
    n_blendshapes: int = 52
    """ARKit-style coefficients. Swap for 3DMM expression params if you prefer."""

    source_fps: float = 60.0
    """Native capture rate, resampled to ``AudioConfig.frame_rate`` at preprocess time."""

    clamp: tuple[float, float] = (0.0, 1.0)


@dataclass
class TextConfig:
    vocab_size: int = 192
    """Must be >= ``len(data.text.SYMBOLS)``, which is 167 for stressed ARPAbet.
    Left as a round number with headroom so adding symbols does not invalidate
    existing checkpoints' embedding shapes."""

    pad_id: int = 0
    use_phonemes: bool = True
    language: str = "en-us"


@dataclass
class ModelConfig:
    d_model: int = 256
    n_heads: int = 2
    d_ff: int = 1024
    dropout: float = 0.1

    encoder_layers: int = 4
    audio_decoder_layers: int = 4
    face_decoder_layers: int = 2

    duration_predictor_kernel: int = 3
    duration_predictor_layers: int = 2

    max_frames: int = 2000
    """Guard rail for the length regulator; prevents a runaway duration prediction
    from allocating a tensor that eats the machine."""


@dataclass
class LossConfig:
    mel: float = 1.0
    face: float = 1.0
    duration: float = 0.1
    sync: float = 0.05
    """Cross-modal term. Start at 0.0, get both heads converging, then turn it on --
    it is a refinement signal, not a substitute for reconstruction."""


@dataclass
class TrainConfig:
    batch_size: int = 16
    learning_rate: float = 1e-3
    warmup_steps: int = 4000
    max_steps: int = 200_000
    grad_clip: float = 1.0
    log_every: int = 100
    checkpoint_every: int = 5000
    seed: int = 1234
    num_workers: int = 4
    device: str = "cuda"


@dataclass
class DataConfig:
    root: str = "data/processed"
    train_manifest: str = "data/processed/train.jsonl"
    val_manifest: str = "data/processed/val.jsonl"
    max_frames: int = 1000
    """Utterances longer than this are dropped rather than truncated -- a clipped
    utterance teaches the duration predictor to lie."""


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    text: TextConfig = field(default_factory=TextConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    """Build a :class:`Config` from a YAML file. Unknown keys raise immediately."""
    with open(path) as handle:
        raw = yaml.safe_load(handle) or {}

    sections = {
        "audio": AudioConfig,
        "face": FaceConfig,
        "text": TextConfig,
        "model": ModelConfig,
        "loss": LossConfig,
        "train": TrainConfig,
        "data": DataConfig,
    }

    kwargs: dict[str, Any] = {}
    for name, cls in sections.items():
        payload = raw.pop(name, {}) or {}
        unknown = set(payload) - {f.name for f in cls.__dataclass_fields__.values()}
        if unknown:
            raise ValueError(f"unknown keys in config section '{name}': {sorted(unknown)}")
        kwargs[name] = cls(**payload)

    if raw:
        raise ValueError(f"unknown top-level config sections: {sorted(raw)}")

    return Config(**kwargs)
