"""Configuration objects for SyncNet-Lite.

Everything the model needs is expressed as nested dataclasses so that configs are
type-checked at construction time rather than being loose dictionaries. YAML files
in ``configs/`` are loaded into these via :func:`load_config`.

THE ONE INVARIANT WORTH PROTECTING
----------------------------------
Audio frames and face frames share a single time base. The mel hop length defines
it: ``frame_rate = sample_rate / hop_length``. Face capture arrives at its own rate
(25 fps for GRID) and is resampled during preprocessing, so index ``t`` in the mel
and index ``t`` in the blendshape tensor refer to the same instant. Lip sync then
falls out of the architecture instead of being repaired afterwards.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    n_blendshapes: int = 51
    """Coefficients per frame.

    51, not 52: MediaPipe's category list opens with ``_neutral``, which is a
    residual score rather than a blendshape, and ``data.face`` drops it. A true
    ARKit capture (Live Link Face) gives 52 with no neutral -- set this to 52 if
    you switch sources."""

    source_fps: float = 25.0
    """Native capture rate, resampled to ``AudioConfig.frame_rate`` at preprocess
    time. GRID video is 25 fps."""

    clamp: tuple[float, float] = (0.0, 1.0)

    jaw_open_index: int = 24
    """Channel index of ``jawOpen``, used by the sync loss.

    24 is where it lands in MediaPipe's ordering *after* ``_neutral`` is dropped.
    VERIFY IT against your first extracted array rather than trusting this
    default -- ``data.face.find_channel`` will do it by name. A wrong index here
    does not raise; it silently trains the sync term against an eyelid."""


@dataclass
class TextConfig:
    vocab_size: int = 64
    """Must be >= ``len(data.text.SYMBOLS)``. A little headroom so adding a
    symbol does not invalidate an existing checkpoint's embedding shape."""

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

    heads: tuple[str, ...] = ("audio", "face")
    """Which output heads to build. This field is what makes the four-system
    comparison a matter of configuration rather than four codebases:

    ==================  ====================  ==================================
    ``heads``           System                What it isolates
    ==================  ====================  ==================================
    ``[audio, face]``   **M**, joint          the proposal
    ``[face]``          **B1**, single-task   M vs B1 = the multitask effect
    ``[audio]``         **B2** stage 1 (TTS)  feeds the cascade's face stage
    ==================  ====================  ==================================

    B1 is therefore M with one head removed and *nothing else changed* -- same
    encoder, same duration predictor, same length regulator, same teacher-forced
    durations. Any gap between them is attributable to the auxiliary objective
    and to nothing else, which is the whole point of the control."""

    def __post_init__(self) -> None:
        self.heads = tuple(self.heads)
        unknown = set(self.heads) - {"audio", "face"}
        if unknown:
            raise ValueError(f"unknown model.heads: {sorted(unknown)}; valid are 'audio', 'face'")
        if not self.heads:
            raise ValueError("model.heads is empty -- the model would have no outputs")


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
    num_workers: int = 0

    grad_cosine_every: int = 0
    """Log the cosine similarity between the two task gradients on the shared
    encoder every N steps; 0 disables it. This is the mechanistic evidence for
    the hypothesis, and it can only be measured *during* training -- leaving it
    off means re-running to recover it. It costs two extra backward passes, so
    sample it rather than measuring every step."""

    keep_step_checkpoints: bool = False
    """Also keep a checkpoint at every eval. ``best.pt`` and ``last.pt`` are
    always written; the numbered ones are ~150 MB each and 9 runs of them is
    18 GB for something you will not read."""

    device: str = "auto"
    """``auto`` resolves to cuda, then mps, then cpu -- see
    :func:`resolve_device`. Name a device explicitly to override, in which case
    it is used as given and will raise if unavailable rather than silently
    falling back to something forty times slower."""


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


def resolve_device(requested: str = "auto") -> str:
    """Pick a torch device, preferring accelerators in descending capability.

    ``auto`` tries cuda, then Apple Silicon's ``mps``, then cpu. Anything else is
    honoured as written and validated, because a config that asks for a GPU and
    silently trains on CPU is a bug that costs days before anyone notices -- the
    run does not fail, it just never finishes.
    """
    import torch

    if requested != "auto":
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("config asked for cuda, but no CUDA device is available")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("config asked for mps, but no MPS device is available")
        return requested

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
