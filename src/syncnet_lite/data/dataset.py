"""Dataset and batching.

Manifests are JSON Lines, one utterance per record::

    {"id": "spk01_0042",
     "phoneme_ids": [1, 23, 47, ...],
     "durations": [4, 7, 11, ...],
     "mel": "mels/spk01_0042.npy",
     "face": "faces/spk01_0042.npy"}

``sum(durations)`` must equal the frame count of both the mel and the face array.
:func:`validate_record` enforces that, and it is worth running over the whole
manifest before the first training job rather than discovering a stale file at
step 40,000.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..config import DataConfig


@dataclass
class Utterance:
    id: str
    phoneme_ids: Tensor
    durations: Tensor
    mel: Tensor
    face: Tensor


class SyncNetDataset(Dataset):
    """Reads a manifest and memory-maps the feature arrays."""

    def __init__(self, manifest: str | Path, config: DataConfig, validate: bool = True) -> None:
        self.root = Path(config.root)
        self.config = config
        self.records = [
            json.loads(line) for line in Path(manifest).read_text().splitlines() if line
        ]

        if validate:
            self.records = [r for r in self.records if self._keep(r)]

    def _keep(self, record: dict) -> bool:
        return sum(record["durations"]) <= self.config.max_frames

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Utterance:
        record = self.records[index]
        mel = np.load(self.root / record["mel"], mmap_mode="r")
        face = np.load(self.root / record["face"], mmap_mode="r")

        return Utterance(
            id=record["id"],
            phoneme_ids=torch.tensor(record["phoneme_ids"], dtype=torch.long),
            durations=torch.tensor(record["durations"], dtype=torch.long),
            # np.array, not asarray: the mmap is read-only, and torch warns
            # (loudly, once per worker) about wrapping a non-writable buffer.
            mel=torch.from_numpy(np.array(mel, dtype=np.float32)),
            face=torch.from_numpy(np.array(face, dtype=np.float32)),
        )


def validate_record(record: dict, root: Path) -> list[str]:
    """Return a list of problems with a manifest record; empty means healthy."""
    problems: list[str] = []

    if len(record["phoneme_ids"]) != len(record["durations"]):
        problems.append("phoneme_ids and durations have different lengths")

    total = sum(record["durations"])
    for key in ("mel", "face"):
        path = root / record[key]
        if not path.exists():
            problems.append(f"missing {key} file: {path}")
            continue
        frames = np.load(path, mmap_mode="r").shape[0]
        if frames != total:
            problems.append(f"{key} has {frames} frames, durations sum to {total}")

    return problems


def collate(batch: list[Utterance], pad_id: int = 0) -> dict[str, Tensor]:
    """Pad a list of utterances into batched tensors.

    Returns keys: ``phonemes``, ``durations``, ``mel``, ``face``,
    ``phoneme_padding_mask``, ``frame_lengths``.
    """
    max_phonemes = max(len(u.phoneme_ids) for u in batch)
    max_frames = max(u.mel.size(0) for u in batch)
    n_mels = batch[0].mel.size(1)
    n_blendshapes = batch[0].face.size(1)

    phonemes = torch.full((len(batch), max_phonemes), pad_id, dtype=torch.long)
    durations = torch.zeros((len(batch), max_phonemes), dtype=torch.long)
    mel = torch.zeros((len(batch), max_frames, n_mels))
    face = torch.zeros((len(batch), max_frames, n_blendshapes))
    frame_lengths = torch.zeros(len(batch), dtype=torch.long)

    for i, utterance in enumerate(batch):
        n_phonemes = len(utterance.phoneme_ids)
        n_frames = utterance.mel.size(0)

        phonemes[i, :n_phonemes] = utterance.phoneme_ids
        durations[i, :n_phonemes] = utterance.durations
        mel[i, :n_frames] = utterance.mel
        face[i, :n_frames] = utterance.face
        frame_lengths[i] = n_frames

    return {
        "phonemes": phonemes,
        "durations": durations,
        "mel": mel,
        "face": face,
        "phoneme_padding_mask": phonemes.eq(pad_id),
        "frame_lengths": frame_lengths,
    }
