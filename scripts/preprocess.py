#!/usr/bin/env python3
"""Build the training manifests from raw audio, video and transcripts.

    raw/
      wavs/spk01_0042.wav
      faces/spk01_0042.json      (or extracted from video)
      transcripts.csv

    ->

    processed/
      mels/spk01_0042.npy        (T, 80)
      faces/spk01_0042.npy       (T, 52)   <- same T
      train.jsonl / val.jsonl

The single hard requirement is that every utterance's mel and face arrays have
identical frame counts, and that those counts equal ``sum(durations)``. The step
that most often breaks this is forced alignment silently disagreeing with the
audio length; :func:`reconcile_lengths` handles the off-by-a-frame cases and
rejects anything worse.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from syncnet_lite.config import Config, load_config
from syncnet_lite.data import audio as audio_utils
from syncnet_lite.data import face as face_utils
from syncnet_lite.data import text as text_utils


def forced_align(wav_path: Path, phonemes: list[str], config: Config) -> list[int]:
    """Frame counts per phoneme.

    TODO: implement. Realistic options:
      - Montreal Forced Aligner, run offline; best quality, separate install, and
        it produces TextGrids you parse here.
      - ``torchaudio`` forced alignment API; stays in-process, CTC-based, coarser.
      - Attention-derived durations from a pretrained autoregressive TTS model.

    Whatever you use must emit the *same phoneme inventory* as ``data/text.py``.
    Returned durations must sum to the utterance's mel frame count -- pass the
    result through :func:`reconcile_lengths` before writing it out.
    """
    raise NotImplementedError("wire up a forced aligner; see docstring")


def reconcile_lengths(durations: list[int], target_frames: int, tolerance: int = 3) -> list[int]:
    """Nudge durations so they sum to exactly ``target_frames``.

    Small discrepancies are absorbed by adjusting the longest phoneme, which is
    almost always a vowel or a silence and is the least perceptually sensitive place
    to add or remove a frame. Anything beyond ``tolerance`` frames signals a real
    alignment failure, and the utterance is better dropped than patched.
    """
    total = sum(durations)
    delta = target_frames - total

    if delta == 0:
        return durations
    if abs(delta) > tolerance:
        raise ValueError(f"alignment off by {delta} frames (tolerance {tolerance})")

    adjusted = list(durations)
    index = max(range(len(adjusted)), key=lambda i: adjusted[i])
    adjusted[index] = max(1, adjusted[index] + delta)
    return adjusted


def process_utterance(
    utterance_id: str,
    wav_path: Path,
    face_path: Path,
    transcript: str,
    config: Config,
    output_root: Path,
) -> dict:
    """Process one utterance end to end and return its manifest record."""
    normalised = text_utils.normalise(transcript)
    phonemes = text_utils.text_to_phonemes(normalised)
    phoneme_ids = text_utils.phonemes_to_ids(phonemes)

    wav = audio_utils.load_wav(str(wav_path), config.audio.sample_rate)
    mel = audio_utils.wav_to_mel(wav, config.audio)
    n_frames = mel.shape[0]

    blendshapes = face_utils.load_blendshapes(str(face_path))
    blendshapes = face_utils.resample_to_frame_rate(
        blendshapes, config.face.source_fps, config.audio, n_frames
    )
    blendshapes = face_utils.clamp_to_valid_range(blendshapes, config.face)

    durations = forced_align(wav_path, phonemes, config)
    # BOS/EOS were prepended to the ids, so pad the duration list to match.
    durations = [0, *durations, 0]
    durations = reconcile_lengths(durations, n_frames)

    (output_root / "mels").mkdir(parents=True, exist_ok=True)
    (output_root / "faces").mkdir(parents=True, exist_ok=True)
    np.save(output_root / "mels" / f"{utterance_id}.npy", mel.astype(np.float32))
    np.save(output_root / "faces" / f"{utterance_id}.npy", blendshapes)

    return {
        "id": utterance_id,
        "phoneme_ids": phoneme_ids,
        "durations": durations,
        "mel": f"mels/{utterance_id}.npy",
        "face": f"faces/{utterance_id}.npy",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--raw", default="data/raw", help="directory of raw inputs")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--val-fraction", type=float, default=0.02)
    args = parser.parse_args()

    config = load_config(args.config)
    raw_root = Path(args.raw)
    output_root = Path(args.out)

    # TODO: replace with your corpus's index format.
    raise NotImplementedError(
        f"iterate utterances in {raw_root}, call process_utterance, "
        f"then write train/val jsonl into {output_root} "
        f"(val fraction {args.val_fraction}, split by speaker if you have more than one)"
    )


if __name__ == "__main__":
    main()
