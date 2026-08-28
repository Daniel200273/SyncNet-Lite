#!/usr/bin/env python3
"""Turn a raw GRID download into training manifests.

Expected input layout (the standard GRID release, one directory per speaker)::

    raw/
      audio/s1/bbaf2n.wav          25 kHz, 3 seconds
      video/s1/bbaf2n.mpg          25 fps, 75 frames
      align/s1/bbaf2n.align        word level; REQUIRED -- see video_offset_seconds

Output::

    processed/
      mels/s1_bbaf2n.npy           (T, 80)
      faces/s1_bbaf2n.npy          (T, 51)   <- same T
      train.jsonl / val.jsonl

The prompt is not read from a transcript file: GRID encodes it in the filename,
so ``bbaf2n`` *is* "bin blue at f two now" (``grid.utterance_id_to_prompt``).

TWO STAGES, because forced alignment happens outside this process:

    1. ``preprocess.py mfa-corpus``   build the wav/.lab tree MFA wants
       ... run MFA ...
    2. ``preprocess.py build``        mels, faces, durations, manifests

Stage 2 needs stage 1's TextGrids. Run ``scripts/validate_manifest.py`` after,
before starting any long training job -- discovering a stale array at step
40,000 is a bad way to spend a week.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from syncnet_lite.config import Config, load_config
from syncnet_lite.data import alignment as align_utils
from syncnet_lite.data import audio as audio_utils
from syncnet_lite.data import face as face_utils
from syncnet_lite.data import grid
from syncnet_lite.data import text as text_utils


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


# --------------------------------------------------------------------------
# Stage 1: the corpus directory MFA expects
# --------------------------------------------------------------------------


def emit_mfa_corpus(raw_root: Path, out_root: Path, speakers: list[str]) -> int:
    """Write ``<id>.wav`` / ``<id>.lab`` pairs for MFA, one directory per speaker.

    The ``.lab`` holds the six-word prompt decoded from the filename. Audio is
    symlinked rather than copied -- MFA reads it once and a full copy of the
    corpus is a waste of disk.
    """
    written = 0
    for speaker in speakers:
        audio_dir = raw_root / "audio" / speaker
        if not audio_dir.is_dir():
            raise SystemExit(f"no audio directory for speaker {speaker!r}: {audio_dir}")

        target_dir = out_root / speaker
        target_dir.mkdir(parents=True, exist_ok=True)

        for wav_path in sorted(audio_dir.glob("*.wav")):
            try:
                prompt = grid.utterance_id_to_prompt(wav_path.stem)
            except grid.GridGrammarError as error:
                print(f"  skipping {wav_path.name}: {error}")
                continue

            link = target_dir / wav_path.name
            if not link.exists():
                link.symlink_to(wav_path.resolve())
            (target_dir / f"{wav_path.stem}.lab").write_text(prompt + "\n")
            written += 1

    return written


# --------------------------------------------------------------------------
# Stage 2: mels, faces, durations
# --------------------------------------------------------------------------


def video_offset_seconds(align_path: Path) -> float:
    """Where the trimmed wav begins, measured on the video's clock.

    GRID's streams do not share an origin: the video is the full three seconds,
    while the wav is trimmed to the speech region plus a small pad, so audio
    sample 0 lands around a second into the video. The corpus's ``.align`` file
    is the only record of that offset, which is why ``alignments.zip`` is a
    required download.

    Getting it wrong does not raise -- the arrays still match in length, still
    batch, still train, with the face a second out of step with the voice.
    """
    intervals = align_utils.parse_grid_align(align_path)
    start, _ = align_utils.speech_bounds(intervals)
    return max(0.0, start - align_utils.AUDIO_TRIM_PAD)


def process_utterance(
    utterance_id: str,
    wav_path: Path,
    face_path: Path,
    textgrid_path: Path,
    align_path: Path,
    config: Config,
    output_root: Path,
) -> dict:
    """Process one utterance end to end and return its manifest record."""
    wav = audio_utils.load_wav(str(wav_path), config.audio.sample_rate)
    mel = audio_utils.wav_to_mel(wav, config.audio)
    n_frames = mel.shape[0]

    # Durations come from the aligner's phone tier, with boundaries rounded onto
    # the frame grid and differenced -- never per-phone rounding, which drifts.
    intervals = align_utils.parse_textgrid(textgrid_path, tier="phones")
    labels, durations = align_utils.alignment_to_targets(
        intervals, config.audio.frame_rate, n_frames
    )

    # No BOS/EOS: the aligner's own `sil` intervals delimit the utterance and
    # carry real duration, so the symbol sequence and the duration list stay the
    # same length with no zero-duration entries to reconcile.
    phoneme_ids = text_utils.phonemes_to_ids(labels, add_boundaries=False)
    durations = reconcile_lengths(durations, n_frames)

    if len(phoneme_ids) != len(durations):  # pragma: no cover - defensive
        raise ValueError(
            f"{utterance_id}: {len(phoneme_ids)} symbols vs {len(durations)} durations"
        )

    # The video covers the whole 3 s; the mel covers only the trimmed wav. Sample
    # the video starting where the wav actually begins, or the two streams are
    # about a second apart -- see video_offset_seconds.
    blendshapes = face_utils.load_blendshapes(str(face_path))
    blendshapes = face_utils.resample_to_frame_rate(
        blendshapes,
        config.face.source_fps,
        config.audio,
        n_frames,
        source_offset=video_offset_seconds(align_path),
    )
    blendshapes = face_utils.clamp_to_valid_range(blendshapes, config.face)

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


def build(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    raw_root = Path(args.raw)
    aligned_root = Path(args.aligned)
    output_root = Path(args.out)
    output_root.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    skipped: dict[str, int] = {}

    def skip(reason: str, utterance: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1
        if skipped[reason] <= 3:  # a few examples of each, not a wall of text
            print(f"  skip [{reason}] {utterance}")

    for speaker in args.speakers:
        audio_dir = raw_root / "audio" / speaker
        video_dir = raw_root / "video" / speaker
        align_dir = raw_root / "align" / speaker
        if not audio_dir.is_dir():
            raise SystemExit(f"no audio directory for speaker {speaker!r}: {audio_dir}")
        if not align_dir.is_dir():
            raise SystemExit(
                f"no align directory for speaker {speaker!r}: {align_dir}. "
                "GRID's own alignments are required -- they are the only record of "
                "where the trimmed wav sits inside the untrimmed video."
            )

        for wav_path in sorted(audio_dir.glob("*.wav")):
            stem = wav_path.stem
            utterance_id = f"{speaker}_{stem}"

            textgrid_path = aligned_root / speaker / f"{stem}.TextGrid"
            if not textgrid_path.exists():
                skip("no alignment", utterance_id)
                continue

            align_path = align_dir / f"{stem}.align"
            if not align_path.exists():
                skip("no grid align", utterance_id)
                continue

            # Prefer a cached face array: MediaPipe over a thousand videos is by
            # far the slowest step here, and you will re-run this script.
            cached = output_root / "faces_raw" / speaker / f"{stem}.npy"
            face_path = cached if cached.exists() else None
            if face_path is None:
                # GRID's Zenodo release ships each utterance as a directory of
                # numbered JPEGs, so the directory is checked first; the video
                # containers are here for other corpora and for transcodes.
                candidates = [
                    video_dir / stem,
                    *(video_dir / f"{stem}{ext}" for ext in (".mpg", ".mp4", ".avi")),
                ]
                face_path = next((c for c in candidates if c.exists()), None)
            if face_path is None:
                skip("no video", utterance_id)
                continue

            try:
                records.append(
                    process_utterance(
                        utterance_id,
                        wav_path,
                        face_path,
                        textgrid_path,
                        align_path,
                        config,
                        output_root,
                    )
                )
            except Exception as error:  # noqa: BLE001 - one bad utterance must not stop the corpus
                skip(type(error).__name__, f"{utterance_id}: {error}")

    if not records:
        raise SystemExit("no utterances processed -- check --raw and --aligned paths")

    # Split by utterance. With one speaker there is no speaker split to make; if
    # you add speakers, hold out whole speakers instead so the val set measures
    # generalisation rather than memorisation.
    random.Random(config.train.seed).shuffle(records)
    n_val = max(1, int(len(records) * args.val_fraction))
    splits = {"val": records[:n_val], "train": records[n_val:]}

    for name, split in splits.items():
        path = output_root / f"{name}.jsonl"
        with open(path, "w") as handle:
            for record in split:
                handle.write(json.dumps(record) + "\n")
        print(f"wrote {len(split)} records to {path}")

    if skipped:
        print("\nskipped:")
        for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
            print(f"  {count:5d}  {reason}")

    print("\nnext: python scripts/validate_manifest.py --manifest", output_root / "train.jsonl")


def mfa_corpus(args: argparse.Namespace) -> None:
    count = emit_mfa_corpus(Path(args.raw), Path(args.out), args.speakers)
    print(f"wrote {count} wav/lab pairs to {args.out}")
    print("\nnext:")
    print("  python scripts/prepare_mfa.py --out data/mfa/grid.dict")
    print("  mfa model download acoustic english_us_arpa")
    print(f"  mfa align {args.out} data/mfa/grid.dict english_us_arpa data/mfa/aligned")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)

    corpus = subparsers.add_parser("mfa-corpus", help="build the wav/.lab tree MFA expects")
    corpus.add_argument("--raw", default="data/raw")
    corpus.add_argument("--out", default="data/mfa/corpus")
    corpus.add_argument("--speakers", nargs="+", default=["s1"])
    corpus.set_defaults(func=mfa_corpus)

    builder = subparsers.add_parser("build", help="mels, faces, durations, manifests")
    builder.add_argument("--config", default="configs/grid.yaml")
    builder.add_argument("--raw", default="data/raw")
    builder.add_argument("--aligned", default="data/mfa/aligned")
    builder.add_argument("--out", default="data/processed")
    builder.add_argument("--speakers", nargs="+", default=["s1"])
    builder.add_argument("--val-fraction", type=float, default=0.05)
    builder.set_defaults(func=build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
