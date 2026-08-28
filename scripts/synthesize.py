#!/usr/bin/env python3
"""Synthesize speech and animation from text.

    python scripts/synthesize.py --checkpoint runs/exp01/best.pt \
        --text "the quick brown fox" --out samples/fox
"""

from __future__ import annotations

import argparse
from pathlib import Path

from syncnet_lite.config import load_config
from syncnet_lite.infer import decimate_to_fps, export_animation, mel_to_wav, synthesize
from syncnet_lite.train import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/grid.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", default="samples/output")
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument(
        "--duration-scale", type=float, default=1.0, help="above 1.0 slows speech and face together"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    model = load_checkpoint(args.checkpoint, config, device=args.device)

    output = synthesize(model, args.text, config, args.duration_scale, args.device)

    mel = output.mel[0].cpu().numpy()
    face = output.face[0].cpu().numpy()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    animation = decimate_to_fps(face, config.audio.frame_rate, args.fps)
    export_animation(animation, out_path.with_suffix(".json"), fps=args.fps)

    import soundfile

    wav = mel_to_wav(mel, config)
    soundfile.write(out_path.with_suffix(".wav"), wav, config.audio.sample_rate)
    print(f"{mel.shape[0]} frames -> {mel.shape[0] / config.audio.frame_rate:.2f}s")


if __name__ == "__main__":
    main()
