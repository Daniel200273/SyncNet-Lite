#!/usr/bin/env python3
"""Train SyncNet-Lite.

    python scripts/train.py --config configs/base.yaml --out runs/exp01
"""

from __future__ import annotations

import argparse

from syncnet_lite.config import load_config
from syncnet_lite.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", default="runs/default")
    args = parser.parse_args()

    train(load_config(args.config), output_dir=args.out)


if __name__ == "__main__":
    main()
