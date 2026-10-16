#!/usr/bin/env python3
"""Train SyncNet-Lite.

    python scripts/train.py --config configs/grid.yaml --out runs/m_seed1234

The comparison table needs several runs per system, so seed and sync weight are
overridable from the command line rather than by cloning configs -- three
near-identical YAML files per system is how a config drifts and quietly
confounds M vs B1.
"""

from __future__ import annotations

import argparse

from syncnet_lite.config import load_config
from syncnet_lite.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/grid.yaml")
    parser.add_argument("--out", default="runs/default")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override train.seed; report mean and spread over at least three",
    )
    parser.add_argument(
        "--sync-weight",
        type=float,
        default=None,
        help="override loss.sync (the cross-modal term). Report M both with and "
        "without it, or it becomes a second difference between M and B1.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="override train.max_steps")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config.train.seed = args.seed
    if args.sync_weight is not None:
        config.loss.sync = args.sync_weight
    if args.max_steps is not None:
        config.train.max_steps = args.max_steps

    train(config, output_dir=args.out)


if __name__ == "__main__":
    main()
