#!/usr/bin/env python3
"""Check a manifest before training rather than discovering problems at step 40k.

    python scripts/validate_manifest.py --manifest data/processed/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from syncnet_lite.data import validate_record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", default="data/processed")
    args = parser.parse_args()

    root = Path(args.root)
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line]

    bad = 0
    for record in records:
        problems = validate_record(record, root)
        if problems:
            bad += 1
            print(f"{record['id']}:")
            for problem in problems:
                print(f"    {problem}")

    print(f"\n{len(records) - bad}/{len(records)} records healthy")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
