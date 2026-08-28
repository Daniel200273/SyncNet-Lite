#!/usr/bin/env python3
"""Write the GRID lexicon out in Montreal Forced Aligner's dictionary format.

    python scripts/prepare_mfa.py --out data/mfa/grid.dict

THE POINT OF THIS SCRIPT is that the aligner and the model's text frontend read
the *same* pronunciation table. ``data/grid.py::LEXICON`` is the single authority;
this serialises it. Point MFA at its bundled ``english_us_arpa`` dictionary
instead and the two diverge silently -- a phoneme's learned duration would
describe a sound the frontend no longer emits for that word, and nothing in the
pipeline raises. Regenerate this file whenever the lexicon changes.

Also writes the corpus's phone inventory, which is worth eyeballing once: MFA's
acoustic model has to cover every phone in it.

Typical MFA run once this exists::

    mfa model download acoustic english_us_arpa
    mfa align <corpus_dir> data/mfa/grid.dict english_us_arpa data/mfa/aligned

The acoustic model must be an ARPAbet one, since that is what the lexicon emits.
``<corpus_dir>`` holds ``.wav`` files each beside a ``.lab`` file containing that
utterance's six-word prompt -- ``scripts/preprocess.py --emit-mfa-corpus`` builds
that layout for you.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from syncnet_lite.data import grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/mfa/grid.dict")
    parser.add_argument(
        "--phones-out",
        default=None,
        help="optional path to also write the phone inventory, one per line",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(grid.mfa_dictionary_lines()) + "\n")

    print(f"wrote {len(grid.VOCABULARY)} entries to {out_path}")
    print(f"phone inventory ({len(grid.PHONE_INVENTORY)}): {' '.join(grid.PHONE_INVENTORY)}")

    if args.phones_out:
        phones_path = Path(args.phones_out)
        phones_path.parent.mkdir(parents=True, exist_ok=True)
        phones_path.write_text("\n".join(grid.PHONE_INVENTORY) + "\n")
        print(f"wrote phone inventory to {phones_path}")


if __name__ == "__main__":
    main()
