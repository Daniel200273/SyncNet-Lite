"""Text frontend: normalisation, grapheme-to-phoneme, symbol table.

The symbol table below is ARPAbet plus punctuation, which pairs naturally with
CMUdict and with most English forced aligners. Swap it wholesale for another
inventory if you move languages -- just keep ``PAD`` at index 0, since the model's
padding logic assumes it.
"""

from __future__ import annotations

import re

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"

SPECIAL_SYMBOLS = [PAD, BOS, EOS, UNK]

PUNCTUATION = ["!", "?", ",", ".", "'", "-", " "]

ARPABET = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]

# Stress-marked variants, as CMUdict emits them.
ARPABET_STRESSED = [f"{p}{s}" for p in ARPABET for s in ("0", "1", "2")]

SYMBOLS = SPECIAL_SYMBOLS + PUNCTUATION + ARPABET + ARPABET_STRESSED
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL = {i: s for s, i in SYMBOL_TO_ID.items()}

PAD_ID = SYMBOL_TO_ID[PAD]
UNK_ID = SYMBOL_TO_ID[UNK]
VOCAB_SIZE = len(SYMBOLS)


_WHITESPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Lowercase, collapse whitespace, strip characters outside the inventory.

    TODO: number and abbreviation expansion ("$4.50" -> "four dollars fifty",
    "Dr." -> "doctor"). Whichever library you reach for, do the expansion *here* so
    that the aligner and the model see identical strings -- a mismatch at this step
    corrupts every duration target downstream.
    """
    text = text.lower().strip()
    return _WHITESPACE.sub(" ", text)


def text_to_phonemes(text: str) -> list[str]:
    """Grapheme-to-phoneme conversion.

    TODO: implement. Two reasonable routes:
      1. ``g2p_en`` -- CMUdict lookup with a neural fallback for OOV words. Pure
         Python, no system dependencies, English only.
      2. ``phonemizer`` + espeak-ng backend -- many languages, needs a system package.

    Whichever you pick, the aligner in ``scripts/preprocess.py`` must use the same
    phoneme set, or durations will not line up with symbols.
    """
    raise NotImplementedError("choose a G2P backend; see docstring")


def phonemes_to_ids(phonemes: list[str], add_boundaries: bool = True) -> list[int]:
    """Map phoneme strings to ids, with optional BOS/EOS."""
    ids = [SYMBOL_TO_ID.get(p, UNK_ID) for p in phonemes]
    if add_boundaries:
        ids = [SYMBOL_TO_ID[BOS], *ids, SYMBOL_TO_ID[EOS]]
    return ids


def ids_to_phonemes(ids: list[int]) -> list[str]:
    return [ID_TO_SYMBOL.get(i, UNK) for i in ids]
