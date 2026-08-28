"""Text frontend: normalisation, grapheme-to-phoneme, symbol table.

The symbol table is unstressed ARPAbet plus punctuation. Keep ``PAD`` at index 0;
the model's padding logic assumes it.

Stress digits never reach here. ``data.grid.LEXICON`` stores stressed vowels
because the forced aligner's acoustic model requires them, and
``data.alignment.normalise_labels`` strips them on the way back. A stressed
symbol arriving at :func:`phonemes_to_ids` would map to ``<unk>``, so if you add
a path from the aligner to the model, strip stress on it.
"""

from __future__ import annotations

import re

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SIL = "sil"

# SIL is an ordinary symbol with real duration, not a boundary marker. The
# aligner emits it at utterance edges, which is precisely why BOS/EOS are not
# used in the preprocessing path -- see :func:`phonemes_to_ids`.
SPECIAL_SYMBOLS = [PAD, BOS, EOS, UNK, SIL]

PUNCTUATION = ["!", "?", ",", ".", "'", "-", " "]

ARPABET = [
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
]

SYMBOLS = SPECIAL_SYMBOLS + PUNCTUATION + ARPABET
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL = {i: s for s, i in SYMBOL_TO_ID.items()}

PAD_ID = SYMBOL_TO_ID[PAD]
UNK_ID = SYMBOL_TO_ID[UNK]
VOCAB_SIZE = len(SYMBOLS)


_WHITESPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Lowercase, collapse whitespace.

    GRID prompts are already clean six-word strings, so there is nothing to
    expand. If you move to a corpus with numbers or abbreviations, expand them
    here and nowhere else -- the aligner and the model must see identical
    strings, and a mismatch at this step corrupts every duration target.
    """
    text = text.lower().strip()
    return _WHITESPACE.sub(" ", text)


def text_to_phonemes(text: str, validate: bool = True) -> list[str]:
    """Grapheme-to-phoneme conversion.

    On GRID this is a dictionary lookup and nothing more: the corpus has a closed
    51-word vocabulary under a fixed grammar, so there is no out-of-vocabulary
    case for a model to handle. ``data.grid.LEXICON`` is the single authority,
    and ``scripts/prepare_mfa.py`` hands the aligner that same table -- if the two
    ever diverge, durations describe sounds the frontend no longer emits and
    nothing raises.

    Do not reintroduce ``g2p_en`` or ``phonemizer`` here. Moving to an open
    vocabulary corpus means replacing this function *and* the aligner's
    dictionary together, in one change.
    """
    from . import grid

    return grid.prompt_to_phonemes(normalise(text), validate=validate)


def phonemes_to_ids(phonemes: list[str], add_boundaries: bool = False) -> list[int]:
    """Map phoneme strings to ids, optionally wrapping them in BOS/EOS.

    ``add_boundaries`` defaults to False, and the preprocessing path must keep it
    that way. The aligner emits explicit ``sil`` at utterance edges, which
    delimits just as well and carries real duration; BOS/EOS would be trained at
    zero duration while ``durations_from_log`` floors every phoneme at one frame
    at inference, putting a two-frame shift between training and synthesis.
    """
    ids = [SYMBOL_TO_ID.get(p, UNK_ID) for p in phonemes]
    if add_boundaries:
        ids = [SYMBOL_TO_ID[BOS], *ids, SYMBOL_TO_ID[EOS]]
    return ids


def ids_to_phonemes(ids: list[int]) -> list[str]:
    return [ID_TO_SYMBOL.get(i, UNK) for i in ids]
