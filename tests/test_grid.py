"""The GRID lexicon and its two consumers.

The invariant under test is that ``data.grid.LEXICON`` is the *only* source of
pronunciations, and that the aligner's dictionary is a serialisation of it rather
than a parallel table that happens to agree today.
"""

from __future__ import annotations

import pytest

from syncnet_lite.data import grid
from syncnet_lite.data.text import SYMBOL_TO_ID, UNK_ID, phonemes_to_ids, text_to_phonemes


def test_vocabulary_is_the_documented_51_words():
    assert len(grid.VOCABULARY) == 51
    assert len(set(grid.VOCABULARY)) == 51

    slot_total = sum(len(words) for _, words in grid.SLOTS)
    assert slot_total == 51, "the six slots should partition the vocabulary exactly"


def test_w_is_excluded_from_letters():
    assert "w" not in grid.LETTERS
    assert len(grid.LETTERS) == 25


def test_every_slot_word_has_a_pronunciation():
    for slot_name, words in grid.SLOTS:
        for word in words:
            assert word in grid.LEXICON, f"{word!r} ({slot_name}) missing from LEXICON"
            assert grid.LEXICON[word], f"{word!r} has an empty pronunciation"


def test_every_phone_is_a_known_symbol():
    """A phone the symbol table does not know becomes <unk> and trains as noise."""
    for phone in grid.PHONE_INVENTORY:
        assert phone in SYMBOL_TO_ID, f"{phone!r} is not in the symbol table"
        assert SYMBOL_TO_ID[phone] != UNK_ID


# ARPAbet's vowels. MFA's english_us_arpa acoustic model has no bare vowel in its
# phone inventory -- only the three stressed variants of each.
ARPABET_VOWELS = frozenset(
    {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
)


def test_every_vowel_carries_stress_and_no_consonant_does():
    """The shape ``english_us_arpa`` demands. Hand MFA bare vowels and it does
    not error -- it marks every word out-of-vocabulary and aligns to ``spn``."""
    for word, phones in grid.LEXICON.items():
        for phone in phones:
            base = grid.strip_stress(phone)
            if base in ARPABET_VOWELS:
                assert phone != base, f"{word}: vowel {phone!r} needs a stress digit"
                assert phone[-1] in "012", f"{word}: {phone!r} has an odd stress digit"
            else:
                assert phone == base, f"{word}: consonant {phone!r} must not carry stress"


def test_the_two_views_of_a_phone():
    """One table, two consumers: the aligner needs stress, the model does not."""
    assert grid.strip_stress("EY1") == "EY"
    assert grid.strip_stress("AH0") == "AH"
    assert grid.strip_stress("B") == "B"

    assert grid.word_to_phonemes("again", stress=True) == ["AH0", "G", "EH1", "N"]
    assert grid.word_to_phonemes("again") == ["AH", "G", "EH", "N"]

    # The model's inventory is the stripped aligner inventory, plus silence.
    assert set(grid.PHONE_INVENTORY) == {
        grid.strip_stress(p) for p in grid.ALIGNER_PHONE_INVENTORY
    } | {grid.SIL}


def test_model_inventory_is_unstressed():
    """The symbol table the model embeds should not carry stress variants."""
    for phone in grid.PHONE_INVENTORY:
        assert not phone[-1].isdigit(), f"{phone!r} reached the model still stressed"


def test_mfa_dictionary_is_a_serialisation_of_the_lexicon():
    """The aligner and the frontend must never read different lexicons."""
    lines = grid.mfa_dictionary_lines()
    assert len(lines) == len(grid.LEXICON)

    for line in lines:
        word, _, pronunciation = line.partition("\t")
        assert pronunciation.split() == list(grid.LEXICON[word])


def test_mfa_dictionary_is_emitted_with_stress():
    """The half of the contract MFA actually checks."""
    stressed = [ln for ln in grid.mfa_dictionary_lines() if any(c.isdigit() for c in ln)]
    assert len(stressed) == len(grid.LEXICON), "every entry has a vowel, so every line has a digit"


def test_utterance_id_decodes_to_prompt():
    assert grid.utterance_id_to_prompt("bbaf2n") == "bin blue at f two now"
    assert grid.utterance_id_to_prompt("lgwj8p") == "lay green with j eight please"


def test_utterance_id_rejects_nonsense():
    with pytest.raises(grid.GridGrammarError):
        grid.utterance_id_to_prompt("zzzzzz")
    with pytest.raises(grid.GridGrammarError):
        grid.utterance_id_to_prompt("short")


def test_prompt_to_phonemes_round_trip():
    phonemes = grid.prompt_to_phonemes("bin blue at f two now")
    assert phonemes[:3] == ["B", "IH", "N"]
    assert phonemes[3:6] == ["B", "L", "UW"]


def test_grammar_violations_raise_rather_than_guess():
    with pytest.raises(grid.GridGrammarError, match="not a valid colour"):
        grid.parse_prompt("bin purple at f two now")
    with pytest.raises(grid.GridGrammarError, match="expected 6 words"):
        grid.parse_prompt("bin blue at f two")
    with pytest.raises(grid.GridGrammarError, match="not a valid letter"):
        grid.parse_prompt("bin blue at w two now")


def test_text_to_phonemes_uses_the_grid_lexicon():
    """No neural G2P: the frontend is a lookup, and a miss is an error."""
    assert text_to_phonemes("Bin Blue At F Two Now") == grid.prompt_to_phonemes(
        "bin blue at f two now"
    )
    with pytest.raises(grid.GridGrammarError):
        text_to_phonemes("hello world")


def test_phonemes_to_ids_omits_boundaries_by_default():
    """BOS/EOS would train at zero duration while inference floors at 1 frame."""
    phonemes = ["B", "IH", "N"]
    assert len(phonemes_to_ids(phonemes)) == len(phonemes)
    assert len(phonemes_to_ids(phonemes, add_boundaries=True)) == len(phonemes) + 2
