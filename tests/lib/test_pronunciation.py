"""Tests for lib.pronunciation (TTS respelling lexicon)."""

from __future__ import annotations

import pytest

from lib.pronunciation import (
    apply_pronunciations,
    spell_out,
    validate_pronunciations,
)

LEXICON = {"DNA": "D N A", "Bach": "Bahk", "Waldheim": "Vald-hime"}


def test_no_lexicon_and_no_flag_returns_text_unchanged():
    text = "Bach and Kurt Waldheim studied DNA."

    assert apply_pronunciations(text) == text
    assert apply_pronunciations(text, {}) == text
    assert apply_pronunciations(text, None, spell_acronyms=False) == text


def test_whole_word_substitution():
    text = "Bach and Kurt Waldheim studied DNA."

    assert apply_pronunciations(text, LEXICON) == "Bahk and Kurt Vald-hime studied D N A."


def test_substring_of_a_longer_word_is_not_replaced():
    assert apply_pronunciations("Bachelor DNAse Waldheimer", LEXICON) == "Bachelor DNAse Waldheimer"


def test_punctuation_and_possessives_keep_their_boundaries():
    assert apply_pronunciations("(Bach's DNA, Bach!)", LEXICON) == "(Bahk's D N A, Bahk!)"


def test_cased_key_matches_case_sensitively():
    # "Sun" (the star) must not rewrite "sun" (sunlight) or "SUN".
    lexicon = {"Sun": "the Sun star"}

    assert apply_pronunciations("Sun, sun, SUN", lexicon) == "the Sun star, sun, SUN"


def test_lowercase_key_matches_any_case_and_keeps_leading_capital():
    lexicon = {"map": "mapp"}

    assert apply_pronunciations("Map the map. MAP", lexicon) == "Mapp the mapp. Mapp"


def test_longest_key_wins_and_replacements_are_not_rescanned():
    lexicon = {"Kurt Waldheim": "Kurt Vald-hime", "Waldheim": "X", "Vald": "never"}

    assert apply_pronunciations("Kurt Waldheim met Waldheim", lexicon) == "Kurt Vald-hime met X"


def test_keys_with_regex_characters_are_literal():
    assert apply_pronunciations("C++ and C", {"C++": "C plus plus"}) == "C plus plus and C"


def test_spell_out_letters():
    assert spell_out("DNA") == "D N A"
    assert spell_out("UV") == "U V"


def test_spell_acronyms_is_opt_in():
    text = "The DNA and the UV lamp at NASA."

    assert apply_pronunciations(text) == text
    assert apply_pronunciations(text, spell_acronyms=True) == "The D N A and the U V lamp at NASA."


@pytest.mark.parametrize("token", ["NASA", "NATO", "UNESCO", "OK", "II", "III", "IV", "XIV"])
def test_spell_acronyms_keeps_exceptions_and_roman_numerals(token):
    text = f"word {token} word"

    assert apply_pronunciations(text, spell_acronyms=True) == text


def test_spell_acronyms_only_touches_two_to_four_capitals():
    text = "A DNA HELLO Dna dna FBI's"

    assert apply_pronunciations(text, spell_acronyms=True) == "A D N A HELLO Dna dna F B I's"


def test_lexicon_beats_acronym_spelling_and_can_protect_a_token():
    lexicon = {"DNA": "dee en ay", "SETI": "SETI"}

    out = apply_pronunciations("DNA and SETI and RNA", lexicon, spell_acronyms=True)

    assert out == "dee en ay and SETI and R N A"


def test_custom_acronym_exceptions():
    out = apply_pronunciations("ESA and DNA", spell_acronyms=True, acronym_exceptions={"ESA"})

    assert out == "ESA and D N A"


@pytest.mark.parametrize(
    "bad",
    ["DNA=D N A", ["DNA"], {"": "x"}, {"DNA": 3}, {"  ": "x"}, {"DNA": ""}],
)
def test_validate_rejects_malformed_lexicons(bad):
    with pytest.raises(ValueError):
        validate_pronunciations(bad)


def test_validate_accepts_none_and_returns_a_copy():
    assert validate_pronunciations(None) == {}
    lexicon = {"Bach": "Bahk"}
    validated = validate_pronunciations(lexicon)
    assert validated == lexicon and validated is not lexicon
