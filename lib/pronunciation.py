"""Pronunciation respelling for TTS input.

Local voices (Piper/espeak) and some API voices mispronounce names and
acronyms: "Bach" comes out as "Ba", "Waldheim" as "Wallheim", "DNA" as one
mumbled word. The fix that works for every engine is to change the text the
engine *hears*, never the script: callers keep the original text for
captions, timing and the asset manifest, and send
``apply_pronunciations(text, lexicon)`` to the engine only.

Rules
-----
- Substitutions are whole-word: ``Bach`` does not touch ``Bachelor``.
- A key with any capital letter matches case-sensitively (``Sun`` leaves
  ``sun`` alone). An all-lowercase key matches any case and keeps a leading
  capital (``map`` -> ``mapp``, ``Map`` -> ``Mapp``).
- Longest key wins, and replacement text is never re-scanned.
- ``spell_acronyms=True`` (opt-in) letter-spells all-caps tokens of 2-4
  letters (``DNA`` -> ``D N A``), except words in ``acronym_exceptions``
  (said as words: NASA, NATO, ...) and Roman numerals (``II``, ``XIV``). A
  lexicon entry always beats acronym spelling, so ``{"SETI": "SETI"}``
  protects a token.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Optional

DEFAULT_ACRONYM_EXCEPTIONS: frozenset[str] = frozenset({
    "AIDS", "CERN", "FIFA", "LASER", "NASA", "NATO", "OK", "OPEC", "RADAR",
    "SCUBA", "SETI", "SONAR", "UNESCO", "UNICEF",
})

_ACRONYM = r"\b[A-Z]{2,4}\b"
_ROMAN_NUMERAL = re.compile(r"X{0,3}(?:IX|IV|V?I{0,3})")


def validate_pronunciations(value: Any) -> dict[str, str]:
    """Return a copy of a ``{word: respelling}`` lexicon, or raise ValueError."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("pronunciations must be an object mapping word -> respelling")
    lexicon: dict[str, str] = {}
    for key, spoken in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"pronunciations key {key!r} must be a non-empty string")
        if not isinstance(spoken, str) or not spoken.strip():
            raise ValueError(f"pronunciations[{key!r}] must be a non-empty string")
        lexicon[key.strip()] = spoken
    return lexicon


def spell_out(token: str) -> str:
    """Letters separated by spaces: ``DNA`` -> ``D N A``."""
    return " ".join(token)


def _is_roman_numeral(token: str) -> bool:
    return bool(_ROMAN_NUMERAL.fullmatch(token))


def _key_pattern(key: str) -> str:
    flags = "-i" if key != key.lower() else "i"
    return rf"(?{flags}:(?<!\w){re.escape(key)}(?!\w))"


def _match_case(matched: str, spoken: str) -> str:
    if matched[:1].isupper() and spoken[:1].islower():
        return spoken[:1].upper() + spoken[1:]
    return spoken


def apply_pronunciations(
    text: str,
    pronunciations: Optional[Mapping[str, str]] = None,
    *,
    spell_acronyms: bool = False,
    acronym_exceptions: Iterable[str] = DEFAULT_ACRONYM_EXCEPTIONS,
) -> str:
    """Return ``text`` as the TTS engine should hear it (see module docstring)."""
    lexicon = validate_pronunciations(pronunciations)
    if not lexicon and not spell_acronyms:
        return text

    cased = {k: v for k, v in lexicon.items() if k != k.lower()}
    uncased = {k: v for k, v in lexicon.items() if k == k.lower()}
    alternatives = []
    if lexicon:
        keys = sorted(lexicon, key=len, reverse=True)
        alternatives.append("(?P<lex>" + "|".join(_key_pattern(k) for k in keys) + ")")
    if spell_acronyms:
        alternatives.append(f"(?P<acr>{_ACRONYM})")
    exceptions = frozenset(acronym_exceptions)

    def replace(match: re.Match) -> str:
        found = match.group(0)
        if match.lastgroup == "lex":
            if found in cased:
                return cased[found]
            return _match_case(found, uncased[found.lower()])
        if found in exceptions or _is_roman_numeral(found):
            return found
        return spell_out(found)

    return re.sub("|".join(alternatives), replace, text)
