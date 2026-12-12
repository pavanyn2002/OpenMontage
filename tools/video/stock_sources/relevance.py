"""Text relevance of a stock candidate to its search query.

Stock APIs rank by their own notion of relevance and happily return
"Bajaj Pulsar 180 motorcycle" for "pulsar sweeping beams". This module
scores a candidate's metadata text (title, description, tags) by the
fraction of the query's content words it contains, so callers can rank
across sources and drop junk.

The scorer is deliberately simple and explainable: lowercase word tokens,
stop words removed, a light plural/suffix fold so "beams" matches "beam"
and "sweeping" matches "sweeps". No embeddings, no external data.
"""
from __future__ import annotations

import re
from typing import Iterable

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "its", "of", "on", "or", "over", "the", "their",
    "this", "that", "to", "under", "with", "was", "were", "while",
})


def _fold(token: str) -> str:
    """Collapse common English suffixes so inflections match."""
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _tokens(text: str) -> list[str]:
    return [
        t for t in _TOKEN_RE.findall((text or "").lower())
        if t not in _STOP_WORDS and (len(t) >= 2 or t.isdigit())
    ]


def query_terms(query: str) -> list[str]:
    """Distinct content words of ``query``, in order."""
    seen: set[str] = set()
    out: list[str] = []
    for token in _tokens(query):
        if token not in seen:
            seen.add(token)
            out.append(token)
    return out


def _has_all(words: Iterable[str], folded_text: set[str]) -> bool:
    return all(_fold(w) in folded_text for w in words)


def score_candidate(
    query: str, text: str, must_include: Iterable[str] = ()
) -> tuple[float, list[str]]:
    """Score ``text`` against ``query``.

    Returns ``(score, matched_terms)`` where ``score`` is the fraction of
    the query's content words found in ``text`` (0.0-1.0) and
    ``matched_terms`` lists them in query order. When any ``must_include``
    phrase is missing (every word of the phrase must appear), the score is
    0.0 but ``matched_terms`` still reports the overlap.
    """
    terms = query_terms(query)
    if not terms:
        return 0.0, []
    folded_text = {_fold(t) for t in _tokens(text)}
    matched = [t for t in terms if _fold(t) in folded_text]
    for phrase in must_include or ():
        words = _tokens(phrase)
        if words and not _has_all(words, folded_text):
            return 0.0, matched
    return round(len(matched) / len(terms), 4), matched
