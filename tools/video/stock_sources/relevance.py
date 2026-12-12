"""Text relevance scoring and cross-source ranking for stock-search candidates.

`direct_clip_search` pools the candidates every source returns for a query
and ranks them here before downloading anything. Ranking is lexical: the
candidate's descriptive text (``source_tags`` plus a title in ``extra``) is
compared with the query after lowercasing, stopword removal and a light
stemmer. No model, no network.

Score (0..1):

- ``0.8 x coverage``: share of the query's meaningful tokens found in the
  candidate text.
- ``0.2 x phrase``: share of the query's adjacent token pairs that appear
  adjacent in the candidate text (for a one-token query, its coverage).
- ``+0.1 x description coverage`` when the query spec has a ``description``.
- 0 when no query token matches, whatever the description says.
- 0 when a ``must_include`` term is missing.

A candidate with no descriptive text at all cannot be judged: its score is
``None``. It is kept but ranks below every scored candidate.

Some adapters append the query itself to ``source_tags`` (mixkit, dareful,
noaa, jaxa). That echo would make every result a perfect match, so a
trailing copy of the query is stripped before scoring.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Default floor shared by direct_clip_search and stock_image_search: a two-word
# query must match one word, a three-word query two.
DEFAULT_MIN_RELEVANCE = 0.35

_COVERAGE_WEIGHT = 0.8
_PHRASE_WEIGHT = 0.2
_DESCRIPTION_WEIGHT = 0.1

_STOPWORDS = frozenset(
    """
    a an and are as at be been but by for from has have in into is it its of
    on or over that the their this to under up was were with without via vs
    about after before during than then there these those through out off
    footage video videos clip clips shot shots stock broll roll film films
    hd 4k uhd hq image images photo photos picture pictures
    """.split()
)


@dataclass(frozen=True)
class Relevance:
    """How well one candidate's text matches one query spec."""

    score: Optional[float]                  # None: candidate has no text to judge
    matched_terms: tuple[str, ...] = ()
    reason: str = ""                        # why the score was forced to 0

    @property
    def is_unknown(self) -> bool:
        return self.score is None


@dataclass(frozen=True)
class RankedCandidate:
    """A candidate with its relevance and the tie-break facts used to rank it."""

    candidate: Any
    relevance: Relevance
    filter_fit: int                         # 1 fits known facts, 0 unknown, -1 violates
    source_index: int
    source_rank: int

    @property
    def score(self) -> Optional[float]:
        return self.relevance.score

    def sort_key(self) -> tuple:
        known = self.relevance.score is not None
        return (
            0 if known else 1,
            -(self.relevance.score or 0.0),
            -self.filter_fit,
            self.source_index,
            self.source_rank,
        )


# ----------------------------------------------------------------------
# Tokens
# ----------------------------------------------------------------------


def stem(token: str) -> str:
    """Light suffix stripping so plurals and verb forms meet their base."""
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)] + repl
            break
    else:
        if (
            token.endswith("s")
            and not token.endswith(("ss", "us", "is"))
            and len(token) > 3
        ):
            token = token[:-1]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokens(text: str) -> list[tuple[str, str]]:
    """Meaningful ``(surface, stem)`` tokens of ``text`` in order."""
    out: list[tuple[str, str]] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if raw in _STOPWORDS or (len(raw) < 2 and not raw.isdigit()):
            continue
        out.append((raw, stem(raw)))
    return out


def _unique_stems(pairs: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for surface, st in pairs:
        if st not in seen:
            seen.add(st)
            out.append((surface, st))
    return out


def _bigrams(stems: list[str]) -> set[tuple[str, str]]:
    return {(a, b) for a, b in zip(stems, stems[1:]) if a != b}


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------


def candidate_text(candidate: Any, query: str = "") -> str:
    """Descriptive text of a candidate, minus any trailing query echo."""
    text = str(getattr(candidate, "source_tags", "") or "").strip()
    q = (query or "").strip().lower()
    if q and text.lower().endswith(q):
        text = text[: len(text) - len(q)].strip()
    extra = getattr(candidate, "extra", None) or {}
    title = extra.get("title") if isinstance(extra, dict) else None
    if isinstance(title, str) and title.strip() and title.strip().lower() not in text.lower():
        text = f"{title.strip()} {text}".strip()
    return text


def score_relevance(
    text: str,
    query: str,
    *,
    description: str = "",
    must_include: Iterable[str] = (),
) -> Relevance:
    """Score how well ``text`` matches ``query`` (see module docstring)."""
    query_tokens = _unique_stems(tokens(query))
    text_tokens = tokens(text)
    if not text_tokens:
        return Relevance(score=None, reason="no descriptive text")

    text_stems = [st for _, st in text_tokens]
    text_set = set(text_stems)

    missing = [
        term for term in must_include
        if term and not all(st in text_set for _, st in tokens(term))
    ]
    if missing:
        return Relevance(score=0.0, reason=f"missing must_include: {', '.join(missing)}")

    if not query_tokens:
        return Relevance(score=None, reason="query has no meaningful tokens")

    matched = [surface for surface, st in query_tokens if st in text_set]
    if not matched:
        return Relevance(score=0.0, reason="no query term matched")

    coverage = len(matched) / len(query_tokens)
    query_pairs = _bigrams([st for _, st in tokens(query)])
    if query_pairs:
        phrase = len(query_pairs & _bigrams(text_stems)) / len(query_pairs)
    else:
        phrase = coverage

    desc_bonus = 0.0
    query_stems = {st for _, st in query_tokens}
    desc_tokens = [p for p in _unique_stems(tokens(description)) if p[1] not in query_stems]
    if desc_tokens:
        desc_hits = sum(1 for _, st in desc_tokens if st in text_set)
        desc_bonus = _DESCRIPTION_WEIGHT * desc_hits / len(desc_tokens)

    score = _COVERAGE_WEIGHT * coverage + _PHRASE_WEIGHT * phrase + desc_bonus
    return Relevance(score=round(min(1.0, score), 3), matched_terms=tuple(matched))


def filter_fit(candidate: Any, filters: Optional[dict[str, Any]]) -> int:
    """1 if the candidate's known facts satisfy ``filters``, -1 if they
    violate one, 0 if the source gave nothing to check."""
    filters = filters or {}
    duration = float(getattr(candidate, "duration", 0) or 0)
    width = int(getattr(candidate, "width", 0) or 0)
    height = int(getattr(candidate, "height", 0) or 0)
    checks: list[bool] = []
    if filters.get("min_duration") and duration > 0:
        checks.append(duration >= float(filters["min_duration"]))
    if filters.get("max_duration") and duration > 0:
        checks.append(duration <= float(filters["max_duration"]))
    if filters.get("min_width") and width > 0:
        checks.append(width >= int(filters["min_width"]))
    orientation = filters.get("orientation")
    if orientation and width > 0 and height > 0:
        actual = "landscape" if width > height else "portrait" if height > width else "square"
        checks.append(actual == orientation)
    if not checks:
        return 0
    return 1 if all(checks) else -1


def rank_pool(
    pool: Iterable[tuple[Any, int, int]],
    query_spec: dict[str, Any],
    *,
    filters: Optional[dict[str, Any]] = None,
    min_relevance: float = 0.0,
) -> tuple[list[RankedCandidate], list[RankedCandidate]]:
    """Score and order ``(candidate, source_index, source_rank)`` triples.

    Returns ``(kept, dropped)``. ``kept`` is best first: score, then filter
    fit, then source order, then the source's own order. Duplicate clip ids
    keep their first occurrence.
    """
    query = str(query_spec.get("query", ""))
    description = str(query_spec.get("description", "") or "")
    must_include = [str(t) for t in (query_spec.get("must_include") or []) if t]

    kept: list[RankedCandidate] = []
    dropped: list[RankedCandidate] = []
    seen: set[str] = set()
    for cand, source_index, source_rank in pool:
        clip_id = getattr(cand, "clip_id", None)
        if clip_id in seen:
            continue
        seen.add(clip_id)
        relevance = score_relevance(
            candidate_text(cand, query),
            query,
            description=description,
            must_include=must_include,
        )
        if relevance.is_unknown and must_include:
            relevance = Relevance(score=0.0, reason="no text to confirm must_include")
        ranked = RankedCandidate(
            candidate=cand,
            relevance=relevance,
            filter_fit=filter_fit(cand, filters),
            source_index=source_index,
            source_rank=source_rank,
        )
        if relevance.score is not None and relevance.score < min_relevance:
            dropped.append(ranked)
        else:
            kept.append(ranked)
    kept.sort(key=RankedCandidate.sort_key)
    dropped.sort(key=RankedCandidate.sort_key)
    return kept, dropped
