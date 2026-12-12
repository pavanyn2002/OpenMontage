"""Cut a narrated timeline into shots that follow the voice.

``plan_shots`` takes sentence spans (``lib.narration_timing.sentence_spans``)
and returns contiguous shots from 0 to the end of the narration plus a tail:

- a title-card shot opens every chapter;
- shot boundaries sit in the pause between sentences, chosen so holds land
  between ``min_hold`` and ``max_hold`` (short sentences are merged);
- a shot longer than ``hard_max`` is split at its largest internal pause; one
  longer than ``max_hold`` is split only at a real pause (a gap of at least
  ``PAUSE_SECONDS`` or a clause mark) that leaves both halves >= ``min_hold``.

Only timing and the narration each shot covers are decided here; descriptions
and search queries are left to the scene director. Pure and deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from lib.narration_timing import Span, Word
from lib.visual_hints import visual_hint

PAUSE_SECONDS = 0.2
_CLAUSE_MARKS = (",", ";", ":", "—", "–", "-")
_CLAUSE_BONUS = 0.15
_SENTENCE_BONUS = 0.3
_ROUND = 3
_EPS = 1e-6


@dataclass(frozen=True)
class Shot:
    id: str
    kind: str  # "title_card" | "broll"
    start: float
    end: float
    narration: str
    chapter_id: str | None

    @property
    def duration(self) -> float:
        return round(self.end - self.start, _ROUND)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "text_card" if self.kind == "title_card" else "broll",
            "chapter_id": self.chapter_id,
            "start_seconds": self.start,
            "end_seconds": self.end,
            "duration_seconds": self.duration,
            "narration": self.narration,
        }

    def to_scene(self, description: str = "", **extra: Any) -> dict[str, Any]:
        """A ``scene_plan.scenes[]`` entry. The scene schema rejects unknown
        keys, so narration / chapter / duration go in :meth:`to_slot` instead."""
        scene = {
            "id": self.id,
            "type": "text_card" if self.kind == "title_card" else "broll",
            "description": description,
            "start_seconds": self.start,
            "end_seconds": self.end,
        }
        return {**scene, **extra}

    def to_slot(self, **extra: Any) -> dict[str, Any]:
        """The timing part of a ``scene_plan.metadata.slots[]`` entry, plus a
        ``visual_hint`` for b-roll shots; the caller adds slot_id, queries,
        must_be_authentic and fallback."""
        slot = {
            "scene_id": self.id,
            "chapter_id": self.chapter_id,
            "narration": self.narration,
            "duration_seconds": self.duration,
        }
        if self.kind != "title_card":
            # Explanatory lines (distances, lists, routes, dates) read better as
            # an animated diagram than as one more still; see lib/visual_hints.
            slot.update(visual_hint(self.narration))
        return {**slot, **extra}


@dataclass(frozen=True)
class _Region:
    chapter_id: str | None
    start: float
    end: float
    title: bool


@dataclass(frozen=True)
class _Gap:
    time: float
    score: float
    is_pause: bool


@dataclass(frozen=True)
class _Holds:
    min_hold: float
    max_hold: float
    hard_max: float

    def cost(self, length: float) -> float:
        """DP cost of one shot; shots shorter than min_hold are not allowed."""
        if length < self.min_hold - _EPS:
            return math.inf
        target = (self.min_hold + self.max_hold) / 2
        cost = 0.01 * (length - target) ** 2
        if length > self.max_hold:
            cost += (length - self.max_hold) ** 2
        if length > self.hard_max:
            cost += 100 * (length - self.hard_max) ** 2
        return cost


def _r(value: float) -> float:
    return round(value, _ROUND)


def _cut_between(left_end: float, right_start: float) -> float:
    return _r(right_start if right_start <= left_end else (left_end + right_start) / 2)


def _chapter_tuples(chapter_bounds: Iterable[Any] | None) -> list[tuple[str, float, float]]:
    out = []
    for bound in chapter_bounds or []:
        if isinstance(bound, dict):
            out.append((str(bound["id"]), float(bound["start"]), float(bound["end"])))
        elif hasattr(bound, "id"):
            out.append((str(bound.id), float(bound.start), float(bound.end)))
        else:
            cid, start, end = bound
            out.append((str(cid), float(start), float(end)))
    return out


def _regions(chapters: list[tuple[str, float, float]], final_end: float, title: bool) -> list[_Region]:
    if not chapters:
        return [_Region(None, 0.0, final_end, False)]
    regions = []
    for index, (cid, start, _end) in enumerate(chapters):
        region_start = 0.0 if index == 0 else _r(start)
        region_end = final_end if index == len(chapters) - 1 else _r(chapters[index + 1][1])
        regions.append(_Region(cid, region_start, region_end, title))
    return regions


def _word_gaps(words: Sequence[Word], sentence_ends: set[int]) -> list[_Gap]:
    gaps = []
    for i in range(len(words) - 1):
        left, right = words[i], words[i + 1]
        gap = max(0.0, right.start - left.end)
        clause = left.word.rstrip("\"'”’)]").endswith(_CLAUSE_MARKS)
        bonus = _SENTENCE_BONUS if i in sentence_ends else (_CLAUSE_BONUS if clause else 0.0)
        gaps.append(_Gap(_cut_between(left.end, right.start), gap + bonus,
                         gap >= PAUSE_SECONDS or clause or i in sentence_ends))
    return gaps


def _dp_segments(start: float, end: float, points: list[float], holds: _Holds) -> list[tuple[float, float]]:
    """Choose sentence boundaries to cut at, minimising total hold cost."""
    nodes = [start, *points, end]
    best = [math.inf] * len(nodes)
    back = [0] * len(nodes)
    best[0] = 0.0
    last = len(nodes) - 1
    for j in range(1, len(nodes)):
        for i in range(j):
            if best[i] == math.inf:
                continue
            length = nodes[j] - nodes[i]
            cost = holds.cost(length)
            if cost == math.inf and i == 0 and j == last:
                cost = 0.0  # the whole region as one shot is always allowed
            if best[i] + cost < best[j]:
                best[j], back[j] = best[i] + cost, i
    cuts, j = [], last
    while j > 0:
        cuts.append(j)
        j = back[j]
    bounds = [0, *reversed(cuts)]
    return [(nodes[a], nodes[b]) for a, b in zip(bounds, bounds[1:])]


def _split(a: float, b: float, gaps: list[_Gap], holds: _Holds) -> list[tuple[float, float]]:
    length = b - a
    if length <= holds.max_hold + _EPS:
        return [(a, b)]
    candidates = [g for g in gaps if a + holds.min_hold - _EPS <= g.time <= b - holds.min_hold + _EPS]
    if length <= holds.hard_max + _EPS:
        candidates = [g for g in candidates if g.is_pause]
        if not candidates:
            return [(a, b)]
    middle = (a + b) / 2
    if candidates:
        cut = max(candidates, key=lambda g: (g.score, -abs(g.time - middle))).time
    else:
        cut = _r(middle)
    if not a < cut < b:
        return [(a, b)]
    return _split(a, cut, gaps, holds) + _split(cut, b, gaps, holds)


def _region_segments(region: _Region, title_seconds: float, boundaries: list[float],
                     gaps: list[_Gap], holds: _Holds) -> list[tuple[str, float, float]]:
    segments: list[tuple[str, float, float]] = []
    content_start = region.start
    if region.title and title_seconds > 0:
        title_end = _r(min(region.start + title_seconds, region.end))
        if region.end - title_end < holds.min_hold:
            return [("title_card", region.start, region.end)]
        segments.append(("title_card", region.start, title_end))
        content_start = title_end
    if region.end - content_start <= _EPS:
        return segments
    points = [p for p in boundaries if content_start + _EPS < p < region.end - _EPS]
    for a, b in _dp_segments(content_start, region.end, points, holds):
        segments.extend(("broll", x, y) for x, y in _split(a, b, gaps, holds))
    return segments


def _attach_narration(segments: list[tuple[str, str | None, float, float]], words: Sequence[Word]) -> list[Shot]:
    shots: list[Shot] = []
    counters: dict[str | None, int] = {}
    pointer = 0
    for index, (kind, chapter_id, start, end) in enumerate(segments):
        is_last = index == len(segments) - 1
        covered = []
        while pointer < len(words):
            middle = (words[pointer].start + words[pointer].end) / 2
            if middle < end or is_last:
                covered.append(words[pointer].word)
                pointer += 1
            else:
                break
        if kind == "title_card":
            shot_id = f"{chapter_id}_title"
        else:
            counters[chapter_id] = counters.get(chapter_id, 0) + 1
            number = f"shot{counters[chapter_id]:02d}"
            shot_id = f"{chapter_id}_{number}" if chapter_id else number
        shots.append(Shot(shot_id, kind, start, end, " ".join(covered), chapter_id))
    return shots


def plan_shots(
    spans: Sequence[Span],
    *,
    min_hold: float = 3.0,
    max_hold: float = 7.0,
    hard_max: float = 12.0,
    chapter_bounds: Iterable[Any] | None = None,
    title_card_seconds: float = 3.5,
    tail_seconds: float = 1.5,
) -> list[Shot]:
    """Plan contiguous shots over the narration.

    ``chapter_bounds``: ``Timing.chapters``, dicts with ``id/start/end``, or
    ``(id, start, end)`` tuples. Without it there are no title cards and
    ``chapter_id`` is None. The timeline ends at the later of the last word and
    the last chapter end, plus ``tail_seconds``.
    """
    if not 0 < min_hold <= max_hold <= hard_max:
        raise ValueError("need 0 < min_hold <= max_hold <= hard_max")
    holds = _Holds(min_hold, max_hold, hard_max)
    chapters = _chapter_tuples(chapter_bounds)
    words = [w for span in spans for w in span.words]
    narration_end = max([w.end for w in words] + [c[2] for c in chapters], default=0.0)
    final_end = _r(narration_end + tail_seconds)
    if final_end <= 0:
        return []

    sentence_ends: set[int] = set()
    boundaries: list[float] = []
    index = -1
    for left, right in zip(spans, spans[1:]):
        index += len(left.words)
        sentence_ends.add(index)
        boundaries.append(_cut_between(left.end, right.start))
    gaps = _word_gaps(words, sentence_ends)

    segments: list[tuple[str, str | None, float, float]] = []
    for region in _regions(chapters, final_end, title=title_card_seconds > 0):
        for kind, start, end in _region_segments(region, title_card_seconds, boundaries, gaps, holds):
            segments.append((kind, region.chapter_id, start, end))
    return _attach_narration(segments, words)
