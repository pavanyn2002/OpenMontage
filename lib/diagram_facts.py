"""Numbers drawn in documentary diagrams must be backed by fact-checked text.

An animated diagram (``cut.type == "diagram"``, see the CinematicRenderer
diagram contract) states facts as loudly as narration does: a counter that
lands on "24 billion km", a timeline that says "2012". Those numbers must come
from the fact-checked script, a supported/corrected/softened claim, or an
excerpt of a source that supports a claim. Anything else is a new, unchecked
claim smuggled in through the edit.

What counts as a stated number in a diagram:

* ``counter``: the end value with its prefix/suffix/unit (``to`` + scale words);
  the start value is animation, not a claim.
* ``timeline``: every event year and label.
* ``solar_map``: ``year_from`` / ``year_to``. Orbit radii are drawing scale.
* every diagram: ``travel_label``, ``label``, words, annotation labels, and the
  cut's own ``label``.

Not checked: endpoint names, path names, coordinates, and designators that are
part of a name ("Voyager 2", "Apollo 11"). Values 0 and 1 are too trivial to
check ("one way"). Whole numbers under 1000 must match exactly; larger or
decimal values may differ by 2% (rounding).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from lib.claim_evidence import extract_numbers

# A claim's text, rewrite and supporting excerpts back a diagram only when the
# claim survived fact-checking.
_USABLE_VERDICTS = frozenset({"supported", "corrected", "softened"})
_RELATIVE_TOLERANCE = 0.02
# Below this, whole numbers are counted, not rounded: 99 is not "one hundred".
_EXACT_BELOW = 1000
_TRIVIAL_VALUES = frozenset({0.0, 1.0})
# "Voyager 2", "Apollo 11", "Pioneer 10": a capitalised word then a short integer.
_DESIGNATOR_RE = re.compile(r"\b([A-Z][A-Za-z]+)[ -](\d{1,2})\b(?![.,]\d)")
# ...and the designators listed after one: "Pioneer 10 and 11", "Voyager 1, 2".
_DESIGNATOR_LIST_RE = re.compile(r"(#+)(\s*(?:,|and|&)\s*)(\d{1,2})\b(?![.,]\d)")


@dataclass(frozen=True)
class DiagramNumber:
    raw: str
    value: float
    field: str


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _dicts(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _counter_text(diagram: Mapping[str, Any]) -> str:
    end = diagram.get("to")
    if isinstance(end, bool) or not isinstance(end, (int, float)):
        return ""
    parts = [_text(diagram.get("prefix")), f"{end:g}" if isinstance(end, float) else str(end),
             _text(diagram.get("suffix")), _text(diagram.get("unit"))]
    # Suffixes are often written with their own leading space (" billion km").
    return re.sub(r"\s+", " ", "".join(p if i == 1 else f" {p}" for i, p in enumerate(parts) if p)).strip()


def _stated_fields(cut: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(field, text) pairs of everything the diagram shows as a statement."""
    diagram = cut.get("diagram") if isinstance(cut.get("diagram"), dict) else {}
    fields: list[tuple[str, str]] = []
    kind = diagram.get("type")
    if kind == "counter":
        fields.append(("counter", _counter_text(diagram)))
    for i, event in enumerate(_dicts(diagram.get("events"))):
        fields.append((f"events[{i}].year", str(event.get("year", ""))))
        fields.append((f"events[{i}].label", _text(event.get("label"))))
    for key in ("year_from", "year_to"):
        if diagram.get(key) is not None:
            fields.append((key, str(diagram.get(key))))
    for key in ("travel_label", "label"):
        fields.append((key, _text(diagram.get(key))))
    words = diagram.get("words")
    if isinstance(words, list):
        fields.append(("words", " · ".join(_text(w) for w in words)))
    for i, note in enumerate(_dicts(diagram.get("annotations"))):
        fields.append((f"annotations[{i}].label", _text(note.get("label"))))
    fields.append(("cut.label", _text(cut.get("label"))))
    return [(f, t) for f, t in fields if t]


def mask_designators(text: str) -> str:
    """Hide the numbers in names such as "Voyager 2" or "Pioneer 10 and 11"."""
    masked = _DESIGNATOR_RE.sub(lambda m: f"{m.group(1)} {'#' * len(m.group(2))}", text)
    previous = None
    while previous != masked:
        previous = masked
        masked = _DESIGNATOR_LIST_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{'#' * len(m.group(3))}", masked)
    return masked


def diagram_numbers(cut: Mapping[str, Any]) -> list[DiagramNumber]:
    """The non-trivial numbers a diagram cut states, in field order."""
    found: list[DiagramNumber] = []
    for field, text in _stated_fields(cut):
        for mention in extract_numbers(mask_designators(text)):
            if mention.value not in _TRIVIAL_VALUES:
                found.append(DiagramNumber(mention.raw, mention.value, field))
    return found


def reference_texts(script: Any, fact_check_report: Any) -> list[str]:
    """Texts a diagram number may cite: the script and surviving claims' evidence."""
    texts: list[str] = []
    if isinstance(script, dict):
        texts += [_text(s.get("text")) for s in _dicts(script.get("sections"))]
    if isinstance(fact_check_report, dict):
        for claim in _dicts(fact_check_report.get("claims")):
            if claim.get("verdict") not in _USABLE_VERDICTS:
                continue
            texts += [_text(claim.get("text")), _text(claim.get("revised_text"))]
            texts += [_text(s.get("excerpt")) for s in _dicts(claim.get("sources")) if s.get("supports") is not False]
    return [t for t in texts if t]


def _same_value(a: float, b: float) -> bool:
    if a == b:
        return True
    if all(float(x).is_integer() and abs(x) < _EXACT_BELOW for x in (a, b)):
        return False
    return abs(a - b) <= _RELATIVE_TOLERANCE * max(abs(a), abs(b))


def _reference_values(references: Iterable[str]) -> list[float]:
    return [m.value for text in references for m in extract_numbers(text)]


def unsupported_diagram_numbers(cuts: Iterable[Mapping[str, Any]], references: list[str]) -> list[str]:
    """One violation per diagram number no reference text states.

    With no reference texts there is nothing to judge against, so nothing is
    reported (the fact-check gate owns that failure).
    """
    if not references:
        return []
    known = _reference_values(references)
    violations: list[str] = []
    for i, cut in enumerate(c for c in cuts if isinstance(c, Mapping)):
        if cut.get("type") != "diagram":
            continue
        cid = _text(cut.get("id")) or f"#{i}"
        for number in diagram_numbers(cut):
            if not any(_same_value(number.value, v) for v in known):
                violations.append(
                    f"edit: diagram cut {cid} shows {number.raw!r} ({number.field}) but no fact-checked "
                    f"script line, claim or supporting source excerpt states it; cite it in the script "
                    f"or a claim first, or remove it"
                )
    return violations

