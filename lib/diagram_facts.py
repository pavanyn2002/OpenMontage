"""Numbers drawn in documentary diagrams must be backed by fact-checked text.

An animated diagram (``cut.type == "diagram"``, see the CinematicRenderer
diagram contract) states facts as loudly as narration does: a counter that
lands on "24 billion km", a timeline that says "2012". Those numbers must come
from the fact-checked script, a supported/corrected/softened claim, or an
excerpt of a source that supports a claim. Anything else is a new, unchecked
claim smuggled in through the edit.

What counts as a stated number in a diagram:

* ``counter``: the end value with its prefix/suffix/unit (``to`` + scale words),
  and the start value, which the renderer prints at the left of its scale.
* ``timeline``: every event year and label.
* ``solar_map``: ``year_from`` / ``year_to``. Orbit radii are drawing scale.
* every diagram: ``travel_label``, ``label``, words, annotation labels, and the
  cut's own ``label``.

Not checked: endpoint names, path names, coordinates, and designators that are
part of a name ("Voyager 2", "Apollo 11"). Values 0 and 1 are too trivial to
check ("one way"). Whole numbers (years included) must match exactly; scaled
values of a million or more and decimals may differ by 2% (rounding). Both ends
of a range count, on either side, and years inside dates ("September 5, 1977")
count as years.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from lib.claim_evidence import extract_dates, extract_numbers

# A claim's text, rewrite and supporting excerpts back a diagram only when the
# claim survived fact-checking.
_USABLE_VERDICTS = frozenset({"supported", "corrected", "softened"})
_RELATIVE_TOLERANCE = 0.02
# Whole numbers below this are counted, not rounded: 99 is not "one hundred",
# 2012 is not 1977. Scaled values ("24 billion") may be rounded.
_EXACT_BELOW = 1_000_000
_TRIVIAL_VALUES = frozenset({0.0, 1.0})
# A number followed by one of these is a quantity, never part of a name.
_QUANTITY_AFTER = (
    r"(?!\s*(?i:%|percent|per\s+cent|thousand|million|billion|trillion|"
    r"(?:hour|day|year|minute|second|week|month|decade|centur(?:y|ie)|km|kilomet(?:er|re)|mile|met(?:er|re)|"
    r"kg|kilogram|ton(?:ne)?|language|image|picture|song|pulsar|person|time|light|au|degree|planet|moon)s?\b|people\b))"
)
# "Voyager 2", "Apollo 11", "Pioneer 10": a capitalised name then a short integer.
_DESIGNATOR_RE = re.compile(r"\b([A-Z][A-Za-z]+)[ -](\d{1,2})\b(?![.,]\d)" + _QUANTITY_AFTER)
# ...and the designators listed after one: "Pioneer 10 and 11", "Voyager 1, 2".
_DESIGNATOR_LIST_RE = re.compile(r"(#+)(\s*(?:,|and|&)\s*)(\d{1,2})\b(?![.,]\d)" + _QUANTITY_AFTER)
# Capitalised words that start a quantity, not a name ("About 22 hours").
_NOT_NAMES = frozenset("""
about over under nearly almost around roughly some only just approximately exactly barely more less
fewer than up in by for at of to from since after before until within each every the a an and or with
is are was were its it on top first last all page step
""".split())


@dataclass(frozen=True)
class DiagramNumber:
    raw: str
    value: float
    field: str


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _dicts(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _plain_number(value: float, decimals: Any) -> str:
    """The number as the renderer prints it, without exponent notation."""
    if isinstance(decimals, int) and not isinstance(decimals, bool) and 0 <= decimals <= 6:
        return f"{value:.{decimals}f}"
    if float(value).is_integer():
        return str(int(value))
    return format(value, "f").rstrip("0").rstrip(".")


def _counter_text(diagram: Mapping[str, Any], key: str = "to") -> str:
    end = diagram.get(key)
    if isinstance(end, bool) or not isinstance(end, (int, float)):
        return ""
    parts = [_text(diagram.get("prefix")), _plain_number(end, diagram.get("decimals")),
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
        fields.append(("counter.from", _counter_text(diagram, "from")))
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
    masked = _DESIGNATOR_RE.sub(
        lambda m: m.group(0) if m.group(1).lower() in _NOT_NAMES else f"{m.group(1)} {'#' * len(m.group(2))}",
        text,
    )
    previous = None
    while previous != masked:
        previous = masked
        masked = _DESIGNATOR_LIST_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{'#' * len(m.group(3))}", masked)
    return masked


def _values(text: str) -> list[tuple[str, float]]:
    """(raw, value) for every number in text: both ends of ranges, and the
    years of dates (which extract_numbers leaves out)."""
    masked = mask_designators(text)
    values: list[tuple[str, float]] = []
    for mention in extract_numbers(masked):
        values.append((mention.raw, mention.value))
        if mention.high is not None:
            values.append((mention.raw, mention.high))
    values += [(date.raw, float(date.year)) for date in extract_dates(masked) if date.year is not None]
    return values


def diagram_numbers(cut: Mapping[str, Any]) -> list[DiagramNumber]:
    """The non-trivial numbers a diagram cut states, in field order."""
    return [DiagramNumber(raw, value, field)
            for field, text in _stated_fields(cut)
            for raw, value in _values(text)
            if value not in _TRIVIAL_VALUES]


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
    return [value for text in references for _, value in _values(text)]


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

