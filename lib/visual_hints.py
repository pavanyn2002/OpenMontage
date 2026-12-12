"""Suggest an animated diagram for narration that explains rather than shows.

The motion-mix rule (``lib/motion_mix.py``) needs video or diagrams for most
of a documentary's screen time. Archival video rarely exists for an
explanation ("its signal takes a day to reach us", "greetings in 55
languages"), and a still of the spacecraft is the slideshow fallback. Lines
like these are better as one of CinematicRenderer's diagram types, so the shot
planner marks them up front for the scene and asset directors.

``visual_hint(narration)`` returns ``{"visual_hint": "diagram" | "footage",
"suggested_diagrams": [...best first], "reason": str}``. It is a lexical
heuristic, deliberately conservative: a hint, never a decision.
"""

from __future__ import annotations

import re
from typing import Any

from lib.claim_evidence import extract_numbers
from lib.diagram_facts import mask_designators

_YEAR_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
_PLANETS = ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto")
_TRIVIAL = {0.0, 1.0, 2.0}

# (diagram type, reason, cue patterns), checked in priority order.
_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("signal_travel", "a signal or message travelling a distance",
     (r"\bsignals?\b.*\b(reach|travel|take|arriv)", r"\blight[- ](day|year|hour|minute)s?\b",
      r"\b(takes?|took)\b.*\b(hours?|days?|minutes?)\b.*\breach\b")),
    ("annotated_image", "parts of an object being pointed out or explained",
     (r"\bmap\b.*\b(locat|show|point)", r"\b(diagram|instructions?|engrav|etch)", r"\bpulsars?\b",
      r"\bhow to (play|read|use|decode)\b")),
    ("word_grid", "a list of languages, greetings or items",
     (r"\b(languages?|greetings?)\b", r"\bfrom\b.+\bto\b.+,.+\band\b")),
    ("waveform_reveal", "something encoded as sound or a signal",
     (r"\bencod(ed|ing)\b", r"\bas sound\b", r"\bdecod(e|ed|ing)\b")),
    ("solar_map", "a route between planets or through the solar system",
     (r"\bsolar system\b", r"\b(orbit|trajectory|flyby|flew past|slingshot)\b")),
)


def _planet_count(text: str) -> int:
    return sum(1 for p in _PLANETS if re.search(rf"\b{p}\b", text))


def _distinct_years(text: str) -> int:
    return len(set(_YEAR_RE.findall(text)))


def _has_measured_number(text: str) -> bool:
    for mention in extract_numbers(mask_designators(text)):
        if mention.kind in ("year", "decade") or mention.value in _TRIVIAL:
            continue
        if mention.value >= 1000 or mention.kind in ("percent", "currency") or mention.unit:
            return True
    return False


def visual_hint(narration: str) -> dict[str, Any]:
    """Diagram suggestion for one shot's narration (see module docstring)."""
    text = (narration or "").lower()
    found: list[tuple[str, str]] = []
    for diagram, reason, cues in _RULES:
        if any(re.search(cue, text) for cue in cues):
            found.append((diagram, reason))
    if _planet_count(text) >= 2 and all(d != "solar_map" for d, _ in found):
        found.append(("solar_map", "a route past several planets"))
    if _distinct_years(text) >= 2:
        found.append(("timeline", "two or more dates to put in order"))
    if _has_measured_number(narration or ""):
        found.append(("counter", "a measured quantity worth counting up to"))
    if not found:
        return {"visual_hint": "footage", "suggested_diagrams": [], "reason": ""}
    return {
        "visual_hint": "diagram",
        "suggested_diagrams": [d for d, _ in found],
        "reason": found[0][1],
    }
