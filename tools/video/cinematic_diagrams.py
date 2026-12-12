"""edit_decisions ``diagram`` cuts -> CinematicRenderer ``diagram`` scenes.

A cut with ``type: "diagram"`` carries a ``diagram`` object whose ``type`` is
one of :data:`DIAGRAM_TYPES`. The renderer draws it deterministically from
that data (remotion-composer/src/cinematic/diagrams/). This module decides
whether a cut can be drawn and builds its scene props; a cut that cannot is
reported by :func:`diagram_problem` so the adapter renders a title card
instead and the render result carries a warning.
"""

from __future__ import annotations

import copy
from numbers import Real
from typing import Any, Callable

DIAGRAM_TYPES = frozenset({
    "counter",
    "signal_travel",
    "solar_map",
    "word_grid",
    "waveform_reveal",
    "annotated_image",
    "timeline",
})

# Diagrams drawn over the cut's ``source`` image; without one there is nothing
# to annotate. waveform_reveal still has its waveform without an image.
IMAGE_REQUIRED_TYPES = frozenset({"annotated_image"})


def _is_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _non_empty_list(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


# The minimum each diagram needs to draw something meaningful, as
# (field, check, expectation) triples. Optional fields are left to the renderer,
# which falls back to defaults for anything missing or malformed.
_REQUIRED_FIELDS: dict[str, tuple[tuple[str, Callable[[Any], bool], str], ...]] = {
    "counter": (("to", _is_number, "a number"),),
    "signal_travel": (
        ("from_label", _non_empty_str, "a non-empty string"),
        ("to_label", _non_empty_str, "a non-empty string"),
    ),
    "solar_map": (("bodies", _non_empty_list, "a non-empty list"),),
    "word_grid": (("words", _non_empty_list, "a non-empty list"),),
    "waveform_reveal": (),
    "annotated_image": (("annotations", _non_empty_list, "a non-empty list"),),
    "timeline": (("events", _non_empty_list, "a non-empty list"),),
}


def diagram_problem(cut: dict[str, Any], has_image_source: bool) -> str | None:
    """Why this diagram cut cannot be drawn, or ``None`` when it can."""
    diagram = cut.get("diagram")
    if not isinstance(diagram, dict):
        return "has no `diagram` object"
    kind = diagram.get("type")
    if kind not in DIAGRAM_TYPES:
        return (
            f"diagram.type {kind!r} is not one of {sorted(DIAGRAM_TYPES)}"
        )
    for field, check, expectation in _REQUIRED_FIELDS[kind]:
        if not check(diagram.get(field)):
            return f"{kind} diagram needs `{field}` as {expectation}"
    if kind in IMAGE_REQUIRED_TYPES and not has_image_source:
        return f"{kind} diagram needs an image in `source`"
    return None


def diagram_source_note(cut: dict[str, Any], has_image_source: bool) -> str | None:
    """Warning for a drawable diagram whose non-image ``source`` is dropped."""
    source = str(cut.get("source") or "")
    if source and not has_image_source:
        return f"diagram `source` {source!r} is not an image and was ignored"
    return None


def diagram_scene(
    cut: dict[str, Any],
    common: dict[str, Any],
    has_image_source: bool,
) -> dict[str, Any]:
    """CinematicRenderer ``diagram`` scene props for a drawable diagram cut."""
    scene: dict[str, Any] = {
        **common,
        "kind": "diagram",
        "diagram": copy.deepcopy(cut["diagram"]),
    }
    for field, prop in (("label", "label"), ("source_name", "sourceName")):
        if cut.get(field):
            scene[prop] = str(cut[field])
    if has_image_source:
        scene["src"] = str(cut["source"])
    return scene
