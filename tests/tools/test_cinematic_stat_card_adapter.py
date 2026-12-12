"""stat_card cuts become CinematicRenderer ``stat`` scenes.

A researched documentary leans on cited numbers. edit_decisions authors a
cut with ``type: "stat_card"`` plus ``value`` / ``label`` / ``source_name``
(and optionally a background clip in ``source``); the cinematic adapter must
hand those to the renderer's stat scene instead of collapsing the cut into a
title card that drops the citation.
"""

from __future__ import annotations

import json
from pathlib import Path

from tools.video.video_compose import VideoCompose

REPO_ROOT = Path(__file__).resolve().parents[2]


def _adapt(*cuts: dict) -> list[dict]:
    return VideoCompose._cuts_to_cinematic_scenes(list(cuts))


def test_stat_card_without_background_maps_to_stat_scene() -> None:
    scenes = _adapt({
        "id": "stat-1",
        "type": "stat_card",
        "source": "",
        "value": "73%",
        "label": "of developers now use AI coding tools",
        "source_name": "Stack Overflow 2025 Developer Survey",
        "in_seconds": 0,
        "out_seconds": 4,
    })

    assert scenes == [{
        "id": "stat-1",
        "startSeconds": 0.0,
        "durationSeconds": 4.0,
        "kind": "stat",
        "value": "73%",
        "label": "of developers now use AI coding tools",
        "sourceName": "Stack Overflow 2025 Developer Survey",
    }]


def test_stat_card_with_background_clip_keeps_trim_window() -> None:
    scenes = _adapt(
        {"id": "v1", "source": "clip.mp4", "in_seconds": 1, "out_seconds": 3},
        {
            "id": "stat-2",
            "type": "STAT_CARD",
            "source": "city.mp4",
            "value": 4.2,
            "label": "billion people live in cities",
            "source_name": "UN DESA",
            "in_seconds": 5,
            "out_seconds": 8,
        },
    )

    stat = scenes[1]
    assert stat["kind"] == "stat"
    assert stat["startSeconds"] == 2.0
    assert stat["durationSeconds"] == 3.0
    assert stat["value"] == "4.2"
    assert stat["backgroundSrc"] == "city.mp4"
    assert stat["backgroundTrimBeforeSeconds"] == 5.0
    assert stat["backgroundTrimAfterSeconds"] == 8.0


def test_stat_card_omits_absent_optional_fields() -> None:
    (stat,) = _adapt({
        "id": "stat-3",
        "type": "stat_card",
        "source": "",
        "value": "1 in 3",
        "in_seconds": 0,
        "out_seconds": 2,
    })

    assert stat["kind"] == "stat"
    assert stat["value"] == "1 in 3"
    assert "label" not in stat
    assert "sourceName" not in stat
    assert "backgroundSrc" not in stat


def test_stat_card_without_a_value_falls_back_to_a_title_card() -> None:
    """Nothing to show as the big number: keep the old title behaviour."""
    (scene,) = _adapt({
        "id": "stat-4",
        "type": "stat_card",
        "source": "",
        "label": "Most cities are growing",
        "in_seconds": 0,
        "out_seconds": 2,
    })

    assert scene["kind"] == "title"
    assert scene["text"] == "Most cities are growing"


def test_edit_decisions_schema_accepts_stat_card_fields() -> None:
    schema = json.loads(
        (REPO_ROOT / "schemas/artifacts/edit_decisions.schema.json").read_text(
            encoding="utf-8"
        )
    )
    cut_props = schema["properties"]["cuts"]["items"]["properties"]
    for field in ("type", "text", "value", "label", "source_name"):
        assert field in cut_props, field


def test_renderer_declares_and_dispatches_the_stat_scene() -> None:
    types_src = (REPO_ROOT / "remotion-composer/src/cinematic/types.ts").read_text(
        encoding="utf-8"
    )
    renderer_src = (REPO_ROOT / "remotion-composer/src/CinematicRenderer.tsx").read_text(
        encoding="utf-8"
    )

    assert 'kind: "stat";' in types_src
    assert "CinematicStatScene" in types_src
    assert "<StatCard" in renderer_src
    assert 'scene.kind === "stat"' in renderer_src
    assert "Source: " in renderer_src
