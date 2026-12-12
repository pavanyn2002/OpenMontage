"""Title and stat cards with a still-image background.

TitleCard and StatCard used to hand every ``backgroundSrc`` to
<OffthreadVideo>, which cannot decode a jpg/png/webp: a title over an archival
photo failed the render. The adapter now tags the background with
``backgroundKind`` so the renderer draws stills with <Img>.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.video.video_compose import VideoCompose

REPO_ROOT = Path(__file__).resolve().parents[2]


def _adapt(cut: dict) -> dict:
    (scene,) = VideoCompose._cuts_to_cinematic_scenes([cut])
    return scene


@pytest.mark.parametrize("source", ["photo.jpg", "scan.PNG", "plate.webp", "file:///C:/a/b.jpeg"])
def test_title_over_a_still_is_an_image_background(source: str) -> None:
    scene = _adapt({
        "id": "t", "type": "text_card", "text": "Chapter one", "source": source,
        "in_seconds": 0, "out_seconds": 3,
    })

    assert scene["kind"] == "title"
    assert scene["backgroundSrc"] == source
    assert scene["backgroundKind"] == "image"
    # A still has no source interval to trim.
    assert "backgroundTrimBeforeSeconds" not in scene
    assert "backgroundTrimAfterSeconds" not in scene


def test_title_over_a_clip_is_a_video_background() -> None:
    scene = _adapt({
        "id": "t", "type": "hero_title", "text": "Launch", "source": "launch.mp4",
        "in_seconds": 2, "out_seconds": 5,
    })

    assert scene["backgroundKind"] == "video"
    assert scene["backgroundTrimBeforeSeconds"] == 2.0
    assert scene["backgroundTrimAfterSeconds"] == 5.0


def test_stat_over_a_still_is_an_image_background() -> None:
    scene = _adapt({
        "id": "s", "type": "stat_card", "value": "55", "label": "languages",
        "source": "record.jpg", "in_seconds": 0, "out_seconds": 4,
    })

    assert scene["kind"] == "stat"
    assert scene["backgroundKind"] == "image"
    assert "backgroundTrimBeforeSeconds" not in scene


def test_stat_over_a_clip_is_a_video_background() -> None:
    scene = _adapt({
        "id": "s", "type": "stat_card", "value": "55", "source": "city.mp4",
        "in_seconds": 1, "out_seconds": 4,
    })

    assert scene["backgroundKind"] == "video"


def test_cards_without_a_background_have_no_kind() -> None:
    scene = _adapt({
        "id": "t", "type": "text_card", "text": "Hi", "source": "",
        "in_seconds": 0, "out_seconds": 2,
    })

    assert "backgroundKind" not in scene


def test_renderer_draws_image_backgrounds_with_img() -> None:
    types_src = (REPO_ROOT / "remotion-composer/src/cinematic/types.ts").read_text(
        encoding="utf-8"
    )
    renderer_src = (REPO_ROOT / "remotion-composer/src/CinematicRenderer.tsx").read_text(
        encoding="utf-8"
    )

    background_src = (
        REPO_ROOT / "remotion-composer/src/cinematic/CardBackground.tsx"
    ).read_text(encoding="utf-8")

    assert 'backgroundKind?: "image" | "video";' in types_src
    assert renderer_src.count("<CardBackground") == 2  # TitleCard and StatCard
    assert "kind={backgroundKind}" in renderer_src
    assert 'kind === "image"' in background_src
    assert "<Img" in background_src
