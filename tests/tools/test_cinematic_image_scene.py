"""CinematicRenderer image scenes: still sources become ``kind: "image"``.

documentary-montage / cinematic-trailer map to CinematicRenderer. A documentary
is mostly archival stills, so a cut whose source is an image must render via
<Img> with a Ken Burns move, not be fed to <OffthreadVideo>.
"""

import json
import subprocess
from pathlib import Path

import pytest

from tools.video.video_compose import VideoCompose

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSER_SRC = REPO_ROOT / "remotion-composer" / "src"


def test_adapter_maps_image_cut_to_image_scene_with_animation() -> None:
    scenes = VideoCompose._cuts_to_cinematic_scenes([
        {
            "id": "still-1",
            "source": "archive/portrait.jpg",
            "in_seconds": 0,
            "out_seconds": 3,
            "animation": "zoom_out",
            "transition_in": "cut",
            "transition_out": "none",
        },
    ])

    assert scenes == [{
        "id": "still-1",
        "startSeconds": 0.0,
        "durationSeconds": 3.0,
        "kind": "image",
        "src": "archive/portrait.jpg",
        "animation": "zoom_out",
        "fadeInFrames": 0,
        "fadeOutFrames": 0,
    }]


@pytest.mark.parametrize("ext", [".png", ".JPG", ".jpeg", ".webp", ".tif"])
def test_adapter_detects_every_image_extension(ext) -> None:
    scenes = VideoCompose._cuts_to_cinematic_scenes([
        {"id": "s", "source": f"photo{ext}", "in_seconds": 0, "out_seconds": 2},
    ])

    assert scenes[0]["kind"] == "image"
    assert scenes[0]["src"] == f"photo{ext}"
    # No video-only fields leak into an image scene.
    for key in ("trimBeforeSeconds", "trimAfterSeconds", "playbackRate"):
        assert key not in scenes[0]
    # No animation requested: let the renderer pick its default Ken Burns.
    assert "animation" not in scenes[0]
    # Soft transitions keep the renderer's default fades.
    assert "fadeInFrames" not in scenes[0]
    assert "fadeOutFrames" not in scenes[0]


def test_adapter_reads_animation_and_focus_from_transform() -> None:
    scenes = VideoCompose._cuts_to_cinematic_scenes([
        {
            "id": "s",
            "source": "photo.png",
            "in_seconds": 0,
            "out_seconds": 4,
            "transform": {"animation": "pan_left", "focus": {"x": 0.3, "y": 0.2}},
        },
    ])

    assert scenes[0]["animation"] == "pan_left"
    assert scenes[0]["focus"] == {"x": 0.3, "y": 0.2}


def test_adapter_keeps_video_cuts_and_timeline_with_mixed_sources() -> None:
    scenes = VideoCompose._cuts_to_cinematic_scenes([
        {"id": "t", "source": "", "type": "title", "text": "1947", "in_seconds": 0, "out_seconds": 2},
        {"id": "img", "source": "a.jpg", "in_seconds": 0, "out_seconds": 3},
        {"id": "vid", "source": "b.mp4", "in_seconds": 1, "out_seconds": 4, "animation": "zoom_in"},
    ])

    assert [s["kind"] for s in scenes] == ["title", "image", "video"]
    assert [s["startSeconds"] for s in scenes] == [0.0, 2.0, 5.0]
    assert scenes[2] == {
        "id": "vid",
        "startSeconds": 5.0,
        "durationSeconds": 3.0,
        "kind": "video",
        "src": "b.mp4",
        "trimBeforeSeconds": 1.0,
        "trimAfterSeconds": 4.0,
        "playbackRate": 1.0,
    }


def test_remotion_render_stages_image_scene_media(monkeypatch, tmp_path) -> None:
    still = tmp_path / "portrait.jpg"
    still.write_bytes(b"jpeg")
    output = tmp_path / "render.mp4"
    captured = {}

    def fake_run_command(self, command, **kwargs):
        props_arg = next(arg for arg in command if arg.startswith("--props="))
        captured["props"] = json.loads(Path(props_arg.split("=", 1)[1]).read_text())
        public_arg = next(arg for arg in command if arg.startswith("--public-dir="))
        public_dir = Path(public_arg.split("=", 1)[1])
        captured["staged"] = (public_dir / captured["props"]["scenes"][0]["src"]).exists()
        output.write_bytes(b"rendered")

    monkeypatch.setattr("tools.video.video_compose.shutil.which", lambda _n: "npx")
    monkeypatch.setattr(VideoCompose, "run_command", fake_run_command)

    result = VideoCompose()._remotion_render({
        "edit_decisions": {
            "renderer_family": "documentary-montage",
            "cuts": [{"id": "s", "source": str(still), "in_seconds": 0, "out_seconds": 3}],
        },
        "output_path": str(output),
    })

    assert result.success, result.error
    assert captured["props"]["scenes"][0]["kind"] == "image"
    assert captured["staged"] is True


# ---------------------------------------------------------------------------
# Renderer source contract
# ---------------------------------------------------------------------------


def test_types_declare_image_scene() -> None:
    types_src = (COMPOSER_SRC / "cinematic" / "types.ts").read_text(encoding="utf-8")

    assert "export interface CinematicImageScene extends CinematicBaseScene" in types_src
    assert 'kind: "image";' in types_src
    for animation in ("ken_burns", "zoom_in", "zoom_out", "pan_left", "pan_right", "none"):
        assert f'"{animation}"' in types_src
    assert "  | CinematicImageScene;" in types_src


def test_renderer_draws_image_scenes_with_blurred_fill() -> None:
    source = (COMPOSER_SRC / "CinematicRenderer.tsx").read_text(encoding="utf-8")

    assert "const SceneImage" in source
    assert '<Img' in source
    assert 'scene.kind === "image"' in source
    assert "<SceneImage" in source
    # Portrait stills: blurred cover-fit background + contain-fit foreground.
    assert 'objectFit: "cover"' in source
    assert 'objectFit: "contain"' in source
    assert "blur(" in source
    assert "const durationFramesFor" in source


def _ken_burns(script_body: str):
    helper = COMPOSER_SRC / "cinematic" / "ken-burns.js"
    script = (
        f"const {{ resolveImageMotion }} = require({json.dumps(str(helper))});\n"
        f"console.log(JSON.stringify({script_body}));"
    )
    result = subprocess.run(
        ["node", "-e", script], check=True, capture_output=True, cwd=REPO_ROOT, text=True,
    )
    return json.loads(result.stdout)


def test_default_ken_burns_is_gentle_zoom_and_varies_between_scenes() -> None:
    motions = _ken_burns("[0, 1, 2, 3].map((i) => resolveImageMotion(undefined, i))")

    for motion in motions:
        scales = sorted([motion["startScale"], motion["endScale"]])
        assert scales[0] == pytest.approx(1.0)
        assert scales[1] == pytest.approx(1.10)
    # Consecutive stills must not all move the same way.
    for a, b in zip(motions, motions[1:]):
        assert a != b
    # Same index -> same motion (deterministic).
    assert _ken_burns("resolveImageMotion('ken_burns', 5)") == _ken_burns(
        "resolveImageMotion(undefined, 5)"
    )


@pytest.mark.parametrize("animation", ["ken_burns", "zoom_in", "zoom_out", "pan_left", "pan_right", "none"])
def test_ken_burns_motion_never_reveals_frame_edges(animation) -> None:
    motions = _ken_burns(
        f"[0, 1, 2, 3, 4, 5].map((i) => resolveImageMotion({json.dumps(animation)}, i))"
    )
    for motion in motions:
        for scale, x, y in (
            (motion["startScale"], motion["startX"], motion["startY"]),
            (motion["endScale"], motion["endX"], motion["endY"]),
        ):
            assert scale >= 1.0
            slack = (scale - 1.0) / 2 * 100  # percent of frame per side
            assert abs(x) <= slack + 1e-9
            assert abs(y) <= slack + 1e-9


def test_explicit_animations_have_their_named_direction() -> None:
    m = _ken_burns(
        "Object.fromEntries(['zoom_in','zoom_out','pan_left','pan_right','none']"
        ".map((a) => [a, resolveImageMotion(a, 0)]))"
    )
    assert m["zoom_in"]["endScale"] > m["zoom_in"]["startScale"]
    assert m["zoom_out"]["endScale"] < m["zoom_out"]["startScale"]
    assert m["pan_left"]["endX"] < m["pan_left"]["startX"]
    assert m["pan_right"]["endX"] > m["pan_right"]["startX"]
    assert m["none"] == {
        "startScale": 1, "endScale": 1, "startX": 0, "endX": 0, "startY": 0, "endY": 0,
    }
