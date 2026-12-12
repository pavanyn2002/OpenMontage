"""diagram cuts become CinematicRenderer ``diagram`` scenes.

Explanatory narration ("its signal takes a full day to reach us", "greetings
in 55 languages") should be an animated diagram, not another still. The edit
authors a cut with ``type: "diagram"`` and a ``diagram`` object; the cinematic
adapter hands it to the renderer's diagram scene unchanged, and anything it
cannot draw falls back to a title card with a warning instead of crashing the
render.
"""

from __future__ import annotations

import copy
from pathlib import Path

import jsonschema
import pytest

from lib.delivery_promise import DeliveryPromise
from schemas.artifacts import validate_artifact
from tools.video.video_compose import VideoCompose

REPO_ROOT = Path(__file__).resolve().parents[2]

DIAGRAMS: dict[str, dict] = {
    "counter": {
        "type": "counter", "from": 0, "to": 24, "decimals": 0,
        "suffix": " billion km", "label": "from Earth",
    },
    "signal_travel": {
        "type": "signal_travel", "from_label": "Voyager 1", "to_label": "Earth",
        "travel_label": "23 hours one way", "pulses": 3, "direction": "to",
    },
    "solar_map": {
        "type": "solar_map",
        "bodies": [{"name": "Earth", "orbit_au": 1}, {"name": "Jupiter", "orbit_au": 5.2}],
        "paths": [{"label": "Voyager 1", "via": ["Jupiter"], "exit_angle_deg": 35}],
        "year_from": 1977, "year_to": 2012,
    },
    "word_grid": {
        "type": "word_grid", "words": ["Hello", "Bonjour", "Namaste"],
        "columns": 3, "highlight": ["Namaste"],
    },
    "waveform_reveal": {"type": "waveform_reveal", "label": "116 images"},
    "annotated_image": {
        "type": "annotated_image",
        "annotations": [{"x": 0.3, "y": 0.7, "r": 0.12, "label": "Pulsar map"}],
    },
    "timeline": {
        "type": "timeline",
        "events": [{"year": 1977, "label": "Launch"}, {"year": "2012", "label": "Interstellar"}],
        "highlight_index": 1,
    },
}

IMAGE_TYPES = {"waveform_reveal", "annotated_image"}


def _cut(diagram: dict | None, **extra) -> dict:
    cut = {
        "id": "d1", "type": "diagram", "source": "",
        "in_seconds": 0, "out_seconds": 4,
    }
    if diagram is not None:
        cut["diagram"] = diagram
    cut.update(extra)
    return cut


def _adapt(*cuts: dict) -> list[dict]:
    return VideoCompose._cuts_to_cinematic_scenes(list(cuts))


@pytest.mark.parametrize("kind", sorted(DIAGRAMS))
def test_each_diagram_type_maps_to_a_diagram_scene(kind: str) -> None:
    diagram = copy.deepcopy(DIAGRAMS[kind])
    source = "cover.jpg" if kind in IMAGE_TYPES else ""

    (scene,) = _adapt(_cut(diagram, source=source))

    assert scene["kind"] == "diagram"
    assert scene["diagram"] == DIAGRAMS[kind]
    assert scene["startSeconds"] == 0.0
    assert scene["durationSeconds"] == 4.0
    if kind in IMAGE_TYPES:
        assert scene["src"] == "cover.jpg"
    else:
        assert "src" not in scene


def test_diagram_scene_copies_label_and_source_name() -> None:
    (scene,) = _adapt(_cut(
        DIAGRAMS["counter"], label="Distance today", source_name="NASA JPL",
    ))

    assert scene["label"] == "Distance today"
    assert scene["sourceName"] == "NASA JPL"


def test_diagram_scene_does_not_alias_the_cut() -> None:
    cut = _cut(copy.deepcopy(DIAGRAMS["word_grid"]))
    (scene,) = _adapt(cut)
    scene["diagram"]["words"].append("Hola")

    assert cut["diagram"]["words"] == ["Hello", "Bonjour", "Namaste"]


def test_diagram_scenes_continue_the_sequential_timeline() -> None:
    scenes = _adapt(
        {"id": "v1", "source": "clip.mp4", "in_seconds": 2, "out_seconds": 5},
        _cut(DIAGRAMS["timeline"], id="d2", in_seconds=0, out_seconds=5),
    )

    assert scenes[1]["kind"] == "diagram"
    assert scenes[1]["startSeconds"] == 3.0
    assert scenes[1]["durationSeconds"] == 5.0


def test_image_source_on_a_non_image_diagram_is_passed_as_backdrop() -> None:
    (scene,) = _adapt(_cut(DIAGRAMS["counter"], source="stars.png"))

    assert scene["kind"] == "diagram"
    assert scene["src"] == "stars.png"


def test_video_source_on_a_diagram_is_dropped_with_a_warning() -> None:
    cut = _cut(DIAGRAMS["counter"], source="clip.mp4")
    (scene,) = _adapt(cut)

    assert scene["kind"] == "diagram"
    assert "src" not in scene
    warnings = VideoCompose._diagram_warnings([cut])
    assert len(warnings) == 1 and "image" in warnings[0]


@pytest.mark.parametrize(
    "diagram",
    [
        {"type": "pie_of_doom", "slices": [1, 2]},
        {"type": ""},
        None,
        "counter",
        {"type": "counter"},  # no `to`
        {"type": "counter", "to": "lots"},
        {"type": "word_grid", "words": []},
        {"type": "timeline", "events": "1977"},
        {"type": "signal_travel", "from_label": "Voyager 1"},
        {"type": "solar_map", "bodies": []},
    ],
)
def test_unusable_diagram_falls_back_to_a_title_card(diagram) -> None:
    cut = _cut(diagram, text="Its signal takes a day to reach us")
    if diagram is None:
        cut.pop("diagram", None)

    (scene,) = _adapt(cut)

    assert scene["kind"] == "title"
    assert scene["text"] == "Its signal takes a day to reach us"
    warnings = VideoCompose._diagram_warnings([cut])
    assert len(warnings) == 1
    assert "d1" in warnings[0]


def test_fallback_title_uses_label_when_there_is_no_text() -> None:
    (scene,) = _adapt(_cut({"type": "mystery"}, label="Greetings in 55 languages"))

    assert scene["kind"] == "title"
    assert scene["text"] == "Greetings in 55 languages"


def test_image_diagram_without_an_image_falls_back() -> None:
    cut = _cut(DIAGRAMS["annotated_image"], label="The cover")
    (scene,) = _adapt(cut)

    assert scene["kind"] == "title"
    assert VideoCompose._diagram_warnings([cut])


def test_waveform_reveal_without_an_image_still_renders_the_waveform() -> None:
    (scene,) = _adapt(_cut(DIAGRAMS["waveform_reveal"]))

    assert scene["kind"] == "diagram"
    assert "src" not in scene


def test_valid_diagrams_produce_no_warnings() -> None:
    cuts = [
        _cut(copy.deepcopy(d), id=k, source="a.jpg" if k in IMAGE_TYPES else "")
        for k, d in DIAGRAMS.items()
    ]
    cuts.append({"id": "v", "source": "clip.mp4", "in_seconds": 0, "out_seconds": 1})

    assert VideoCompose._diagram_warnings(cuts) == []


def test_diagram_type_is_case_insensitive_on_the_cut() -> None:
    (scene,) = _adapt(_cut(DIAGRAMS["timeline"], type="Diagram"))

    assert scene["kind"] == "diagram"


def test_media_staging_includes_diagram_image_src(tmp_path: Path) -> None:
    image = tmp_path / "cover.jpg"
    image.write_bytes(b"\xff\xd8\xff")
    scenes = _adapt(_cut(DIAGRAMS["annotated_image"], source=str(image)))
    props = {"scenes": scenes}
    public_dir = tmp_path / "public"

    staged = VideoCompose._stage_remotion_media(props, public_dir)

    assert staged == 1
    staged_name = props["scenes"][0]["src"]
    assert staged_name.endswith("-cover.jpg")
    assert (public_dir / staged_name).is_file()
    # The diagram payload itself is left alone.
    assert props["scenes"][0]["diagram"] == DIAGRAMS["annotated_image"]


def _edit(cut: dict) -> dict:
    return {"version": "1.0", "render_runtime": "remotion", "cuts": [cut]}


@pytest.mark.parametrize("kind", sorted(DIAGRAMS))
def test_schema_accepts_every_diagram_type(kind: str) -> None:
    validate_artifact("edit_decisions", _edit(_cut(
        copy.deepcopy(DIAGRAMS[kind]), label="caption", source_name="NASA",
    )))


def test_schema_rejects_an_unknown_diagram_type() -> None:
    with pytest.raises(jsonschema.ValidationError):
        validate_artifact("edit_decisions", _edit(_cut({"type": "pie_of_doom"})))


def test_schema_requires_a_diagram_type() -> None:
    with pytest.raises(jsonschema.ValidationError):
        validate_artifact("edit_decisions", _edit(_cut({"words": ["Hello"]})))


def test_diagram_cuts_count_as_motion_not_stills() -> None:
    promise = DeliveryPromise.from_dict({"promise_type": "motion_led", "motion_required": True})
    cuts = [_cut(DIAGRAMS["counter"], id=f"d{i}") for i in range(3)]
    cuts.append(_cut(DIAGRAMS["annotated_image"], id="img", source="cover.jpg"))

    result = promise.validate_cuts(cuts)

    assert result["motion_ratio"] == 1.0


def test_renderer_declares_and_dispatches_the_diagram_scene() -> None:
    types_src = (REPO_ROOT / "remotion-composer/src/cinematic/types.ts").read_text(
        encoding="utf-8"
    )
    renderer_src = (REPO_ROOT / "remotion-composer/src/CinematicRenderer.tsx").read_text(
        encoding="utf-8"
    )
    diagrams_dir = REPO_ROOT / "remotion-composer/src/cinematic/diagrams"

    assert 'kind: "diagram";' in types_src
    assert "CinematicDiagramScene" in types_src
    assert 'scene.kind === "diagram"' in renderer_src
    assert "<DiagramScene" in renderer_src
    for name in (
        "DiagramScene.tsx", "Counter.tsx", "SignalTravel.tsx", "SolarMap.tsx",
        "WordGrid.tsx", "WaveformReveal.tsx", "AnnotatedImage.tsx", "Timeline.tsx",
    ):
        assert (diagrams_dir / name).is_file(), name


def test_remotion_render_reports_diagram_fallbacks(monkeypatch, tmp_path: Path) -> None:
    output = tmp_path / "render.mp4"
    captured: dict = {}

    def fake_run_command(self, command, **kwargs):
        import json

        props_arg = next(arg for arg in command if arg.startswith("--props="))
        captured["props"] = json.loads(Path(props_arg.split("=", 1)[1]).read_text())
        output.write_bytes(b"rendered")

    monkeypatch.setattr(VideoCompose, "run_command", fake_run_command)

    result = VideoCompose()._remotion_render({
        "edit_decisions": {
            "renderer_family": "documentary-montage",
            "cuts": [
                _cut(copy.deepcopy(DIAGRAMS["counter"]), id="ok"),
                _cut({"type": "pie_of_doom"}, id="bad", text="Fallback line"),
            ],
        },
        "output_path": str(output),
    })

    assert result.success, result.error
    kinds = [s["kind"] for s in captured["props"]["scenes"]]
    assert kinds == ["diagram", "title"]
    assert len(result.data["diagram_warnings"]) == 1
    assert "bad" in result.data["diagram_warnings"][0]
    assert "pie_of_doom" in result.data["diagram_warnings"][0]


def test_remotion_render_without_diagram_problems_reports_none(monkeypatch, tmp_path: Path) -> None:
    output = tmp_path / "render.mp4"
    monkeypatch.setattr(
        VideoCompose, "run_command",
        lambda self, command, **kwargs: output.write_bytes(b"rendered"),
    )

    result = VideoCompose()._remotion_render({
        "edit_decisions": {
            "renderer_family": "documentary-montage",
            "cuts": [_cut(copy.deepcopy(DIAGRAMS["timeline"]))],
        },
        "output_path": str(output),
    })

    assert result.success, result.error
    assert "diagram_warnings" not in result.data
