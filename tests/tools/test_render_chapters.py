"""video_compose operation=render_chapters: per-chapter renders, resume, assembly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tools.base_tool import ToolResult
from tools.video import chapter_render
from tools.video.video_compose import VideoCompose


@pytest.fixture
def project(tmp_path) -> dict[str, Any]:
    clips = {}
    for name in ("a", "b", "c", "d"):
        clip = tmp_path / "assets" / f"{name}.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(name.encode() * 10)
        clips[name] = clip
    mix = tmp_path / "final_mix.wav"
    mix.write_bytes(b"mix")
    subs = tmp_path / "captions.srt"
    subs.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n")
    return {"root": tmp_path, "clips": clips, "mix": mix, "subs": subs,
            "output": tmp_path / "renders" / "final.mp4"}


def _edit_decisions() -> dict[str, Any]:
    return {
        "version": "1.0",
        "render_runtime": "remotion",
        "renderer_family": "documentary-montage",
        "cuts": [
            {"id": "c0", "type": "text_card", "text": "Chapter One", "source": "",
             "in_seconds": 0, "out_seconds": 3.5, "reason": "title"},
            {"id": "c1", "source": "asset_a", "in_seconds": 1, "out_seconds": 6, "reason": "one"},
            {"id": "c2", "source": "asset_b", "in_seconds": 0, "out_seconds": 3, "speed": 0.75,
             "reason": "two"},
            {"id": "c3", "source": "asset_c", "in_seconds": 2, "out_seconds": 7, "reason": "three"},
            {"id": "c4", "source": "asset_d", "in_seconds": 0, "out_seconds": 6, "reason": "four"},
        ],
        "audio": {"music": {"asset_id": "asset_music", "volume": 0.6}},
        "subtitles": {"enabled": True, "source": "captions.srt"},
        "metadata": {"chapters": [
            {"id": "ch1", "title": "One", "first_cut": 0, "last_cut": 2},
            {"id": "ch2", "title": "Two", "first_cut": 3, "last_cut": 4},
        ]},
    }


def _manifest(project) -> dict[str, Any]:
    return {"version": "1.0", "assets": [
        {"id": f"asset_{k}", "type": "video", "path": str(v)} for k, v in project["clips"].items()
    ]}


EXPECTED = {"ch1": 3.5 + 5 + 4.0, "ch2": 5 + 6}


class Renderer:
    """Stub for VideoCompose._render: records calls, writes outputs, can fail."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_chapters: dict[str, int] = {}  # chapter id -> failures remaining
        self.durations: dict[str, float] = {}

    def __call__(self, tool, inputs):
        self.calls.append(inputs)
        out = Path(inputs["output_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        if self.fail_chapters.get(out.stem, 0) > 0:
            self.fail_chapters[out.stem] -= 1
            return ToolResult(success=False, error=f"boom {out.stem}")
        out.write_bytes(b"rendered")
        cuts = inputs["edit_decisions"]["cuts"]
        self.durations[str(out)] = sum(
            (c["out_seconds"] - c["in_seconds"]) / c.get("speed", 1.0) for c in cuts
        )
        return ToolResult(success=True, data={"output": str(out), "final_review_status": "pass"})

    @property
    def chapter_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["edit_decisions"]["render_runtime"] != "ffmpeg"]

    @property
    def assembly_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["edit_decisions"]["render_runtime"] == "ffmpeg"]


@pytest.fixture
def renderer(monkeypatch) -> Renderer:
    stub = Renderer()
    monkeypatch.setattr(VideoCompose, "_render", lambda self, inputs: stub(self, inputs))
    monkeypatch.setattr(chapter_render, "probe_duration",
                        lambda path: stub.durations.get(str(Path(path))))
    return stub


def _run(project, edit_decisions=None, **extra) -> ToolResult:
    return VideoCompose().execute({
        "operation": "render_chapters",
        "edit_decisions": edit_decisions or _edit_decisions(),
        "asset_manifest": _manifest(project),
        "output_path": str(project["output"]),
        "audio_path": str(project["mix"]),
        "subtitle_path": str(project["subs"]),
        "scene_plan": [{"id": "s1", "type": "broll"}],
        "script_text": "One two three four.",
        "profile": "youtube_landscape",
        "remotion_timeout_ms": 600000,
        **extra,
    })


def test_operation_is_declared_in_schema():
    assert "render_chapters" in VideoCompose.input_schema["properties"]["operation"]["enum"]


def test_all_chapters_render_then_assemble(project, renderer):
    result = _run(project)

    assert result.success, result.error
    chapter_dir = project["output"].parent / "chapters"
    assert [Path(c["output_path"]) for c in renderer.chapter_calls] == [
        chapter_dir / "ch1.mp4", chapter_dir / "ch2.mp4",
    ]
    first = renderer.chapter_calls[0]
    assert [c["id"] for c in first["edit_decisions"]["cuts"]] == ["c0", "c1", "c2"]
    for call in renderer.chapter_calls:
        assert "audio_path" not in call and "subtitle_path" not in call
        # The whole plan, so the slideshow gate judges the film, not one chapter.
        assert call["scene_plan"] == [{"id": "s1", "type": "broll"}]
        assert "script_text" not in call
        assert call["operation"] == "render"
        assert "audio" not in call["edit_decisions"]
        assert "subtitles" not in call["edit_decisions"]
        assert call["remotion_timeout_ms"] == 600000
        assert call["profile"] == "youtube_landscape"

    [assembly] = renderer.assembly_calls
    ed = assembly["edit_decisions"]
    assert ed["renderer_family"] == "documentary-montage"
    assert [c["source"] for c in ed["cuts"]] == [str(chapter_dir / "ch1.mp4"), str(chapter_dir / "ch2.mp4")]
    assert [c["in_seconds"] for c in ed["cuts"]] == [0, 0]
    assert [c["out_seconds"] for c in ed["cuts"]] == pytest.approx([EXPECTED["ch1"], EXPECTED["ch2"]])
    assert assembly["audio_path"] == str(project["mix"])
    assert assembly["subtitle_path"] == str(project["subs"])
    assert assembly["scene_plan"] == [{"id": "s1", "type": "broll"}]
    assert assembly["script_text"] == "One two three four."
    assert assembly["output_path"] == str(project["output"])

    statuses = {c["id"]: c["status"] for c in result.data["chapters"]}
    assert statuses == {"ch1": "rendered", "ch2": "rendered"}
    assert result.data["final_review_status"] == "pass"
    manifest = json.loads((chapter_dir / "manifest.json").read_text())
    assert set(manifest["chapters"]) == {"ch1", "ch2"}


def test_resume_skips_unchanged_chapters(project, renderer):
    assert _run(project).success
    renderer.calls.clear()

    result = _run(project)

    assert result.success, result.error
    assert renderer.chapter_calls == []
    assert len(renderer.assembly_calls) == 1
    assert {c["id"]: c["status"] for c in result.data["chapters"]} == {
        "ch1": "skipped", "ch2": "skipped",
    }
    out_seconds = [c["out_seconds"] for c in renderer.assembly_calls[0]["edit_decisions"]["cuts"]]
    assert out_seconds == pytest.approx([EXPECTED["ch1"], EXPECTED["ch2"]])


def test_changed_cut_rerenders_only_that_chapter(project, renderer):
    assert _run(project).success
    renderer.calls.clear()
    edited = _edit_decisions()
    edited["cuts"][4]["out_seconds"] = 5

    result = _run(project, edit_decisions=edited)

    assert result.success, result.error
    assert [Path(c["output_path"]).stem for c in renderer.chapter_calls] == ["ch2"]
    assert {c["id"]: c["status"] for c in result.data["chapters"]} == {
        "ch1": "skipped", "ch2": "rendered",
    }


def test_changed_source_file_rerenders_that_chapter(project, renderer):
    assert _run(project).success
    renderer.calls.clear()
    project["clips"]["a"].write_bytes(b"different and longer content")

    result = _run(project)

    assert result.success, result.error
    assert [Path(c["output_path"]).stem for c in renderer.chapter_calls] == ["ch1"]


def test_missing_chapter_file_is_rerendered(project, renderer):
    assert _run(project).success
    renderer.calls.clear()
    (project["output"].parent / "chapters" / "ch2.mp4").unlink()

    result = _run(project)

    assert result.success, result.error
    assert [Path(c["output_path"]).stem for c in renderer.chapter_calls] == ["ch2"]


def test_failure_is_retried_once(project, renderer):
    renderer.fail_chapters = {"ch1": 1}

    result = _run(project)

    assert result.success, result.error
    assert [Path(c["output_path"]).stem for c in renderer.chapter_calls] == ["ch1", "ch1", "ch2"]
    ch1 = next(c for c in result.data["chapters"] if c["id"] == "ch1")
    assert ch1["status"] == "rendered" and ch1["attempts"] == 2


def test_failure_after_retry_stops_without_assembly(project, renderer):
    renderer.fail_chapters = {"ch1": 2}

    result = _run(project)

    assert not result.success
    assert "ch1" in result.error and "boom ch1" in result.error
    assert renderer.assembly_calls == []
    assert [Path(c["output_path"]).stem for c in renderer.chapter_calls] == ["ch1", "ch1"]
    assert {c["id"]: c["status"] for c in result.data["chapters"]}["ch1"] == "failed"


def test_duration_mismatch_counts_as_failure(project, renderer, monkeypatch):
    monkeypatch.setattr(chapter_render, "probe_duration", lambda path: 1.0)

    result = _run(project)

    assert not result.success
    assert "ch1" in result.error and "duration" in result.error.lower()
    assert renderer.assembly_calls == []
    assert len(renderer.chapter_calls) == 2


def test_chapters_must_cover_cuts_without_overlap(project, renderer):
    bad = _edit_decisions()
    bad["metadata"]["chapters"][1]["first_cut"] = 2

    result = _run(project, edit_decisions=bad)

    assert not result.success
    assert "chapter" in result.error.lower()
    assert renderer.calls == []


def test_missing_chapters_metadata_fails(project, renderer):
    bad = _edit_decisions()
    del bad["metadata"]["chapters"]

    result = _run(project, edit_decisions=bad)

    assert not result.success
    assert "metadata.chapters" in result.error


def test_assembly_failure_is_reported(project, renderer, monkeypatch):
    original = renderer.__call__

    def fail_assembly(tool, inputs):
        if inputs["edit_decisions"]["render_runtime"] == "ffmpeg":
            return ToolResult(success=False, error="concat broke")
        return original(tool, inputs)

    monkeypatch.setattr(VideoCompose, "_render", lambda self, inputs: fail_assembly(self, inputs))

    result = _run(project)

    assert not result.success
    assert "concat broke" in result.error
    assert {c["id"]: c["status"] for c in result.data["chapters"]} == {
        "ch1": "rendered", "ch2": "rendered",
    }


@pytest.mark.parametrize("change", [
    {"crf": 18},
    {"codec": "libx265"},
    {"preset": "slow"},
    {"fps": 60},
    {"quality": "high"},
    {"playbook_name": "noir"},
])
def test_changed_encode_setting_rerenders_all_chapters(project, renderer, change):
    assert _run(project).success
    renderer.calls.clear()

    result = _run(project, **change)

    assert result.success, result.error
    assert sorted(Path(c["output_path"]).stem for c in renderer.chapter_calls) == ["ch1", "ch2"]


def test_changed_edit_level_style_rerenders_all_chapters(project, renderer):
    assert _run(project).success
    renderer.calls.clear()
    edited = _edit_decisions()
    edited["theme"] = "warm-archive"

    result = _run(project, edit_decisions=edited)

    assert sorted(Path(c["output_path"]).stem for c in renderer.chapter_calls) == ["ch1", "ch2"]
