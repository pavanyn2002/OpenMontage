"""edit_decisions.audio.music must reach the Remotion composition.

Regression coverage for issues #937 / #575: a schema-valid music bed declared
by asset_id was never resolved, so documentary-montage rendered silent while
video_compose reported success.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tools.video.video_compose import VideoCompose


@pytest.fixture
def media(tmp_path) -> dict[str, Path]:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    music = tmp_path / "bed.mp3"
    music.write_bytes(b"music")
    return {"clip": clip, "music": music, "output": tmp_path / "out" / "final.mp4"}


@pytest.fixture
def captured(monkeypatch) -> dict[str, Any]:
    """Run _render with Remotion stubbed out; capture the props it would get."""
    state: dict[str, Any] = {"calls": 0}

    def fake_run_command(self, command, **kwargs):
        state["calls"] += 1
        props_arg = next(arg for arg in command if arg.startswith("--props="))
        state["props"] = json.loads(Path(props_arg.split("=", 1)[1]).read_text())
        public_arg = next((a for a in command if a.startswith("--public-dir=")), None)
        state["public_dir"] = Path(public_arg.split("=", 1)[1]) if public_arg else None
        music_src = (state["props"].get("music") or {}).get("src") or (
            (state["props"].get("audio") or {}).get("music") or {}
        ).get("src")
        if music_src and state["public_dir"] is not None:
            state["music_staged"] = (state["public_dir"] / music_src).is_file()
        output = Path(command[command.index("render") + 3])
        output.write_bytes(b"rendered")

    monkeypatch.setattr(VideoCompose, "run_command", fake_run_command)
    monkeypatch.setattr(VideoCompose, "_remotion_available", lambda self: True)
    monkeypatch.setattr(
        VideoCompose,
        "_run_final_review",
        lambda self, *args, **kwargs: {"status": "pass", "issues_found": []},
    )
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    return state


def _render(media, renderer_family: str, audio: dict | None, extra: dict | None = None):
    edit_decisions: dict[str, Any] = {
        "version": "1.0",
        "render_runtime": "remotion",
        "renderer_family": renderer_family,
        "cuts": [
            {"id": "c1", "source": "asset_clip", "in_seconds": 0, "out_seconds": 4,
             "reason": "opening"},
        ],
        **(extra or {}),
    }
    if audio is not None:
        edit_decisions["audio"] = audio
    asset_manifest = {
        "version": "1.0",
        "assets": [
            {"id": "asset_clip", "type": "video", "path": str(media["clip"])},
            {"id": "asset_music_bed", "type": "music", "path": str(media["music"])},
        ],
    }
    return VideoCompose().execute({
        "operation": "render",
        "edit_decisions": edit_decisions,
        "asset_manifest": asset_manifest,
        "output_path": str(media["output"]),
    })


MUSIC = {
    "music": {
        "asset_id": "asset_music_bed",
        "volume": 0.6,
        "fade_in_seconds": 1.0,
        "fade_out_seconds": 4.0,
        "ducking": False,
    }
}


def test_documentary_montage_music_bed_reaches_cinematic_renderer(media, captured):
    result = _render(media, "documentary-montage", MUSIC)

    assert result.success, result.error
    music = captured["props"]["music"]
    assert music["volume"] == 0.6
    assert music["fadeInSeconds"] == 1.0
    assert music["fadeOutSeconds"] == 4.0
    assert captured["music_staged"] is True
    assert result.data["music_mixed"] is True


def test_explainer_music_bed_reaches_audio_layer(media, captured):
    result = _render(media, "explainer-data", MUSIC)

    assert result.success, result.error
    music = captured["props"]["audio"]["music"]
    assert music["volume"] == 0.6
    assert music["fadeInSeconds"] == 1.0
    assert music["fadeOutSeconds"] == 4.0
    assert captured["music_staged"] is True


def test_unknown_music_asset_fails_before_rendering(media, captured):
    audio = {"music": {**MUSIC["music"], "asset_id": "asset_missing"}}

    result = _render(media, "documentary-montage", audio)

    assert not result.success
    assert "asset_missing" in result.error
    assert captured["calls"] == 0


def test_render_without_music_reports_no_music(media, captured):
    result = _render(media, "documentary-montage", None)

    assert result.success, result.error
    assert "music" not in captured["props"]
    assert result.data["music_mixed"] is False


def test_legacy_top_level_music_without_src_does_not_block_mapping(media, captured):
    legacy = {"asset_id": "asset_music_bed", "volume": 0.6}

    result = _render(media, "documentary-montage", MUSIC, extra={"music": legacy})

    assert result.success, result.error
    assert captured["props"]["music"]["src"]
    assert captured["music_staged"] is True


def test_stale_music_asset_does_not_block_ffmpeg_render(media, monkeypatch):
    audio = {"music": {**MUSIC["music"], "asset_id": "asset_missing"}}
    edit_decisions = {
        "version": "1.0",
        "render_runtime": "ffmpeg",
        "renderer_family": "documentary-montage",
        "cuts": [{"id": "c1", "source": "asset_clip", "in_seconds": 0, "out_seconds": 4}],
        "audio": audio,
    }
    monkeypatch.setattr(
        VideoCompose, "_render_via_ffmpeg",
        lambda self, **kwargs: __import__("tools.base_tool", fromlist=["ToolResult"]).ToolResult(
            success=True, data={}
        ),
    )

    result = VideoCompose().execute({
        "operation": "render",
        "edit_decisions": edit_decisions,
        "asset_manifest": {"version": "1.0", "assets": [
            {"id": "asset_clip", "type": "video", "path": str(media["clip"])},
        ]},
        "output_path": str(media["output"]),
    })

    assert result.success, result.error


def test_external_audio_mix_does_not_claim_composition_music(media, captured, monkeypatch):
    mix = media["music"].with_name("mix.wav")
    mix.write_bytes(b"mix")
    monkeypatch.setattr(
        VideoCompose, "_mux_external_audio",
        lambda self, video, audio: __import__("tools.base_tool", fromlist=["ToolResult"]).ToolResult(
            success=True, data={}
        ),
    )
    edit = {
        "version": "1.0", "render_runtime": "remotion", "renderer_family": "documentary-montage",
        "cuts": [{"id": "c1", "source": "asset_clip", "in_seconds": 0, "out_seconds": 4,
                  "reason": "opening"}],
        "audio": MUSIC,
    }

    result = VideoCompose().execute({
        "operation": "render",
        "edit_decisions": edit,
        "asset_manifest": {"version": "1.0", "assets": [
            {"id": "asset_clip", "type": "video", "path": str(media["clip"])},
            {"id": "asset_music_bed", "type": "music", "path": str(media["music"])},
        ]},
        "output_path": str(media["output"]),
        "audio_path": str(mix),
    })

    assert result.success, result.error
    assert "music_mixed" not in result.data
    assert result.data["has_mixed_audio"] is True


def test_authored_cinematic_music_prop_is_left_alone(media, captured):
    authored = {"src": str(media["music"]), "volume": 0.25}

    result = _render(media, "documentary-montage", MUSIC, extra={"music": authored})

    assert result.success, result.error
    assert captured["props"]["music"]["volume"] == 0.25


def test_pre_compose_validation_accepts_a_full_scene_plan_artifact(monkeypatch):
    """The compose skill passes the scene_plan artifact (a dict with scenes);
    the slideshow-risk check must score its scenes, not silently skip."""
    import lib.slideshow_risk as slideshow_risk

    seen = {}

    def fake_score(scenes, *args, **kwargs):
        seen["scenes"] = scenes
        return {"verdict": "pass", "average": 1.0}

    monkeypatch.setattr(slideshow_risk, "score_slideshow_risk", fake_score)
    artifact = {"version": "1.0", "scenes": [{"id": "s1", "type": "broll"}]}

    result = VideoCompose()._pre_compose_validation(
        {"renderer_family": "documentary-montage"}, [], artifact
    )

    assert result is None
    assert seen["scenes"] == artifact["scenes"]
