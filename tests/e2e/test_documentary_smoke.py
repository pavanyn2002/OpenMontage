"""Offline end-to-end smoke test for the researched-documentary compose path.

Generates everything with ffmpeg in tmp_path (three test-pattern clips, a
sine "narration", a sine "music" bed), mixes them with the real
``audio_mixer`` full_mix, renders with the real ``video_compose`` render
operation on the ``ffmpeg`` runtime, then scores the resulting fake project
with the documentary scorecard.

No network, no node, no paid providers. Skips cleanly without ffmpeg/ffprobe.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from lib.eval.documentary_scorecard import score_project
from schemas.artifacts import validate_artifact
from tools.audio.audio_mixer import AudioMixer
from tools.video.video_compose import VideoCompose

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for the documentary smoke test",
)

CLIP_SECONDS = 4.0
CUT_LENGTHS = (4.0, 4.0, 3.0)
NARRATION_SECONDS = sum(CUT_LENGTHS)  # 11s: the picture is cut to the voice
WIDTH, HEIGHT = 1280, 720
CLIP_SOURCES = ("testsrc2", "smptehdbars", "rgbtestsrc")


# ---------------------------------------------------------------- fixtures


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        check=True,
        timeout=60,
    )


def _probe(path: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(proc.stdout)


def _make_clip(path: Path, source: str) -> None:
    _ffmpeg(
        "-f", "lavfi",
        "-i", f"{source}=size={WIDTH}x{HEIGHT}:rate=30:duration={CLIP_SECONDS}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        str(path),
    )


def _make_tone(path: Path, frequency: int, seconds: float, volume: float) -> None:
    _ffmpeg(
        "-f", "lavfi",
        "-i", f"sine=frequency={frequency}:duration={seconds}:sample_rate=48000",
        "-af", f"volume={volume}",
        str(path),
    )


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    project = tmp_path_factory.mktemp("projects") / "smoke-doc"
    (project / "assets" / "video").mkdir(parents=True)
    (project / "assets" / "audio").mkdir(parents=True)
    (project / "renders").mkdir()

    clips = []
    for i, source in enumerate(CLIP_SOURCES, start=1):
        clip = project / "assets" / "video" / f"clip{i}.mp4"
        _make_clip(clip, source)
        clips.append(clip)

    narration = project / "assets" / "audio" / "narration_ch1.wav"
    music = project / "assets" / "audio" / "music_bed.wav"
    _make_tone(narration, 440, NARRATION_SECONDS, 0.8)
    _make_tone(music, 220, NARRATION_SECONDS, 0.5)

    return {"project": project, "clips": clips, "narration": narration, "music": music}


# ---------------------------------------------------------------- artifacts


def _asset_manifest(media: dict) -> dict:
    footage = [
        {
            "id": f"clip{i}",
            "type": "video",
            "path": str(clip),
            "source_tool": "direct_clip_search",
            "scene_id": f"sc{i}",
            "subtype": "stock",
            "provider": "test-pattern",
            "license": "CC0",
            "original_url": f"https://example.org/clip{i}",
            "duration_seconds": CLIP_SECONDS,
            "quality_score": 0.8,
            "generation_summary": "Generated test pattern standing in for stock footage",
        }
        for i, clip in enumerate(media["clips"], start=1)
    ]
    return {
        "version": "1.0",
        "assets": [
            {
                "id": "narr_ch1",
                "type": "narration",
                "path": str(media["narration"]),
                "source_tool": "tts_selector",
                "scene_id": "ch1",
                "duration_seconds": NARRATION_SECONDS,
            },
            *footage,
            {
                "id": "music_bed",
                "type": "music",
                "path": str(media["music"]),
                "source_tool": "music_library",
                "scene_id": "global",
                "license": "CC0",
                "duration_seconds": NARRATION_SECONDS,
            },
        ],
        "metadata": {
            "narration_total_seconds": NARRATION_SECONDS,
            "footage_stats": {
                "stock_seconds": NARRATION_SECONDS,
                "still_seconds": 0.0,
                "text_card_seconds": 0.0,
                "generated_seconds": 0.0,
                "generated_cap_seconds": 2.0,
            },
        },
    }


def _scene_plan() -> dict:
    shots = [
        ("establishing", "pan_right", "establish_context", "Where the story takes place"),
        ("medium", "dolly_in", "introduce_subject", "The subject the narration names"),
        ("close_up", "handheld", "evidence", "Detail that backs up the claim"),
    ]
    scenes = []
    start = 0.0
    for i, ((size, move, role, intent), length) in enumerate(zip(shots, CUT_LENGTHS), start=1):
        scenes.append(
            {
                "id": f"sc{i}",
                "type": "broll",
                "description": f"Shot {i}: {intent.lower()}",
                "start_seconds": start,
                "end_seconds": start + length,
                "shot_language": {"shot_size": size, "camera_movement": move},
                "shot_intent": intent,
                "narrative_role": role,
                "information_role": intent,
            }
        )
        start += length
    return {"version": "1.0", "scenes": scenes}


def _edit_decisions() -> dict:
    cuts = []
    position = 0.0
    for i, length in enumerate(CUT_LENGTHS, start=1):
        cuts.append(
            {
                "id": f"cut{i}",
                "source": f"clip{i}",
                "in_seconds": 0.0,
                "out_seconds": length,
                "reason": f"sc{i} footage under narration {position:.1f}-{position + length:.1f}s",
            }
        )
        position += length
    return {
        "version": "1.0",
        "cuts": cuts,
        "renderer_family": "documentary-montage",
        "render_runtime": "ffmpeg",
        "audio": {
            "narration": {"segments": [{"asset_id": "narr_ch1", "start_seconds": 0.0}]},
            "music": {"asset_id": "music_bed", "volume": 0.3, "fade_in_seconds": 1.0, "fade_out_seconds": 2.0},
        },
        "metadata": {
            "target_duration_seconds": NARRATION_SECONDS,
            "compose_target": {"width": WIDTH, "height": HEIGHT, "fit": "pad"},
            "chapters": [{"id": "ch1", "first_cut": "cut1", "last_cut": "cut3"}],
        },
    }


def _write_checkpoint(project: Path, stage: str, artifacts: dict, timestamp: str) -> None:
    payload = {
        "version": "1.0",
        "project_id": project.name,
        "pipeline_type": "researched-documentary",
        "stage": stage,
        "status": "completed",
        "timestamp": timestamp,
        "artifacts": artifacts,
    }
    (project / f"checkpoint_{stage}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- the test


def test_documentary_compose_renders_and_scores(media: dict) -> None:
    project: Path = media["project"]
    asset_manifest = _asset_manifest(media)
    scene_plan = _scene_plan()
    edit_decisions = _edit_decisions()
    for name, artifact in (
        ("asset_manifest", asset_manifest),
        ("scene_plan", scene_plan),
        ("edit_decisions", edit_decisions),
    ):
        validate_artifact(name, artifact)

    # Step 1 of the compose-director: one narration + music mix for the film.
    mix_path = project / "renders" / "final_mix.wav"
    mix = AudioMixer().execute(
        {
            "operation": "full_mix",
            "tracks": [
                {"path": str(media["narration"]), "role": "speech", "start_seconds": 0.0},
                {"path": str(media["music"]), "role": "music", "volume": 0.6},
            ],
            "ducking": {"enabled": True, "music_volume_during_speech": 0.15},
            "normalize": True,
            "target_duration": NARRATION_SECONDS,
            "output_path": str(mix_path),
        }
    )
    assert mix.success, mix.error

    # Step 3: render. video_compose's pre-compose gate reads a list of scenes.
    output = project / "renders" / "final.mp4"
    result = VideoCompose().execute(
        {
            "operation": "render",
            "edit_decisions": edit_decisions,
            "asset_manifest": asset_manifest,
            "scene_plan": scene_plan["scenes"],
            "proposal_packet": {"production_plan": {"render_runtime": "ffmpeg"}},
            "audio_path": str(mix_path),
            "output_path": str(output),
            "preset": "ultrafast",
        }
    )
    assert result.success, result.error

    probe = _probe(output)
    stream_types = {s["codec_type"] for s in probe["streams"]}
    assert {"video", "audio"} <= stream_types
    rendered = float(probe["format"]["duration"])
    assert abs(rendered - NARRATION_SECONDS) <= 1.0, rendered

    final_review = result.data["final_review"]
    assert final_review["status"] == "pass", final_review.get("issues_found")
    validate_artifact("final_review", final_review)

    render_report = {
        "version": "1.0",
        "outputs": [
            {
                "path": "renders/final.mp4",
                "format": "mp4",
                "resolution": f"{WIDTH}x{HEIGHT}",
                "duration_seconds": round(rendered, 2),
            }
        ],
        "render_grammar": "documentary-montage",
    }
    validate_artifact("render_report", render_report)

    _write_checkpoint(project, "assets", {"asset_manifest": asset_manifest}, "2026-01-01T00:00:00+00:00")
    _write_checkpoint(
        project,
        "compose",
        {"render_report": render_report, "final_review": final_review},
        "2026-01-01T00:05:00+00:00",
    )
    (project / "cost_log.json").write_text(
        json.dumps({"version": "1.0", "budget_spent_usd": 0.0, "entries": []}), encoding="utf-8"
    )

    scorecard = score_project(project)
    metrics = scorecard["metrics"]

    assert metrics["render_success"] is True
    assert metrics["duration_error_seconds"] is not None
    assert metrics["duration_error_seconds"] <= 1.0
    assert metrics["generated_ratio"] == 0.0
    assert metrics["clip_match_mean"] == pytest.approx(0.8)
    assert metrics["wall_time_seconds"] == pytest.approx(300.0)
    assert scorecard["thresholds"]["render_success"]["passed"] is True
    assert scorecard["thresholds"]["duration_error_seconds"]["passed"] is True
    assert scorecard["overall"] is not None and scorecard["overall"] > 8.0
