"""TalkingHead render length and fps come from the input video (#433).

The composition was a fixed 9000 frames at 30 fps, and the tool forced
--fps=30 over a clip of any frame rate, using the container duration (which
includes a longer audio track). OffthreadVideo then asked the compositor for
source frames past the clip's last one: "No frame found at position N".
"""

from __future__ import annotations

import json
import subprocess

import pytest

from tools.base_tool import ToolCommandError
from tools.video.remotion_caption_burn import RemotionCaptionBurn

CAPS = [{"word": "hello", "startMs": 0, "endMs": 400}]


def _stream_json(**stream) -> str:
    return json.dumps({"streams": [stream]})


@pytest.fixture
def render(tmp_path, monkeypatch):
    def run(*, format_duration="8.32", stream=None, render_errors=()):
        root = tmp_path / "composer"
        (root / "node_modules").mkdir(parents=True, exist_ok=True)
        source = tmp_path / "clip_with_audio.mp4"
        source.write_bytes(b"v")
        output = tmp_path / "out.mp4"
        renders: list[list[str]] = []
        errors = list(render_errors)

        tool = RemotionCaptionBurn()
        monkeypatch.setattr(tool, "_find_remotion_root", lambda: root)

        def fake_run(cmd, *args, **kwargs):
            if "format=duration" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{format_duration}\n")
            if "stream=width,height" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="1920x1080\n")
            if cmd[0] == "ffprobe":
                return subprocess.CompletedProcess(cmd, 0, stdout=stream or "")
            renders.append(list(cmd))
            if errors:
                raise errors.pop(0)
            output.write_bytes(b"rendered")
            return subprocess.CompletedProcess(cmd, 0, stdout="")

        monkeypatch.setattr(tool, "run_command", fake_run)
        result = tool._render_remotion(str(source), str(output), CAPS, 4, 52, "#22D3EE")
        props_path = root / "public" / "demo-props" / "caption-burn-clip_with_audio.json"
        props = json.loads(props_path.read_text(encoding="utf-8")) if props_path.exists() else None
        return result, props, renders

    return run


def _flag(cmd: list[str], name: str) -> str | None:
    return next((c.split("=", 1)[1] for c in cmd if c.startswith(f"--{name}=")), None)


def test_composition_uses_the_source_frame_rate(render):
    stream = _stream_json(avg_frame_rate="25/1", r_frame_rate="25/1", duration="8.320000", nb_frames="208")

    result, props, renders = render(stream=stream)

    assert result.success, result.error
    assert props["fps"] == 25
    assert props["durationInFrames"] == 208
    assert (props["width"], props["height"]) == (1920, 1080)
    assert _flag(renders[0], "fps") == "25"
    assert _flag(renders[0], "frames") == "0-207"
    assert result.data["total_frames"] == 208
    assert result.data["fps"] == 25


def test_video_stream_shorter_than_container_bounds_the_render(render):
    # Audio runs to 9.0 s but the video stream ends at 8.0 s.
    stream = _stream_json(avg_frame_rate="30/1", duration="8.000000", nb_frames="240")

    _, props, renders = render(format_duration="9.0", stream=stream)

    assert props["durationInFrames"] == 240
    assert _flag(renders[0], "frames") == "0-239"


def test_ntsc_frame_rate_is_kept_fractional(render):
    stream = _stream_json(avg_frame_rate="30000/1001", duration="10.010000", nb_frames="300")

    _, props, renders = render(format_duration="10.01", stream=stream)

    assert props["fps"] == pytest.approx(29.97003, abs=1e-5)
    assert props["durationInFrames"] == 300
    assert _flag(renders[0], "fps") == "29.97003"


def test_never_renders_past_the_last_source_frame(render):
    # 8.3 s at 30 fps = 249 frames; ceil() used to add a frame past the end
    # whenever the duration was not an exact frame multiple.
    stream = _stream_json(avg_frame_rate="30/1", duration="8.316667")

    _, props, renders = render(format_duration="8.316667", stream=stream)

    assert props["durationInFrames"] == 249
    assert _flag(renders[0], "frames") == "0-248"


def test_unreadable_stream_probe_falls_back_to_30fps_container_duration(render):
    result, props, renders = render(format_duration="2.0", stream="not json")

    assert result.success, result.error
    assert props["fps"] == 30
    assert props["durationInFrames"] == 60
    assert _flag(renders[0], "frames") == "0-59"


def test_no_frame_found_retries_once_with_concurrency_1(render):
    stream = _stream_json(avg_frame_rate="25/1", duration="8.32")
    compositor_error = ToolCommandError(
        1, ["npx"], stderr="Compositor error: No frame found at position 5546",
        detail="Compositor error: No frame found at position 5546",
    )

    result, _, renders = render(stream=stream, render_errors=[compositor_error])

    assert result.success, result.error
    assert len(renders) == 2
    assert _flag(renders[0], "concurrency") is None
    assert _flag(renders[1], "concurrency") == "1"
    assert result.data["render_retried_with_concurrency_1"] is True


def test_other_render_errors_are_not_retried(render):
    stream = _stream_json(avg_frame_rate="25/1", duration="8.32")
    other = ToolCommandError(1, ["npx"], stderr="boom", detail="boom")

    with pytest.raises(ToolCommandError):
        render(stream=stream, render_errors=[other])
