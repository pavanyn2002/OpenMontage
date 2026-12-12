"""Remotion render path turns subtitle files into word captions.

Before this, ``render`` accepted ``subtitle_path`` / ``edit_decisions.subtitles``
but the Remotion branch never passed captions to the composition, so the
output silently had none, and the final review then reported them missing.
"""

import json
import subprocess
from pathlib import Path

import pytest

from tools.video.caption_words import (
    json_to_word_captions,
    load_word_captions,
    srt_to_word_captions,
)
from tools.video.video_compose import VideoCompose

SRT = (
    "1\r\n"
    "00:00:00,500 --> 00:00:02,500\r\n"
    "In 1947, the archive\r\n"
    "went silent.\r\n"
    "\r\n"
    "2\r\n"
    "00:00:03,000 --> 00:00:04,200\r\n"
    "Nobody knew why!\r\n"
)
CUE_BOUNDS = [(500, 2500), (3000, 4200)]
CUE_WORDS = [["In", "1947,", "the", "archive", "went", "silent."], ["Nobody", "knew", "why!"]]


# ---------------------------------------------------------------------------
# SRT / JSON -> word captions
# ---------------------------------------------------------------------------


def test_srt_words_keep_text_and_stay_inside_their_cue() -> None:
    words = srt_to_word_captions(SRT)

    assert [w["word"] for w in words] == CUE_WORDS[0] + CUE_WORDS[1]
    offset = 0
    for (start, end), cue_words in zip(CUE_BOUNDS, CUE_WORDS):
        cue = words[offset:offset + len(cue_words)]
        offset += len(cue_words)
        assert cue[0]["startMs"] == start
        assert cue[-1]["endMs"] == end
        for w in cue:
            assert isinstance(w["startMs"], int) and isinstance(w["endMs"], int)
            assert start <= w["startMs"] < w["endMs"] <= end
        # Contiguous inside a cue: each word starts where the previous ended.
        for a, b in zip(cue, cue[1:]):
            assert b["startMs"] == a["endMs"]


def test_srt_cue_ends_break_caption_pages() -> None:
    """A caption page must not mix the end of one cue with the next cue."""
    words = srt_to_word_captions(SRT)
    breaks = [i for i, w in enumerate(words) if w.get("pageBreakAfter")]
    assert breaks == [len(CUE_WORDS[0]) - 1, len(words) - 1]


def test_srt_word_timings_are_monotonic() -> None:
    words = srt_to_word_captions(SRT)
    starts = [w["startMs"] for w in words]
    assert starts == sorted(starts)
    for a, b in zip(words, words[1:]):
        assert b["startMs"] >= a["endMs"]


def test_srt_longer_words_get_more_time() -> None:
    words = srt_to_word_captions(SRT)
    span = {w["word"]: w["endMs"] - w["startMs"] for w in words}
    assert span["archive"] > span["In"]


def test_srt_without_index_lines_and_with_bom() -> None:
    srt = "﻿00:00:01,000 --> 00:00:02,000\nHello there\n\n00:00:02,000 --> 00:00:03,000\nAgain\n"
    words = srt_to_word_captions(srt)
    assert [w["word"] for w in words] == ["Hello", "there", "Again"]
    assert words[0]["startMs"] == 1000 and words[-1]["endMs"] == 3000


def test_srt_garbage_yields_no_words() -> None:
    assert srt_to_word_captions("not a subtitle file") == []
    assert srt_to_word_captions("") == []


def test_json_word_list_in_seconds() -> None:
    words = json_to_word_captions([
        {"word": " Hello", "start": 0.0, "end": 0.42},
        {"word": "world", "start": 0.42, "end": 1.0},
    ])
    assert words == [
        {"word": "Hello", "startMs": 0, "endMs": 420},
        {"word": "world", "startMs": 420, "endMs": 1000},
    ]


def test_json_words_object_and_segments() -> None:
    expected = [{"word": "Hi", "startMs": 100, "endMs": 300}]
    assert json_to_word_captions({"words": [{"word": "Hi", "start": 0.1, "end": 0.3}]}) == expected
    assert json_to_word_captions(
        {"segments": [{"words": [{"word": "Hi", "start": 0.1, "end": 0.3}]}]}
    ) == expected
    # Already-converted caption words pass through.
    assert json_to_word_captions(expected) == expected


def test_load_word_captions_dispatches_on_extension(tmp_path) -> None:
    srt = tmp_path / "subs.srt"
    srt.write_text(SRT, encoding="utf-8")
    js = tmp_path / "words.json"
    js.write_text(json.dumps([{"word": "Hi", "start": 0, "end": 0.5}]), encoding="utf-8")

    assert len(load_word_captions(srt)) == 9
    assert load_word_captions(js) == [{"word": "Hi", "startMs": 0, "endMs": 500}]


# ---------------------------------------------------------------------------
# _remotion_render wiring
# ---------------------------------------------------------------------------


def _render_props(monkeypatch, tmp_path, edit_decisions, **inputs):
    output = tmp_path / "render.mp4"
    seen: dict = {}

    def fake_run_command(self, command, **kwargs):
        props_arg = next(arg for arg in command if arg.startswith("--props="))
        seen.update(json.loads(Path(props_arg.split("=", 1)[1]).read_text()))
        output.write_bytes(b"rendered")

    monkeypatch.setattr("tools.video.video_compose.shutil.which", lambda _n: "npx")
    monkeypatch.setattr(VideoCompose, "run_command", fake_run_command)
    result = VideoCompose()._remotion_render(
        {"edit_decisions": edit_decisions, "output_path": str(output), **inputs}
    )
    assert result.success, result.error
    return seen, result


def _doc_edit(**extra):
    return {
        "renderer_family": "documentary-montage",
        "cuts": [{"id": "t", "source": "", "type": "title", "text": "Hi", "in_seconds": 0, "out_seconds": 5}],
        **extra,
    }


@pytest.fixture
def srt_file(tmp_path):
    path = tmp_path / "narration.srt"
    path.write_text(SRT, encoding="utf-8")
    return path


def test_subtitle_path_becomes_cinematic_captions(monkeypatch, tmp_path, srt_file) -> None:
    props, result = _render_props(monkeypatch, tmp_path, _doc_edit(), subtitle_path=str(srt_file))

    assert props["captions"]["words"] == srt_to_word_captions(SRT)
    assert result.data["captions_rendered"] is True
    assert result.data["caption_word_count"] == 9


def test_edit_decisions_subtitle_source_becomes_captions(monkeypatch, tmp_path, srt_file) -> None:
    props, result = _render_props(
        monkeypatch, tmp_path,
        _doc_edit(subtitles={"enabled": True, "source": str(srt_file)}),
    )
    assert len(props["captions"]["words"]) == 9
    assert result.data["captions_rendered"] is True


def test_json_word_file_source(monkeypatch, tmp_path) -> None:
    words_file = tmp_path / "words.json"
    words_file.write_text(json.dumps({"words": [{"word": "Hi", "start": 0, "end": 0.5}]}), encoding="utf-8")
    props, _ = _render_props(
        monkeypatch, tmp_path,
        _doc_edit(subtitles={"enabled": True, "source": str(words_file)}),
    )
    assert props["captions"] == {"words": [{"word": "Hi", "startMs": 0, "endMs": 500}]}


def test_explicit_captions_prop_wins(monkeypatch, tmp_path, srt_file) -> None:
    explicit = {"words": [{"word": "Mine", "startMs": 0, "endMs": 900}], "fontSize": 60}
    props, result = _render_props(
        monkeypatch, tmp_path, _doc_edit(captions=explicit), subtitle_path=str(srt_file),
    )
    assert props["captions"] == explicit
    assert result.data["captions_rendered"] is True
    assert result.data["caption_word_count"] == 1


def test_explicit_caption_list_is_wrapped_for_cinematic(monkeypatch, tmp_path) -> None:
    words = [{"word": "Mine", "startMs": 0, "endMs": 900}]
    props, _ = _render_props(monkeypatch, tmp_path, _doc_edit(captions=words))
    assert props["captions"] == {"words": words}


def test_subtitles_disabled_means_no_captions(monkeypatch, tmp_path, srt_file) -> None:
    props, result = _render_props(
        monkeypatch, tmp_path,
        _doc_edit(subtitles={"enabled": False, "source": str(srt_file)}),
        subtitle_path=str(srt_file),
    )
    assert "captions" not in props
    assert result.data["captions_rendered"] is False


def test_subtitle_burn_false_means_no_captions(monkeypatch, tmp_path, srt_file) -> None:
    props, result = _render_props(
        monkeypatch, tmp_path, _doc_edit(),
        subtitle_path=str(srt_file), options={"subtitle_burn": False},
    )
    assert "captions" not in props
    assert result.data["captions_rendered"] is False


def test_missing_subtitle_file_is_reported_not_fatal(monkeypatch, tmp_path) -> None:
    props, result = _render_props(
        monkeypatch, tmp_path, _doc_edit(), subtitle_path=str(tmp_path / "missing.srt"),
    )
    assert "captions" not in props
    assert result.data["captions_rendered"] is False
    assert "missing.srt" in result.data["caption_warning"]


def test_explainer_receives_flat_caption_list(monkeypatch, tmp_path, srt_file) -> None:
    props, result = _render_props(
        monkeypatch, tmp_path,
        {"renderer_family": "explainer-data", "cuts": []},
        subtitle_path=str(srt_file),
    )
    assert props["captions"] == srt_to_word_captions(SRT)
    assert result.data["captions_rendered"] is True


def test_caption_props_still_pass_through(monkeypatch, tmp_path, srt_file) -> None:
    style = {"fontSize": 40}
    props, _ = _render_props(
        monkeypatch, tmp_path,
        _doc_edit(subtitles={"enabled": True, "source": str(srt_file), "caption_props": style}),
    )
    assert props["captionProps"] == style
    assert len(props["captions"]["words"]) == 9


# ---------------------------------------------------------------------------
# render -> final review wiring
# ---------------------------------------------------------------------------


def test_render_forwards_subtitle_path_and_tells_final_review(monkeypatch, tmp_path, srt_file) -> None:
    output = tmp_path / "out" / "render.mp4"
    seen: dict = {}

    def fake_run_command(self, command, **kwargs):
        props_arg = next(arg for arg in command if arg.startswith("--props="))
        seen["props"] = json.loads(Path(props_arg.split("=", 1)[1]).read_text())
        output.write_bytes(b"rendered")

    def fake_final_review(self, output_path, edit_decisions=None, proposal_packet=None, **kwargs):
        seen["review_kwargs"] = kwargs
        return {"status": "pass", "issues_found": []}

    monkeypatch.setattr("tools.video.video_compose.shutil.which", lambda _n: "npx")
    monkeypatch.setattr(VideoCompose, "_remotion_available", lambda self: True)
    monkeypatch.setattr(VideoCompose, "run_command", fake_run_command)
    monkeypatch.setattr(VideoCompose, "_run_final_review", fake_final_review)

    result = VideoCompose().execute({
        "operation": "render",
        "edit_decisions": {
            "version": "1.0",
            "render_runtime": "remotion",
            "renderer_family": "documentary-montage",
            "cuts": [{"id": "t", "source": "", "type": "title", "text": "Hi", "in_seconds": 0, "out_seconds": 5}],
            "subtitles": {"enabled": True},
        },
        "asset_manifest": {"version": "1.0", "assets": []},
        "output_path": str(output),
        "subtitle_path": str(srt_file),
    })

    assert result.success, result.error
    assert len(seen["props"]["captions"]["words"]) == 9
    assert seen["review_kwargs"]["captions_rendered"] is True
    assert result.data["captions_rendered"] is True


def _tiny_mp4(path: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=#000000:s=320x240:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(path),
        ],
        capture_output=True, check=True, timeout=60,
    )
    return path


@pytest.fixture(scope="module")
def tiny_mp4(tmp_path_factory):
    return _tiny_mp4(tmp_path_factory.mktemp("final_review") / "out.mp4")


_EDIT_WITH_SUBS = {
    "version": "1.0",
    "renderer_family": "documentary-montage",
    "render_runtime": "remotion",
    "cuts": [{"id": "c1", "source": "x", "in_seconds": 0, "out_seconds": 2}],
    # Source path that does not resolve from the review's cwd: the caption
    # file was handed in as subtitle_path instead.
    "subtitles": {"enabled": True, "source": "relative/narration.srt"},
}


def test_final_review_flags_missing_subtitles_without_captions(tiny_mp4) -> None:
    review = VideoCompose()._run_final_review(tiny_mp4, dict(_EDIT_WITH_SUBS))
    check = review["checks"]["subtitle_check"]
    assert check["subtitles_present"] is False
    assert any("Subtitles expected" in i for i in check["issues"])


def test_final_review_passes_subtitle_check_when_captions_rendered(tiny_mp4) -> None:
    review = VideoCompose()._run_final_review(
        tiny_mp4, dict(_EDIT_WITH_SUBS), captions_rendered=True,
    )
    check = review["checks"]["subtitle_check"]
    assert check["subtitles_present"] is True
    assert check["captions_rendered"] is True
    assert check["issues"] == []
    assert not any("Subtitles expected" in i for i in review["issues_found"])
