"""Offline tests for tools/analysis/footage_match.py.

Test clips are synthesised with ffmpeg lavfi. CLIP is never loaded: the
embedding hooks are monkeypatched to return vectors with known cosine
similarities, so threshold, verdict and ranking logic is exercised exactly.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.analysis import footage_match as fm
from tools.analysis.footage_match import FootageMatch
from tools.base_tool import ToolStatus

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="FFmpeg required",
)

DESC = "a cargo ship leaving a harbour"
NARR = "In 1956 the first container ship left Newark."
SMALL_SIDE = 200  # test clips are 640x360, well under the 720 production default


def _make(path: Path, source: str, vf: str | None = None) -> Path:
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", source]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("footage_clips")
    return {
        "moving": _make(root / "moving.mp4", "testsrc2=size=640x360:rate=25:duration=3"),
        "moving_b": _make(root / "moving_b.mp4", "testsrc2=size=640x360:rate=25:duration=3"),
        "moving_c": _make(root / "moving_c.mp4", "testsrc2=size=640x360:rate=25:duration=3"),
        "black": _make(root / "black.mp4", "color=c=black:size=640x360:rate=25:duration=3"),
        "static": _make(root / "static.mp4", "color=c=0x3366cc:size=640x360:rate=25:duration=3"),
        "letterbox": _make(
            root / "letterbox.mp4",
            "testsrc2=size=640x260:rate=25:duration=3",
            vf="pad=640:360:0:50:black",
        ),
        "tiny": _make(root / "tiny.mp4", "testsrc2=size=160x90:rate=25:duration=3"),
    }


def _cand(path: Path, slot: str = "s1", **extra) -> dict:
    return {"clip_path": str(path), "slot_id": slot, "narration": NARR,
            "description": DESC, **extra}


def _run(tmp_path: Path, candidates: list[dict], **inputs):
    result = FootageMatch().execute({
        "candidates": candidates,
        "output_dir": str(tmp_path / "frames"),
        "min_short_side": SMALL_SIDE,
        **inputs,
    })
    assert result.success, result.error
    return result.data


def _codes(entry: dict) -> set[str]:
    return {flag["code"] for flag in entry["flags"]}


# ---------------------------------------------------------------------------
# CLIP mocking
# ---------------------------------------------------------------------------

def _unit(i: int) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[i] = 1.0
    return v


def _frame_vec(desc_sim: float, narr_sim: float) -> np.ndarray:
    rest = math.sqrt(max(0.0, 1.0 - desc_sim**2 - narr_sim**2))
    return (desc_sim * _unit(0) + narr_sim * _unit(1) + rest * _unit(2)).astype(np.float32)


@pytest.fixture
def mock_clip(monkeypatch):
    """Install fake embedders. Returns a dict: clip stem -> list of (desc, narr) per frame."""
    sims: dict[str, list[tuple[float, float]]] = {}

    def fake_texts(texts):
        return np.stack([_unit(0) if t == DESC else _unit(1) for t in texts])

    def fake_images(paths):
        rows = []
        for p in paths:
            p = Path(p)
            stem = next(s for s in sorted(sims, key=len, reverse=True)
                        if p.parent.name.endswith(s))
            per_frame = sims[stem]
            idx = int(p.stem.split("_")[-1])
            rows.append(_frame_vec(*per_frame[min(idx, len(per_frame) - 1)]))
        return np.stack(rows)

    monkeypatch.setattr(fm, "_clip_available", lambda: True)
    monkeypatch.setattr(fm, "_embed_texts", fake_texts)
    monkeypatch.setattr(fm, "_embed_images", fake_images)
    return sims


@pytest.fixture
def no_clip(monkeypatch):
    monkeypatch.setattr(fm, "_clip_available", lambda: False)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_sample_timestamps_are_evenly_spaced_after_lead_in():
    ts = fm.sample_timestamps(3.5, 3)
    assert len(ts) == 3
    assert all(0.5 < t < 3.5 for t in ts)
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    assert gaps[0] == pytest.approx(gaps[1])


def test_sample_timestamps_short_clip_does_not_skip_whole_clip():
    ts = fm.sample_timestamps(0.4, 3)
    assert len(ts) == 3 and all(0 <= t < 0.4 for t in ts)


def test_verdict_thresholds():
    assert fm.decide_verdict(0.30, [], 0.22, 0.18)[0] == "accept"
    assert fm.decide_verdict(0.20, [], 0.22, 0.18)[0] == "review"
    assert fm.decide_verdict(0.10, [], 0.22, 0.18)[0] == "reject"
    assert fm.decide_verdict(None, [], 0.22, 0.18)[0] == "review"
    soft = [{"code": "letterbox", "severity": "review", "detail": ""}]
    hard = [{"code": "black", "severity": "reject", "detail": ""}]
    assert fm.decide_verdict(0.40, soft, 0.22, 0.18)[0] == "review"
    assert fm.decide_verdict(0.40, hard, 0.22, 0.18)[0] == "reject"


def test_default_threshold_matches_corpus_pipeline():
    assert fm.DEFAULT_THRESHOLD == 0.22


# ---------------------------------------------------------------------------
# Status / registry
# ---------------------------------------------------------------------------

def test_status_available_without_clip(no_clip):
    tool = FootageMatch()
    assert tool.get_status() == ToolStatus.AVAILABLE
    info = tool.get_info()
    assert info["operation_statuses"]["heuristics"] == "available"
    assert info["operation_statuses"]["clip_scoring"] == "unavailable"


def test_registry_discovers_tool():
    from tools.tool_registry import registry

    registry.discover()
    assert registry.get("footage_match") is not None


# ---------------------------------------------------------------------------
# Degraded (heuristics-only) path
# ---------------------------------------------------------------------------

def test_degraded_mode_reviews_good_clip_and_returns_frames(tmp_path, clips, no_clip):
    data = _run(tmp_path, [_cand(clips["moving"])])
    assert data["status"] == "degraded"
    assert data["clip_available"] is False
    entry = data["results"][0]
    assert entry["clip_score"] is None
    assert entry["verdict"] == "review"
    assert _codes(entry) == set()
    assert len(entry["frames"]) == 3
    for frame in entry["frames"]:
        assert Path(frame["path"]).is_file()
        assert frame["timestamp_seconds"] >= 0.5
    assert entry["probe"]["width"] == 640 and entry["probe"]["height"] == 360


def test_black_clip_rejected(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_cand(clips["black"])])["results"][0]
    assert "black" in _codes(entry)
    assert entry["verdict"] == "reject"


def test_static_clip_flagged_frozen(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_cand(clips["static"])])["results"][0]
    assert "frozen" in _codes(entry)
    assert "black" not in _codes(entry)
    assert entry["verdict"] == "review"


def test_letterbox_flagged(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_cand(clips["letterbox"])])["results"][0]
    assert "letterbox" in _codes(entry)
    assert "letterbox" not in _codes(_run(tmp_path, [_cand(clips["moving"])])["results"][0])


def test_low_resolution_flagged(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_cand(clips["tiny"])])["results"][0]
    assert "low_resolution" in _codes(entry)


def test_low_resolution_default_is_720(tmp_path, clips, no_clip):
    result = FootageMatch().execute({
        "candidates": [_cand(clips["moving"])],
        "output_dir": str(tmp_path / "frames"),
    })
    assert "low_resolution" in _codes(result.data["results"][0])


def test_clip_shorter_than_slot_rejected(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_cand(clips["moving"], duration_seconds=5.0)])["results"][0]
    assert "too_short" in _codes(entry)
    assert entry["verdict"] == "reject"
    ok = _run(tmp_path, [_cand(clips["moving"], duration_seconds=2.5)])["results"][0]
    assert "too_short" not in _codes(ok)


def test_clip_that_fits_when_slowed_is_review_not_reject(tmp_path, clips, no_clip):
    # edit-director may slow a clip to 0.75x; a 3s clip covers a 3.6s slot
    # that way, so it must not be thrown out as too short.
    entry = _run(tmp_path, [_cand(clips["moving"], duration_seconds=3.6)])["results"][0]

    assert "needs_slowdown" in _codes(entry)
    assert "too_short" not in _codes(entry)
    assert entry["verdict"] == "review"


def test_missing_file_is_rejected_not_fatal(tmp_path, clips, no_clip):
    data = _run(tmp_path, [_cand(tmp_path / "nope.mp4"), _cand(clips["moving"])])
    assert data["results"][0]["verdict"] == "reject"
    assert "missing_file" in _codes(data["results"][0])
    assert data["results"][1]["verdict"] == "review"


def test_invalid_input_fails(tmp_path):
    result = FootageMatch().execute({"candidates": []})
    assert not result.success
    result = FootageMatch().execute({"candidates": [{"slot_id": "s1"}]})
    assert not result.success


# ---------------------------------------------------------------------------
# CLIP-scored path (mocked)
# ---------------------------------------------------------------------------

def test_clip_score_is_max_over_frames_of_weighted_combo(tmp_path, clips, mock_clip):
    mock_clip["moving"] = [(0.10, 0.10), (0.30, 0.20), (0.20, 0.40)]
    entry = _run(tmp_path, [_cand(clips["moving"])])["results"][0]
    combos = [0.7 * d + 0.3 * n for d, n in mock_clip["moving"]]
    assert entry["clip_score"] == pytest.approx(max(combos), abs=1e-3)
    assert entry["best_frame_index"] == 1
    assert entry["frames"][2]["narration_score"] == pytest.approx(0.40, abs=1e-3)
    assert entry["verdict"] == "accept"


def test_clip_verdict_bands(tmp_path, clips, mock_clip):
    mock_clip["moving"] = [(0.30, 0.30)] * 3
    mock_clip["moving_b"] = [(0.20, 0.20)] * 3
    mock_clip["moving_c"] = [(0.10, 0.10)] * 3
    data = _run(tmp_path, [_cand(clips["moving"]), _cand(clips["moving_b"]),
                           _cand(clips["moving_c"])])
    assert data["status"] == "ok"
    assert [e["verdict"] for e in data["results"]] == ["accept", "review", "reject"]
    assert data["summary"] == {"accept": 1, "review": 1, "reject": 1}


def test_custom_threshold(tmp_path, clips, mock_clip):
    mock_clip["moving"] = [(0.25, 0.25)] * 3
    entry = _run(tmp_path, [_cand(clips["moving"])], threshold=0.28)["results"][0]
    assert entry["verdict"] == "review"


def test_heuristic_flag_overrides_good_clip_score(tmp_path, clips, mock_clip):
    mock_clip["black"] = [(0.9, 0.0)] * 3
    entry = _run(tmp_path, [_cand(clips["black"])])["results"][0]
    assert entry["clip_score"] is not None
    assert entry["verdict"] == "reject"


def test_narration_only_candidate_uses_narration_score(tmp_path, clips, mock_clip):
    mock_clip["moving"] = [(0.0, 0.25)] * 3
    cand = _cand(clips["moving"])
    cand["description"] = ""
    entry = _run(tmp_path, [cand])["results"][0]
    assert entry["clip_score"] == pytest.approx(0.25, abs=1e-3)


def test_embedding_failure_degrades(tmp_path, clips, mock_clip, monkeypatch):
    def boom(_paths):
        raise RuntimeError("model download failed")

    monkeypatch.setattr(fm, "_embed_images", boom)
    data = _run(tmp_path, [_cand(clips["moving"])])
    assert data["status"] == "degraded"
    assert "model download failed" in data["clip_error"]
    assert data["results"][0]["clip_score"] is None
    assert data["results"][0]["verdict"] == "review"


def test_rank_mode_sorts_each_slot(tmp_path, clips, mock_clip):
    mock_clip["moving"] = [(0.24, 0.24)] * 3
    mock_clip["moving_b"] = [(0.35, 0.35)] * 3
    mock_clip["moving_c"] = [(0.20, 0.20)] * 3
    mock_clip["static"] = [(0.50, 0.50)] * 3
    data = _run(
        tmp_path,
        [_cand(clips["moving"]), _cand(clips["moving_b"]), _cand(clips["moving_c"]),
         _cand(clips["static"], slot="s2")],
        rank=True,
    )
    s1 = [e for e in data["results"] if e["slot_id"] == "s1"]
    assert [Path(e["clip_path"]).stem for e in s1] == ["moving_b", "moving", "moving_c"]
    assert [e["rank"] for e in s1] == [1, 2, 3]
    assert data["best_by_slot"]["s1"].endswith("moving_b.mp4")
    assert data["best_by_slot"]["s2"].endswith("static.mp4")


def test_rank_mode_puts_rejects_last_and_best_none_when_all_rejected(tmp_path, clips, mock_clip):
    mock_clip["black"] = [(0.9, 0.9)] * 3
    mock_clip["moving"] = [(0.25, 0.25)] * 3
    data = _run(tmp_path, [_cand(clips["black"]), _cand(clips["moving"]),
                           _cand(tmp_path / "gone.mp4", slot="s2")], rank=True)
    s1 = [e for e in data["results"] if e["slot_id"] == "s1"]
    assert Path(s1[0]["clip_path"]).stem == "moving"
    assert data["best_by_slot"]["s2"] is None


# ---------------------------------------------------------------------------
# Still images: scored from the image itself, no frame sampling
# ---------------------------------------------------------------------------

def _still(path: Path, size=(1280, 720), color=None) -> Path:
    from PIL import Image

    if color is None:
        rng = np.random.default_rng(len(path.name))
        pixels = rng.integers(40, 255, size=(size[1], size[0], 3), dtype=np.uint8)
        img = Image.fromarray(pixels)
    else:
        img = Image.new("RGB", size, color)
    img.save(path)
    return path


@pytest.fixture
def mock_clip_by_name(monkeypatch):
    """Fake embedders keyed by image file name: name -> (desc_sim, narr_sim)."""
    sims: dict[str, tuple[float, float]] = {}
    seen: list[str] = []

    def fake_texts(texts):
        return np.stack([_unit(0) if t == DESC else _unit(1) for t in texts])

    def fake_images(paths):
        seen.extend(str(p) for p in paths)
        return np.stack([_frame_vec(*sims[Path(p).name]) for p in paths])

    monkeypatch.setattr(fm, "_clip_available", lambda: True)
    monkeypatch.setattr(fm, "_embed_texts", fake_texts)
    monkeypatch.setattr(fm, "_embed_images", fake_images)
    sims["__seen__"] = seen  # type: ignore[assignment]
    return sims


def test_still_image_is_scored_directly(tmp_path, mock_clip_by_name):
    image = _still(tmp_path / "ch1_shot03.jpg")
    mock_clip_by_name["ch1_shot03.jpg"] = (0.30, 0.20)

    data = _run(tmp_path, [_cand(image, duration_seconds=12.0)])
    entry = data["results"][0]

    assert entry["media_type"] == "image"
    assert entry["frames"] == [
        {"path": str(image), "timestamp_seconds": None, "index": 0,
         "description_score": pytest.approx(0.30, abs=1e-3),
         "narration_score": pytest.approx(0.20, abs=1e-3),
         "combined_score": pytest.approx(0.27, abs=1e-3)}
    ]
    assert mock_clip_by_name["__seen__"] == [str(image)]
    assert entry["clip_score"] == pytest.approx(0.27, abs=1e-3)
    assert entry["probe"] == {"width": 1280, "height": 720, "duration": None}
    # A still has no length: duration/slowdown checks are video-only.
    assert not _codes(entry) & {"too_short", "needs_slowdown", "frozen"}
    assert entry["verdict"] == "accept"
    assert not (tmp_path / "frames").exists() or not any((tmp_path / "frames").rglob("*.jpg"))


def test_still_image_uses_same_clip_bands(tmp_path, mock_clip_by_name):
    images = [_still(tmp_path / f"{name}.png") for name in ("good", "meh", "bad")]
    for image, sim in zip(images, (0.30, 0.20, 0.10)):
        mock_clip_by_name[image.name] = (sim, sim)

    data = _run(tmp_path, [_cand(i) for i in images])

    assert [e["verdict"] for e in data["results"]] == ["accept", "review", "reject"]


def test_black_still_rejected_and_small_still_flagged(tmp_path, no_clip):
    black = _still(tmp_path / "black.jpg", color=(0, 0, 0))
    tiny = _still(tmp_path / "tiny.jpg", size=(160, 90))

    results = _run(tmp_path, [_cand(black), _cand(tiny)])["results"]

    assert results[0]["verdict"] == "reject" and "black" in _codes(results[0])
    assert "low_resolution" in _codes(results[1])
    assert results[1]["media_type"] == "image"


def test_unreadable_still_is_rejected(tmp_path, no_clip):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")

    entry = _run(tmp_path, [_cand(broken)])["results"][0]

    assert entry["verdict"] == "reject"
    assert "unreadable" in _codes(entry)


def test_video_candidate_reports_media_type(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_cand(clips["moving"])])["results"][0]

    assert entry["media_type"] == "video"


# ---------------------------------------------------------------------------
# Degraded mode: text relevance of the source metadata
# ---------------------------------------------------------------------------

VOYAGER_NARR = "In 1977 a Titan rocket launched Voyager 1 toward the outer planets."
VOYAGER_DESC = "Titan IIIE rocket lifting off from Cape Canaveral, 1977"


def _voyager(path: Path, **meta) -> dict:
    return {"clip_path": str(path), "slot_id": "ch1_shot01",
            "narration": VOYAGER_NARR, "description": VOYAGER_DESC, **meta}


def test_text_relevance_helper():
    junk = fm.text_relevance(
        "Skydance Animation Skydance Media Paramount Pictures 2024 High Tone",
        f"{VOYAGER_NARR} {VOYAGER_DESC}")
    good = fm.text_relevance("Voyager launches aboard a Titan rocket",
                             f"{VOYAGER_NARR} {VOYAGER_DESC}")

    assert junk["score"] == 0.0 and junk["matched"] == []
    assert good["score"] > 0.0
    assert {"voyager", "titan", "rocket", "launch"} <= set(good["matched"])


def test_degraded_mode_flags_irrelevant_metadata_but_keeps_review(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_voyager(
        clips["moving"],
        title="Skydance Animation / Skydance Media / Paramount Pictures (2024) [High Tone]",
        source_tags=["logo", "studio", "ident"],
    )])["results"][0]

    assert "low_text_relevance" in _codes(entry)
    assert entry["verdict"] == "review"
    assert entry["text_relevance"]["score"] == 0.0
    assert any("metadata" in r for r in entry["reasons"])


def test_degraded_mode_relevant_metadata_is_not_flagged(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_voyager(
        clips["moving"], source_tags="NASA Voyager 1 launch Titan Centaur rocket 1977")]
    )["results"][0]

    assert "low_text_relevance" not in _codes(entry)
    assert entry["text_relevance"]["score"] > 0.0


def test_degraded_mode_without_metadata_has_no_text_check(tmp_path, clips, no_clip):
    entry = _run(tmp_path, [_voyager(clips["moving"])])["results"][0]

    assert entry["text_relevance"] is None
    assert "low_text_relevance" not in _codes(entry)


def test_irrelevant_metadata_demotes_a_clip_accept_to_review(tmp_path, mock_clip_by_name):
    # Live case: a Skydance studio-logo clip (a starfield behind the logo)
    # scored 0.256 against "Voyager drifting through deep space". CLIP alone
    # accepts it; the metadata says it is a logo, so a human must look.
    image = _still(tmp_path / "logo.jpg")
    mock_clip_by_name["logo.jpg"] = (0.30, 0.30)
    cand = {**_cand(image), "title": "Paramount studio logo"}

    entry = _run(tmp_path, [cand])["results"][0]

    assert entry["text_relevance"]["score"] == 0.0
    assert "low_text_relevance" in _codes(entry)
    assert entry["verdict"] == "review"


def test_relevant_metadata_keeps_a_clip_accept(tmp_path, mock_clip_by_name):
    image = _still(tmp_path / "ship.jpg")
    mock_clip_by_name["ship.jpg"] = (0.30, 0.30)
    cand = {**_cand(image), "source_tags": "container ship harbour Newark"}

    entry = _run(tmp_path, [cand])["results"][0]

    assert entry["verdict"] == "accept"


def test_irrelevant_metadata_never_rescues_a_clip_reject(tmp_path, mock_clip_by_name):
    image = _still(tmp_path / "bad.jpg")
    mock_clip_by_name["bad.jpg"] = (0.10, 0.10)

    entry = _run(tmp_path, [{**_cand(image), "title": "studio logo"}])["results"][0]

    assert entry["verdict"] == "reject"
