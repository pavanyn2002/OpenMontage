"""pexels_video picks a real rendition when Pexels returns quality: null (#967)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools.video.pexels_video import PexelsVideo

# Rendition list Pexels returns for newer portrait videos (e.g. 35594913):
# every entry has quality=None and the smallest file comes first.
_NULL_QUALITY_PORTRAIT = [
    {"quality": None, "width": w, "height": h, "link": f"https://cdn/{w}.mp4", "file_type": "video/mp4"}
    for w, h in [(360, 640), (540, 960), (720, 1280), (1080, 1920), (1440, 2560), (2160, 3840)]
]


def _run(monkeypatch, tmp_path, video_files, **inputs):
    monkeypatch.setenv("PEXELS_API_KEY", "test-key")
    downloaded: list[str] = []

    def fake_get(url, **kwargs):
        if "videos/search" in url:
            payload = {"total_results": 1, "videos": [{"id": 1, "duration": 8, "video_files": video_files}]}
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)
        downloaded.append(url)
        return SimpleNamespace(raise_for_status=lambda: None, content=b"mp4")

    import requests

    monkeypatch.setattr(requests, "get", fake_get)
    result = PexelsVideo().execute({"query": "ocean", "output_path": str(tmp_path / "v.mp4"), **inputs})
    assert result.success, result.error
    return result, downloaded


def test_null_quality_hd_downloads_1080p_not_360p(monkeypatch, tmp_path):
    result, downloaded = _run(monkeypatch, tmp_path, _NULL_QUALITY_PORTRAIT)

    assert downloaded == ["https://cdn/1080.mp4"]
    assert (result.data["width"], result.data["height"]) == (1080, 1920)


def test_null_quality_sd_stays_small(monkeypatch, tmp_path):
    result, downloaded = _run(monkeypatch, tmp_path, _NULL_QUALITY_PORTRAIT, preferred_quality="sd")

    assert downloaded == ["https://cdn/540.mp4"]


def test_labelled_quality_is_still_honoured(monkeypatch, tmp_path):
    files = [
        {"quality": "sd", "width": 640, "height": 360, "link": "https://cdn/sd.mp4"},
        {"quality": "hd", "width": 1280, "height": 720, "link": "https://cdn/hd720.mp4"},
        {"quality": "hd", "width": 1920, "height": 1080, "link": "https://cdn/hd1080.mp4"},
        {"quality": "uhd", "width": 3840, "height": 2160, "link": "https://cdn/uhd.mp4"},
    ]
    _, downloaded = _run(monkeypatch, tmp_path, files)
    assert downloaded == ["https://cdn/hd1080.mp4"]

    _, downloaded = _run(monkeypatch, tmp_path, files, preferred_quality="sd")
    assert downloaded == ["https://cdn/sd.mp4"]


def test_only_oversized_renditions_pick_the_closest_to_the_cap(monkeypatch, tmp_path):
    files = [
        {"quality": None, "width": 3840, "height": 2160, "link": "https://cdn/4k.mp4"},
        {"quality": None, "width": 2560, "height": 1440, "link": "https://cdn/1440.mp4"},
    ]
    _, downloaded = _run(monkeypatch, tmp_path, files)
    assert downloaded == ["https://cdn/1440.mp4"]


@pytest.mark.parametrize("files", [[], [{"quality": "hls", "width": None, "height": None, "link": ""}]])
def test_no_downloadable_file_fails_cleanly(monkeypatch, tmp_path, files):
    monkeypatch.setenv("PEXELS_API_KEY", "test-key")
    import requests

    payload = {"total_results": 1, "videos": [{"id": 1, "duration": 8, "video_files": files}]}
    monkeypatch.setattr(
        requests, "get", lambda url, **k: SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)
    )
    result = PexelsVideo().execute({"query": "ocean", "output_path": str(tmp_path / "v.mp4")})
    assert not result.success
    assert "No downloadable video file" in result.error


def test_uhd_preference_with_null_labels_picks_4k():
    from tools.video.pexels_video import select_video_file

    files = [
        {"link": "https://cdn/1080.mp4", "quality": None, "width": 1920, "height": 1080},
        {"link": "https://cdn/2160.mp4", "quality": None, "width": 3840, "height": 2160},
        {"link": "https://cdn/360.mp4", "quality": None, "width": 640, "height": 360},
    ]

    assert select_video_file(files, "uhd")["link"] == "https://cdn/2160.mp4"
    assert select_video_file(files, "hd")["link"] == "https://cdn/1080.mp4"
