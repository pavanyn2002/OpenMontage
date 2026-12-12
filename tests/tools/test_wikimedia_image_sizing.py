"""Wikimedia Commons adapter: size-capped thumbnails and polite downloads.

Commons answers HTTP 429 ("use thumbnail images in sizes listed on
https://w.wiki/GHai") to bursts of original-file downloads, and some
originals are enormous. The adapter downloads a standard-size thumbnail
(default 1920px) when the original is wider, keeps the original when it is
smaller, renders SVG/TIFF/PDF through thumbnails, sends a descriptive
User-Agent, and steps down through smaller standard widths when 429s persist.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import requests

from lib import http_retry
from tools.video.stock_sources import wikimedia
from tools.video.stock_sources.base import SearchFilters
from tools.video.stock_sources.wikimedia import (
    STANDARD_THUMB_WIDTHS,
    WikimediaSource,
    _page_to_candidate,
    snap_thumb_width,
)

_UPLOAD = "https://upload.wikimedia.org/wikipedia/commons"
_THUMB = "https://thumb.wikimedia.org/wikipedia/commons/thumb"
_UTM = "?utm_source=commons.wikimedia.org&utm_campaign=imageinfo"


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(http_retry, "_sleep", lambda _s: None)
    monkeypatch.setattr(wikimedia, "_sleep", lambda _s: None)


def _image_page(
    name: str,
    *,
    width: int,
    height: int,
    mime: str = "image/jpeg",
    thumb_name: str | None = None,
    thumbwidth: int = 1920,
    thumbheight: int = 1080,
) -> dict:
    original = f"{_UPLOAD}/5/56/{name}{_UTM}&utm_content=original"
    if thumb_name is None:
        thumburl = f"{_UPLOAD}/5/56/{name}{_UTM}&utm_content=thumbnail_unscaled"
    else:
        thumburl = f"{_THUMB}/5/56/{name}/{thumb_name}{_UTM}&utm_content=thumbnail"
    return {
        "pageid": 137443,
        "title": f"File:{name}",
        "imageinfo": [
            {
                "width": width,
                "height": height,
                "thumburl": thumburl,
                "thumbwidth": thumbwidth,
                "thumbheight": thumbheight,
                "url": original,
                "descriptionurl": f"https://commons.wikimedia.org/wiki/File:{name}",
                "mime": mime,
                "extmetadata": {
                    "ObjectName": {"value": "Golden record cover"},
                    "LicenseShortName": {"value": "Public domain"},
                    "Artist": {"value": "NASA/JPL"},
                },
            }
        ],
    }


def _video_page(width: int, height: int, derivatives: list[dict]) -> dict:
    name = "Voyager_1_Launches.webm"
    return {
        "pageid": 109713115,
        "title": f"File:{name}",
        "videoinfo": [
            {
                "width": width,
                "height": height,
                "duration": 78.0,
                "thumburl": f"{_THUMB}/1/11/{name}/1920px-{name}.jpg{_UTM}",
                "thumbwidth": 1920,
                "thumbheight": 1080,
                "url": f"{_UPLOAD}/1/11/{name}{_UTM}&utm_content=original",
                "descriptionurl": f"https://commons.wikimedia.org/wiki/File:{name}",
                "mime": "video/webm",
                "derivatives": derivatives,
            }
        ],
    }


def _derivative(key: str, width: int, height: int, mime: str = 'video/webm; codecs="vp9, opus"') -> dict:
    return {
        "src": f"{_UPLOAD}/transcoded/1/11/Voyager_1_Launches.webm/Voyager_1_Launches.webm.{key}",
        "type": mime,
        "transcodekey": key,
        "width": width,
        "height": height,
    }


# --- sizing ----------------------------------------------------------------


def test_standard_widths_match_wikimedia_thumbnail_steps():
    assert STANDARD_THUMB_WIDTHS == (20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840)
    assert snap_thumb_width(1920) == 1920
    assert snap_thumb_width(1600) == 1280
    assert snap_thumb_width(5000) == 3840
    assert snap_thumb_width(10) == 120


def test_image_wider_than_cap_downloads_the_1920_thumbnail():
    name = "Big_map.jpg"
    page = _image_page(name, width=7200, height=3600, thumb_name=f"1920px-{name}",
                       thumbheight=960)

    cand = _page_to_candidate(page, SearchFilters(kind="image"))

    assert cand is not None
    assert "/thumb/" in cand.download_url
    assert f"/1920px-{name}" in cand.download_url
    assert (cand.width, cand.height) == (1920, 960)
    assert cand.extra["original_url"].startswith(f"{_UPLOAD}/5/56/{name}")
    assert (cand.extra["original_width"], cand.extra["original_height"]) == (7200, 3600)
    # Contact-sheet thumbnail is a smaller standard step of the same thumb path.
    assert f"/960px-{name}" in cand.thumbnail_url
    # 429 fallbacks step down through standard widths below 1920.
    fallbacks = cand.extra["fallback_urls"]
    assert [f"/1280px-{name}" in fallbacks[0], f"/960px-{name}" in fallbacks[1]] == [True, True]


def test_image_smaller_than_cap_keeps_the_original():
    name = "Small_photo.jpg"
    page = _image_page(name, width=1200, height=800)

    cand = _page_to_candidate(page, SearchFilters(kind="image"))

    assert cand is not None
    assert cand.download_url == cand.extra["original_url"]
    assert "/thumb/" not in cand.download_url
    assert (cand.width, cand.height) == (1200, 800)
    # A standard-width thumb of the original serves the contact sheet...
    assert cand.thumbnail_url.endswith(f"/thumb/5/56/{name}/960px-{name}")
    # ...and is the 429 fallback.
    assert cand.extra["fallback_urls"] == [f"{_UPLOAD}/thumb/5/56/{name}/960px-{name}"]


def test_max_width_filter_snaps_to_a_standard_step():
    name = "Big_map.jpg"
    page = _image_page(name, width=7200, height=3600, thumb_name=f"1280px-{name}",
                       thumbwidth=1280, thumbheight=640)

    cand = _page_to_candidate(page, SearchFilters(kind="image", max_width=1280))

    assert cand is not None
    assert f"/1280px-{name}" in cand.download_url


def test_svg_is_fetched_as_rendered_png_thumbnail():
    name = "Voyager_golden_plaque.svg"
    page = _image_page(name, width=606, height=606, mime="image/svg+xml",
                       thumb_name=f"1920px-{name}.png", thumbheight=1920)

    cand = _page_to_candidate(page, SearchFilters(kind="image"))

    assert cand is not None
    assert cand.download_url.split("?")[0].endswith(f"/1920px-{name}.png")
    assert cand.extra["original_url"].split("?")[0].endswith(f"/{name}")
    assert cand.thumbnail_url.split("?")[0].endswith(f"/960px-{name}.png")


def test_tiff_is_fetched_as_rendered_jpeg_thumbnail():
    name = "Scan.tif"
    page = _image_page(name, width=6000, height=4000, mime="image/tiff",
                       thumb_name=f"lossy-page1-1920px-{name}.jpg", thumbheight=1280)

    cand = _page_to_candidate(page, SearchFilters(kind="image"))

    assert cand is not None
    assert cand.download_url.split("?")[0].endswith(f"/lossy-page1-1920px-{name}.jpg")
    assert cand.extra["fallback_urls"][0].split("?")[0].endswith(
        f"/lossy-page1-1280px-{name}.jpg"
    )


def test_served_width_comes_from_thumb_url_not_reported_thumbwidth():
    # Live API: a 453px TIFF asked for at 1920 reports thumbwidth=1920 but
    # serves the 330px step. The URL is the truth.
    name = "Pale_dot.tif"
    page = _image_page(name, width=453, height=614, mime="image/tiff",
                       thumb_name=f"lossy-page1-330px-{name}.jpg",
                       thumbwidth=1920, thumbheight=2602)

    cand = _page_to_candidate(page, SearchFilters(kind="image"))

    assert cand is not None
    assert (cand.width, cand.height) == (330, 447)
    assert cand.extra["fallback_urls"] == []
    assert _page_to_candidate(page, SearchFilters(kind="image", min_width=1000)) is None


def test_unrenderable_format_without_thumbnail_is_skipped():
    page = _image_page("Doc.pdf", width=2000, height=3000, mime="application/pdf")
    page["imageinfo"][0].pop("thumburl")

    assert _page_to_candidate(page, SearchFilters(kind="image")) is None


# --- video -----------------------------------------------------------------


def test_video_within_cap_keeps_original_and_records_size():
    page = _video_page(960, 720, [_derivative("480p.vp9.webm", 640, 480)])

    cand = _page_to_candidate(page, SearchFilters(kind="video"))

    assert cand is not None
    assert cand.download_url.split("?")[0].endswith("/1/11/Voyager_1_Launches.webm")
    assert (cand.width, cand.height) == (960, 720)


def test_oversized_video_uses_largest_webm_derivative_under_cap():
    page = _video_page(7680, 4320, [
        _derivative("480p.vp9.webm", 854, 480),
        _derivative("1080p.vp9.webm", 1920, 1080),
        _derivative("1080p.mpeg4.mov", 1920, 1080, 'video/quicktime; codecs="mp4v"'),
        _derivative("2160p.vp9.webm", 3840, 2160),
    ])

    cand = _page_to_candidate(page, SearchFilters(kind="video"))

    assert cand is not None
    assert cand.download_url.endswith(".1080p.vp9.webm")
    assert (cand.width, cand.height) == (1920, 1080)
    assert (cand.extra["original_width"], cand.extra["original_height"]) == (7680, 4320)
    assert cand.extra["derivative"] == "1080p.vp9.webm"


def test_absurdly_large_video_without_derivative_is_skipped():
    page = _video_page(7680, 4320, [])

    assert _page_to_candidate(page, SearchFilters(kind="video")) is None


def test_large_video_allowed_when_filters_allow_it():
    page = _video_page(7680, 4320, [])

    cand = _page_to_candidate(page, SearchFilters(kind="video", max_width=8000))

    assert cand is not None
    assert (cand.width, cand.height) == (7680, 4320)


# --- downloads -------------------------------------------------------------


class _Resp:
    def __init__(self, status: int, body: bytes = b"", headers: dict | None = None) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def iter_content(self, chunk_size: int = 1):
        yield self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.HTTPError(f"{self.status_code} Error", response=response)

    def close(self) -> None:
        pass


def _candidate(width: int = 7200):
    name = "Big_map.jpg"
    page = _image_page(name, width=width, height=3600, thumb_name=f"1920px-{name}",
                       thumbheight=960)
    return _page_to_candidate(page, SearchFilters(kind="image"))


def test_download_sends_descriptive_user_agent(monkeypatch, tmp_path):
    calls: list[tuple[str, dict]] = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _Resp(200, b"jpegbytes")

    monkeypatch.setattr(requests, "get", fake_get)

    out = WikimediaSource().download(_candidate(), tmp_path / "a.jpg")

    assert Path(out).read_bytes() == b"jpegbytes"
    ua = calls[0][1]["headers"]["User-Agent"]
    assert ua.startswith("OpenMontage/")
    assert "https://github.com/" in ua
    assert "/1920px-" in calls[0][0]


def test_download_honours_retry_after_then_falls_back_to_smaller_width(monkeypatch, tmp_path):
    calls: list[str] = []
    slept: list[float] = []
    monkeypatch.setattr(http_retry, "_sleep", slept.append)

    def fake_get(url, **kwargs):
        calls.append(url)
        if "/1920px-" in url:
            return _Resp(429, headers={"Retry-After": "7"})
        return _Resp(200, b"smaller")

    monkeypatch.setattr(requests, "get", fake_get)

    out = WikimediaSource().download(_candidate(), tmp_path / "a.jpg")

    assert Path(out).read_bytes() == b"smaller"
    assert all("/1920px-" in u for u in calls[:-1])
    assert "/1280px-" in calls[-1]
    assert 7.0 in slept  # Retry-After honoured between 429 retries


def test_download_fails_with_clear_error_when_every_width_is_rate_limited(monkeypatch, tmp_path):
    monkeypatch.setattr(requests, "get", lambda url, **kw: _Resp(429))

    cand = _candidate()
    with pytest.raises(OSError) as info:
        WikimediaSource().download(cand, tmp_path / "a.jpg")

    message = str(info.value)
    assert "429" in message
    assert cand.download_url in message
    assert not (tmp_path / "a.jpg").exists()


def test_non_rate_limit_errors_do_not_fall_back(monkeypatch, tmp_path):
    calls: list[str] = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _Resp(404)

    monkeypatch.setattr(requests, "get", fake_get)

    with pytest.raises(requests.HTTPError):
        WikimediaSource().download(_candidate(), tmp_path / "a.jpg")
    assert len(calls) == 1


def test_media_downloads_are_spaced_by_minimum_interval(monkeypatch, tmp_path):
    clock = {"now": 1000.0}
    waits: list[float] = []
    monkeypatch.setattr(wikimedia, "_monotonic", lambda: clock["now"])

    def fake_sleep(seconds: float) -> None:
        waits.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(wikimedia, "_sleep", fake_sleep)
    monkeypatch.setattr(wikimedia, "_last_media_request", [0.0])
    monkeypatch.setattr(requests, "get", lambda url, **kw: _Resp(200, b"x"))

    src = WikimediaSource()
    src.download(_candidate(), tmp_path / "a.jpg")
    src.download(_candidate(), tmp_path / "b.jpg")

    assert waits and waits[-1] == pytest.approx(wikimedia.MIN_MEDIA_INTERVAL_SECONDS)


def test_search_requests_thumbnail_at_cap_width(monkeypatch):
    seen: list[dict] = []

    class _Json(_Resp):
        def json(self):
            return {"query": {"pages": {"1": _image_page("A.jpg", width=4000, height=2000,
                                                          thumb_name="1920px-A.jpg")}}}

    def fake_get(url, **kwargs):
        seen.append(kwargs.get("params") or {})
        return _Json(200)

    monkeypatch.setattr(requests, "get", fake_get)

    out = WikimediaSource().search("golden record", SearchFilters(kind="image"))

    assert out and "/1920px-A.jpg" in out[0].download_url
    assert seen[0]["iiurlwidth"] == 1920
    assert seen[0]["prop"].startswith("imageinfo")
