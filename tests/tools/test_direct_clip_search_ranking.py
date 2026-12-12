"""direct_clip_search ranks across sources, drops irrelevant hits, caps size.

A real run (Voyager Golden Record, keyless sources) timed out after five of
42 queries, downloaded 662 MB, and kept a "Skydance Animation / Paramount"
logo from archive.org while relevant NASA videos were never fetched. These
tests pin the fixes: search every source first, rank the pooled candidates
by text relevance, drop the irrelevant ones, never download past a size cap,
prefer a sane NASA rendition, and give each query a fair share of the clock.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import requests

import tools.video.direct_clip_search as dcs
import tools.video.stock_sources as stock_sources
from lib.http_retry import download_to_path
from tools.video.stock_sources.relevance import candidate_text, rank_pool, score_relevance
from tools.video.direct_clip_search import DirectClipSearch
from tools.video.stock_sources.base import Candidate
from tools.video.stock_sources.nasa import (
    IMAGE_RENDITION_PREFERENCE,
    VIDEO_RENDITION_PREFERENCE,
    _pick_image_url,
    _pick_video_url,
)

VOYAGER = "Voyager golden record"
LOGO_TAGS = "Skydance Animation Skydance Media Paramount Pictures 2024 high tone"
FOREST_TAGS = "Man walking alone in a forest autumn leaves"
NASA_TAGS = "Voyager Golden Record The Sounds of Earth record cover"


def _cand(source: str, sid: str, tags: str = "", **kw) -> Candidate:
    return Candidate(
        source=source,
        source_id=sid,
        source_url=f"https://{source}.test/{sid}",
        download_url=kw.pop("download_url", f"https://{source}.test/{sid}.mp4"),
        kind="video",
        source_tags=tags,
        thumbnail_url=kw.pop("thumbnail_url", f"https://{source}.test/{sid}.jpg"),
        **kw,
    )


class _Source:
    def __init__(self, name: str, results=None, *, by_query=None, on_download=None) -> None:
        self.name = name
        self.results = list(results or [])
        self.by_query = by_query or {}
        self.on_download = on_download
        self.downloads: list[str] = []
        self.searches = 0

    def is_available(self) -> bool:
        return True

    def search(self, query, filters):
        self.searches += 1
        return list(self.by_query.get(query, self.results))

    def download(self, candidate, out_path: Path):
        self.downloads.append(candidate.clip_id)
        if self.on_download is not None:
            return self.on_download(candidate, Path(out_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"0" * 4096)
        return out_path


def _use_sources(monkeypatch, *sources):
    monkeypatch.setattr(stock_sources, "all_sources", lambda: list(sources))
    monkeypatch.setattr(stock_sources, "available_sources", lambda: list(sources))
    monkeypatch.setattr(
        stock_sources,
        "source_summary",
        lambda: {
            "configured": len(sources),
            "total": len(sources),
            "available_source_names": [s.name for s in sources],
            "unavailable_source_names": [],
        },
    )


def _run(tmp_path, queries=None, **extra):
    inputs = {
        "output_dir": str(tmp_path / "raw"),
        "queries": queries or [{"query": VOYAGER, "slot_id": "s1"}],
        "extract_thumbnails": False,
    }
    inputs.update(extra)
    return DirectClipSearch().execute(inputs)


# --- relevance scoring ------------------------------------------------------


def test_logo_with_no_query_terms_scores_zero_and_nasa_record_scores_high():
    logo = score_relevance(LOGO_TAGS, VOYAGER)
    nasa = score_relevance(NASA_TAGS, VOYAGER)

    assert logo.score == 0.0
    assert logo.matched_terms == ()
    assert nasa.score == 1.0
    assert set(nasa.matched_terms) == {"voyager", "golden", "record"}


def test_default_min_relevance_drops_logo_and_keeps_nasa():
    pool = [
        (_cand("archive_org", "logo", LOGO_TAGS), 0, 0),
        (_cand("nasa", "vgr", NASA_TAGS), 1, 0),
    ]

    kept, dropped = rank_pool(pool, {"query": VOYAGER}, min_relevance=dcs.DEFAULT_MIN_RELEVANCE)

    assert [r.candidate.source_id for r in kept] == ["vgr"]
    assert [r.candidate.source_id for r in dropped] == ["logo"]


def test_stemming_and_stopwords_match_inflected_forms():
    rel = score_relevance("Rockets launching from the pad", "rocket launch footage")
    assert rel.score == 1.0  # "footage" is a stopword, plurals and -ing stem
    assert score_relevance("Recording the launches", "record launch").matched_terms == ("record", "launch")


def test_phrase_match_beats_scattered_terms():
    phrase = score_relevance("the golden record aboard", "golden record")
    scattered = score_relevance("record of a golden age", "golden record")
    assert phrase.score > scattered.score


def test_one_of_three_terms_is_below_the_default_threshold():
    rel = score_relevance("vinyl record shop", VOYAGER)
    assert rel.score < dcs.DEFAULT_MIN_RELEVANCE


def test_must_include_missing_forces_zero():
    rel = score_relevance("golden record player", "golden record", must_include=["voyager"])
    assert rel.score == 0.0
    assert "voyager" in rel.reason


def test_description_terms_add_a_bonus_but_never_rescue_a_zero_match():
    base = score_relevance("golden record carl sagan", "golden record")
    with_desc = score_relevance("golden record carl sagan", "golden record", description="Carl Sagan committee")
    no_match = score_relevance("carl sagan committee", "golden record", description="Carl Sagan committee")
    assert with_desc.score >= base.score
    assert no_match.score == 0.0


def test_query_echo_appended_by_adapters_is_ignored():
    echo = _cand("mixkit", "m1", f"Woman jogging in a park {VOYAGER}")
    assert candidate_text(echo, VOYAGER) == "Woman jogging in a park"
    assert score_relevance(candidate_text(echo, VOYAGER), VOYAGER).score == 0.0


def test_candidate_without_text_is_unknown_not_dropped():
    kept, dropped = rank_pool(
        [(_cand("pexels", "p1", ""), 0, 0), (_cand("nasa", "vgr", NASA_TAGS), 1, 0)],
        {"query": VOYAGER},
        min_relevance=0.35,
    )
    assert [r.candidate.source_id for r in kept] == ["vgr", "p1"]  # unknown ranks last
    assert kept[1].score is None
    assert dropped == []


# --- ranking inside the tool -------------------------------------------------


def test_relevance_ranking_across_sources_beats_source_order(monkeypatch, tmp_path):
    archive = _Source("archive_org", [
        _cand("archive_org", "logo", LOGO_TAGS),
        _cand("archive_org", "forest", FOREST_TAGS),
    ])
    nasa = _Source("nasa", [_cand("nasa", "vgr", NASA_TAGS)])
    _use_sources(monkeypatch, archive, nasa)

    result = _run(tmp_path, clips_per_query=1)

    assert result.success is True
    assert archive.downloads == []
    assert nasa.downloads == ["nasa_vgr"]
    clip = result.data["clips"][0]
    assert clip["relevance_score"] == 1.0
    assert set(clip["matched_terms"]) == {"voyager", "golden", "record"}
    assert result.data["dropped_low_relevance"] == 2
    report = result.data["query_reports"][0]
    assert report["candidates_found"] == 3
    assert report["candidates_kept"] == 1


def test_irrelevant_candidates_are_not_downloaded_even_with_slots_free(monkeypatch, tmp_path):
    archive = _Source("archive_org", [_cand("archive_org", "logo", LOGO_TAGS)])
    nasa = _Source("nasa", [_cand("nasa", "vgr", NASA_TAGS)])
    _use_sources(monkeypatch, archive, nasa)

    result = _run(tmp_path, clips_per_query=3)

    assert [c["clip_id"] for c in result.data["clips"]] == ["nasa_vgr"]
    assert archive.downloads == []


def test_min_relevance_zero_restores_unfiltered_behaviour(monkeypatch, tmp_path):
    archive = _Source("archive_org", [_cand("archive_org", "logo", LOGO_TAGS)])
    _use_sources(monkeypatch, archive)

    result = _run(tmp_path, clips_per_query=1, min_relevance=0)

    assert archive.downloads == ["archive_org_logo"]
    assert result.data["clips"][0]["relevance_score"] == 0.0


def test_higher_score_downloads_first_when_both_relevant(monkeypatch, tmp_path):
    archive = _Source("archive_org", [_cand("archive_org", "vinyl", "Golden record player vinyl")])
    nasa = _Source("nasa", [_cand("nasa", "vgr", NASA_TAGS)])
    _use_sources(monkeypatch, archive, nasa)

    result = _run(tmp_path, clips_per_query=2)

    assert [c["clip_id"] for c in result.data["clips"]] == ["nasa_vgr", "archive_org_vinyl"]
    scores = [c["relevance_score"] for c in result.data["clips"]]
    assert scores[0] > scores[1]


def test_ties_prefer_candidates_whose_known_facts_fit_the_filters(monkeypatch, tmp_path):
    first = _Source("first", [_cand("first", "a", NASA_TAGS)])  # no dims/duration
    second = _Source("second", [_cand("second", "b", NASA_TAGS, width=1920, height=1080, duration=12.0)])
    _use_sources(monkeypatch, first, second)

    result = _run(
        tmp_path,
        clips_per_query=1,
        filters={"min_width": 1280, "orientation": "landscape", "min_duration": 4},
    )

    assert second.downloads == ["second_b"]
    assert first.downloads == []


def test_ties_without_facts_fall_back_to_source_order(monkeypatch, tmp_path):
    first = _Source("first", [_cand("first", "a", NASA_TAGS)])
    second = _Source("second", [_cand("second", "b", NASA_TAGS)])
    _use_sources(monkeypatch, first, second)

    _run(tmp_path, clips_per_query=1)

    assert first.downloads == ["first_a"]
    assert second.downloads == []


def test_download_failure_falls_through_to_next_ranked(monkeypatch, tmp_path):
    def broken(candidate, out_path):
        raise OSError("connection reset")

    bad = _Source("nasa", [_cand("nasa", "vgr", NASA_TAGS)], on_download=broken)
    good = _Source("wikimedia", [_cand("wikimedia", "w1", "Golden Record of Voyager")])
    _use_sources(monkeypatch, bad, good)

    result = _run(tmp_path, clips_per_query=1)

    assert [c["clip_id"] for c in result.data["clips"]] == ["wikimedia_w1"]
    assert any(e["phase"] == "download" and e["clip_id"] == "nasa_vgr" for e in result.data["errors"])


# --- size cap -----------------------------------------------------------------


def test_declared_oversize_candidate_is_skipped_and_reported(monkeypatch, tmp_path):
    huge = _cand("archive_org", "huge", NASA_TAGS, extra={"file_size_bytes": 500 * 1024 * 1024})
    small = _cand("nasa", "vgr", "Voyager Golden Record cover")
    archive = _Source("archive_org", [huge])
    nasa = _Source("nasa", [small])
    _use_sources(monkeypatch, archive, nasa)

    result = _run(tmp_path, clips_per_query=1)

    assert archive.downloads == []
    assert nasa.downloads == ["nasa_vgr"]
    [skip] = result.data["skipped_oversize"]
    assert skip["clip_id"] == "archive_org_huge"
    assert skip["detected"] == "declared"
    assert skip["size_mb"] == pytest.approx(500.0)
    assert skip["max_file_mb"] == dcs.DEFAULT_MAX_FILE_MB
    assert any("oversize" in e["error"] for e in result.data["errors"])


def test_declared_tiny_video_is_skipped_as_not_footage(monkeypatch, tmp_path):
    """archive.org lists a 7.7 KB ".mp4" from a CD-set item: metadata, not footage."""
    tiny = _cand("archive_org", "cdset", NASA_TAGS, extra={"file_size_bytes": 7730})
    real = _cand("nasa", "vgr", "Voyager Golden Record cover")
    archive, nasa = _Source("archive_org", [tiny]), _Source("nasa", [real])
    _use_sources(monkeypatch, archive, nasa)

    result = _run(tmp_path, clips_per_query=1)

    assert archive.downloads == []
    assert nasa.downloads == ["nasa_vgr"]
    [skip] = result.data["skipped_undersize"]
    assert skip["clip_id"] == "archive_org_cdset"
    assert skip["min_video_kb"] == dcs.DEFAULT_MIN_VIDEO_KB
    assert any("undersize" in e["error"] for e in result.data["errors"])


def test_min_video_kb_zero_disables_the_floor(monkeypatch, tmp_path):
    tiny = _cand("archive_org", "cdset", NASA_TAGS, extra={"file_size_bytes": 7730})
    archive = _Source("archive_org", [tiny])
    _use_sources(monkeypatch, archive)

    result = _run(tmp_path, clips_per_query=1, min_video_kb=0)

    assert archive.downloads == ["archive_org_cdset"]
    assert result.data["skipped_undersize"] == []


def test_image_candidates_are_not_held_to_the_video_floor(monkeypatch, tmp_path):
    still = _cand("nasa", "img", NASA_TAGS, extra={"file_size_bytes": 40_000}, download_url="https://nasa.test/img.jpg")
    still.kind = "image"
    nasa = _Source("nasa", [still])
    _use_sources(monkeypatch, nasa)

    _run(tmp_path, [{"query": VOYAGER, "slot_id": "s1", "kind": "image"}], clips_per_query=1)

    assert nasa.downloads == ["nasa_img"]


class _StreamResponse:
    status_code = 200

    def __init__(self, chunks: int, chunk_size: int = 4096, headers=None) -> None:
        self.chunks = chunks
        self.chunk_size = chunk_size
        self.headers = headers or {}
        self.consumed = 0
        self.closed = False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=1024):
        for _ in range(self.chunks):
            self.consumed += 1
            yield b"0" * self.chunk_size

    def close(self):
        self.closed = True


def _streaming_source(name: str, tags: str) -> _Source:
    def via_http_retry(candidate, out_path):
        return download_to_path(candidate.download_url, out_path, timeout=60)

    return _Source(name, [_cand(name, "big", tags)], on_download=via_http_retry)


def test_streaming_download_aborts_once_past_the_cap(monkeypatch, tmp_path):
    response = _StreamResponse(chunks=100)  # 400 KB, no Content-Length
    monkeypatch.setattr(requests, "get", lambda *a, **kw: response)
    _use_sources(monkeypatch, _streaming_source("wikimedia", NASA_TAGS))

    result = _run(tmp_path, clips_per_query=1, max_file_mb=0.05)  # ~52 KB

    assert result.success is True
    assert result.data["clips"] == []
    assert response.consumed < 100
    [skip] = result.data["skipped_oversize"]
    assert skip["detected"] == "stream"
    clips_dir = tmp_path / "raw" / "clips"
    assert list(clips_dir.iterdir()) == []  # no partial or temp file left


def test_content_length_over_cap_aborts_before_reading_the_body(monkeypatch, tmp_path):
    response = _StreamResponse(chunks=100, headers={"Content-Length": str(900 * 1024 * 1024)})
    monkeypatch.setattr(requests, "get", lambda *a, **kw: response)
    _use_sources(monkeypatch, _streaming_source("wikimedia", NASA_TAGS))

    result = _run(tmp_path, clips_per_query=1)

    assert response.consumed == 0
    assert response.closed is True
    [skip] = result.data["skipped_oversize"]
    assert skip["detected"] == "content_length"
    assert skip["size_mb"] == pytest.approx(900.0)


def test_download_under_the_cap_is_kept(monkeypatch, tmp_path):
    response = _StreamResponse(chunks=4)  # 16 KB
    monkeypatch.setattr(requests, "get", lambda *a, **kw: response)
    _use_sources(monkeypatch, _streaming_source("wikimedia", NASA_TAGS))

    result = _run(tmp_path, clips_per_query=1, max_file_mb=1)

    assert [c["clip_id"] for c in result.data["clips"]] == ["wikimedia_big"]
    assert result.data["skipped_oversize"] == []


# --- NASA rendition -------------------------------------------------------------


_NASA_MANIFEST = [
    "http://images-assets.nasa.gov/video/VGR/VGR~orig.mp4",
    "http://images-assets.nasa.gov/video/VGR/VGR~large.mp4",
    "http://images-assets.nasa.gov/video/VGR/VGR~medium.mp4",
    "http://images-assets.nasa.gov/video/VGR/VGR~small.mp4",
    "http://images-assets.nasa.gov/video/VGR/VGR~mobile.mp4",
    "http://images-assets.nasa.gov/video/VGR/VGR~preview.mp4",
    "http://images-assets.nasa.gov/video/VGR/VGR~thumb_00001.png",
    "http://images-assets.nasa.gov/video/VGR/VGR.srt",
    "http://images-assets.nasa.gov/video/VGR/metadata.json",
]


def test_nasa_video_prefers_large_over_orig():
    assert VIDEO_RENDITION_PREFERENCE.index("large") < VIDEO_RENDITION_PREFERENCE.index("orig")
    assert _pick_video_url(_NASA_MANIFEST).endswith("~large.mp4")


def test_nasa_video_falls_back_to_medium_then_orig():
    no_large = [u for u in _NASA_MANIFEST if "~large" not in u]
    assert _pick_video_url(no_large).endswith("~medium.mp4")
    only_orig = [u for u in _NASA_MANIFEST if "~orig" in u or "~preview" in u]
    assert _pick_video_url(only_orig).endswith("~orig.mp4")


_NASA_IMAGE_MANIFEST = [
    "http://images-assets.nasa.gov/image/PIA00452/PIA00452~orig.tif",
    "http://images-assets.nasa.gov/image/PIA00452/PIA00452~orig.jpg",
    "http://images-assets.nasa.gov/image/PIA00452/PIA00452~large.jpg",
    "http://images-assets.nasa.gov/image/PIA00452/PIA00452~medium.jpg",
    "http://images-assets.nasa.gov/image/PIA00452/PIA00452~small.jpg",
    "http://images-assets.nasa.gov/image/PIA00452/PIA00452~thumb.jpg",
]


def test_nasa_image_prefers_large_over_multi_megabyte_original():
    assert IMAGE_RENDITION_PREFERENCE[0] == "large"
    assert _pick_image_url(_NASA_IMAGE_MANIFEST).endswith("~large.jpg")


def test_nasa_image_falls_back_to_original_jpeg_before_tiff():
    no_large = [u for u in _NASA_IMAGE_MANIFEST if "~large" not in u and "~medium" not in u]
    assert _pick_image_url(no_large).endswith("~orig.jpg")
    only_tif = [u for u in _NASA_IMAGE_MANIFEST if u.endswith(".tif")]
    assert _pick_image_url(only_tif).endswith("~orig.tif")


# --- search_only -------------------------------------------------------------------


def test_search_only_returns_ranked_pool_without_downloading(monkeypatch, tmp_path):
    archive = _Source("archive_org", [_cand("archive_org", "logo", LOGO_TAGS)])
    nasa = _Source("nasa", [
        _cand("nasa", "vinyl", "Golden record player"),
        _cand("nasa", "vgr", NASA_TAGS, extra={"file_size_bytes": 20 * 1024 * 1024}),
    ])
    _use_sources(monkeypatch, archive, nasa)

    result = _run(tmp_path, clips_per_query=1, search_only=True)

    assert result.success is True
    assert archive.downloads == [] and nasa.downloads == []
    assert result.data["clips"] == []
    assert result.data["clips_downloaded"] == 0
    assert result.data["search_only"] is True
    cands = result.data["candidates"]
    assert [c["clip_id"] for c in cands] == ["nasa_vgr", "nasa_vinyl"]
    assert [c["rank"] for c in cands] == [1, 2]
    assert cands[0]["thumbnail_url"] == "https://nasa.test/vgr.jpg"
    assert cands[0]["download_url"] == "https://nasa.test/vgr.mp4"
    assert cands[0]["declared_size_mb"] == pytest.approx(20.0)
    assert cands[0]["query"] == VOYAGER and cands[0]["slot_id"] == "s1"
    assert not (tmp_path / "raw" / "clips").exists()


# --- time budget -----------------------------------------------------------------------


def test_timeout_mid_query_returns_partial_clips(monkeypatch, tmp_path):
    clock = {"now": 0.0}
    monkeypatch.setattr(dcs.time, "time", lambda: clock["now"])

    def slow(candidate, out_path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"0" * 4096)
        clock["now"] += 200.0
        return out_path

    src = _Source(
        "nasa",
        [_cand("nasa", "a", NASA_TAGS), _cand("nasa", "b", NASA_TAGS)],
        on_download=slow,
    )
    _use_sources(monkeypatch, src)

    result = _run(
        tmp_path,
        queries=[{"query": VOYAGER, "slot_id": "s1"}, {"query": VOYAGER, "slot_id": "s2"}],
        clips_per_query=2,
        timeout_seconds=100,
    )

    assert result.success is False
    assert result.data["timed_out"] is True
    assert [c["clip_id"] for c in result.data["clips"]] == ["nasa_a"]
    assert result.data["clips"][0]["relevance_score"] == 1.0


def test_slow_query_cannot_eat_the_whole_deadline(monkeypatch, tmp_path):
    clock = {"now": 0.0}
    monkeypatch.setattr(dcs.time, "time", lambda: clock["now"])

    def maybe_slow(candidate, out_path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"0" * 4096)
        if candidate.source_id.startswith("slow"):
            clock["now"] += 50.0
        return out_path

    src = _Source(
        "nasa",
        by_query={
            "slow comet": [_cand("nasa", f"slow{i}", "slow comet tail") for i in range(20)],
            "fast rocket": [_cand("nasa", "fast1", "fast rocket launch")],
            "quick moon": [_cand("nasa", "quick1", "quick moon landing")],
        },
        on_download=maybe_slow,
    )
    _use_sources(monkeypatch, src)

    result = _run(
        tmp_path,
        queries=[{"query": "slow comet"}, {"query": "fast rocket"}, {"query": "quick moon"}],
        clips_per_query=20,
        timeout_seconds=300,
    )

    assert result.success is True
    ids = [c["clip_id"] for c in result.data["clips"]]
    assert "nasa_fast1" in ids and "nasa_quick1" in ids
    slow = [i for i in ids if "slow" in i]
    assert 0 < len(slow) < 20
    assert any(e["phase"] == "query_budget" and e["query"] == "slow comet" for e in result.data["errors"])
    reports = {r["query"]: r for r in result.data["query_reports"]}
    assert reports["slow comet"]["budget_exhausted"] is True
    assert reports["fast rocket"]["budget_exhausted"] is False


def test_sources_are_searched_concurrently(monkeypatch, tmp_path):
    import threading

    barrier = threading.Barrier(2, timeout=5)

    class Rendezvous(_Source):
        def search(self, query, filters):
            barrier.wait()  # breaks (raises) if the other source is not searched at the same time
            return super().search(query, filters)

    a = Rendezvous("nasa", [_cand("nasa", "vgr", NASA_TAGS)])
    b = Rendezvous("archive_org", [_cand("archive_org", "logo", LOGO_TAGS)])
    _use_sources(monkeypatch, a, b)

    result = _run(tmp_path, clips_per_query=1)

    assert result.data["source_errors"] == {}
    assert [c["clip_id"] for c in result.data["clips"]] == ["nasa_vgr"]


def test_query_budget_is_fair_share_with_a_floor():
    # 300 s left, 3 queries: 2x fair share = 200 s
    assert dcs._query_budget_seconds(300.0, 3) == pytest.approx(200.0)
    # many queries: floor applies, never more than what is left
    assert dcs._query_budget_seconds(600.0, 42) == pytest.approx(dcs.MIN_QUERY_BUDGET_SECONDS)
    assert dcs._query_budget_seconds(5.0, 10) == pytest.approx(5.0)
