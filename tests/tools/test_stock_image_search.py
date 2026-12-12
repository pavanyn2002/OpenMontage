"""stock_image_search: keyless archival-still search, download and contact sheets.

All sources here are fakes that write tiny generated images; no network.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest
import requests
from PIL import Image

import tools.video.stock_sources as stock_sources
from tools.base_tool import ToolStatus
from tools.video.stock_image_search import StockImageSearch
from tools.video.stock_sources.base import Candidate


def _cand(source: str, sid: str, title: str, *, width: int = 0, height: int = 0) -> Candidate:
    return Candidate(
        source=source,
        source_id=sid,
        source_url=f"https://example.org/{source}/{sid}",
        download_url=f"https://example.org/{source}/{sid}.jpg",
        kind="image",
        width=width,
        height=height,
        creator="Someone",
        license="Public domain",
        source_tags=title,
        thumbnail_url=f"https://example.org/{source}/{sid}_thumb.jpg",
        extra={"title": title},
    )


class _FakeSource:
    supports = {"video": True, "image": True}

    def __init__(self, name, candidates=(), *, error=None, sizes=None, delay=0.0,
                 available=True, supports_image=True):
        self.name = name
        self.provider = name
        self.candidates = list(candidates)
        self.error = error
        self.sizes = sizes or {}
        self.delay = delay
        self.available = available
        self.supports = {"video": True, "image": supports_image}
        self.searches: list[tuple[str, object]] = []
        self.downloads: list[str] = []

    def is_available(self):
        return self.available

    def search(self, query, filters):
        self.searches.append((query, filters))
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return list(self.candidates)

    def download(self, candidate, out_path):
        self.downloads.append(candidate.source_id)
        w, h = self.sizes.get(candidate.source_id, (1600, 900))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (w, h), (30, 60, 90)).save(out_path, "JPEG")
        return Path(out_path)

    def download_thumbnail(self, candidate, out_path):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 36), (200, 120, 40)).save(out_path, "JPEG")
        return Path(out_path)


def _use_sources(monkeypatch, *sources):
    monkeypatch.setattr(stock_sources, "all_sources", lambda: list(sources))
    monkeypatch.setattr(
        stock_sources, "available_sources", lambda: [s for s in sources if s.is_available()]
    )


def _run(tmp_path, queries, **extra):
    inputs = {"output_dir": str(tmp_path / "stills"), "queries": queries}
    inputs.update(extra)
    return StockImageSearch().execute(inputs)


def _names(candidates):
    return [c["title"] for c in candidates]


# --- ranking ---------------------------------------------------------------


def test_ranks_by_relevance_and_drops_junk(monkeypatch, tmp_path):
    src = _FakeSource("wikimedia", [
        _cand("wikimedia", "1", "Bajaj Pulsar 180 motorcycle"),
        _cand("wikimedia", "2", "Pulsar beams illustration"),
        _cand("wikimedia", "3", "Kitten on a sofa"),
        _cand("wikimedia", "4", "Pulsar sweeping radio beams diagram"),
    ])
    _use_sources(monkeypatch, src)

    result = _run(tmp_path, [{"query": "pulsar sweeping beams", "slot_id": "s1"}],
                  download=False, contact_sheet=False)

    assert result.success, result.error
    entry = result.data["results"][0]
    assert _names(entry["candidates"]) == [
        "Pulsar sweeping radio beams diagram",
        "Pulsar beams illustration",
    ]
    # Every query word matches; "radio" splits the "sweeping beams" phrase.
    assert entry["candidates"][0]["relevance_score"] == 0.9
    assert entry["candidates"][0]["matched_terms"] == ["pulsar", "sweeping", "beams"]
    assert entry["dropped_low_relevance"] == 2


def test_ranking_merges_sources_and_respects_per_query(monkeypatch, tmp_path):
    nasa = _FakeSource("nasa", [_cand("nasa", f"n{i}", "Voyager golden record") for i in range(5)])
    wiki = _FakeSource("wikimedia", [_cand("wikimedia", "w1", "Voyager golden record cover")])
    _use_sources(monkeypatch, nasa, wiki)

    result = _run(tmp_path, [{"query": "voyager golden record cover"}],
                  per_query=3, download=False, contact_sheet=False)

    cands = result.data["results"][0]["candidates"]
    assert len(cands) == 3
    assert cands[0]["source"] == "wikimedia"  # full match wins across sources
    assert [c["index"] for c in cands] == [1, 2, 3]


def test_exact_phrase_outranks_scattered_words(monkeypatch, tmp_path):
    loose = _cand("nasa", "1", "Engineers at work")
    loose.source_tags = "Engineers at work. They fit the cover over the Voyager golden record."
    exact = _cand("wikimedia", "2", "Voyager golden record cover")
    _use_sources(monkeypatch, _FakeSource("nasa", [loose]), _FakeSource("wikimedia", [exact]))

    result = _run(tmp_path, [{"query": "voyager golden record cover"}],
                  download=False, contact_sheet=False)

    cands = result.data["results"][0]["candidates"]
    # Both contain every word; only the exact title has them as a phrase.
    assert [c["source_id"] for c in cands] == ["2", "1"]
    assert cands[0]["relevance_score"] == 1.0 > cands[1]["relevance_score"]


def test_must_include_filters_candidates(monkeypatch, tmp_path):
    src = _FakeSource("loc", [
        _cand("loc", "1", "Golden record cover replica"),
        _cand("loc", "2", "Voyager golden record cover"),
    ])
    _use_sources(monkeypatch, src)

    result = _run(tmp_path, [{"query": "golden record cover", "must_include": ["voyager"]}],
                  download=False, contact_sheet=False)

    assert _names(result.data["results"][0]["candidates"]) == ["Voyager golden record cover"]


# --- widths and downloads --------------------------------------------------


def test_unknown_width_is_kept_and_probed_after_download(monkeypatch, tmp_path):
    src = _FakeSource(
        "nasa",
        [
            _cand("nasa", "small", "Voyager record small", width=400, height=300),
            _cand("nasa", "tiny-unknown", "Voyager record unknown tiny"),
            _cand("nasa", "big-unknown", "Voyager record unknown big"),
        ],
        sizes={"tiny-unknown": (500, 400), "big-unknown": (1800, 1200)},
    )
    _use_sources(monkeypatch, src)

    result = _run(tmp_path, [{"query": "voyager record"}],
                  download_per_query=1, min_width=1000, contact_sheet=False)

    cands = {c["source_id"]: c for c in result.data["results"][0]["candidates"]}
    assert "small" not in cands  # known width below min_width: dropped before download
    assert cands["tiny-unknown"]["rejected_reason"] == "below_min_width"
    assert cands["tiny-unknown"]["path"] is None
    big = cands["big-unknown"]
    assert big["downloaded"] is True
    assert (big["width"], big["height"]) == (1800, 1200)
    assert Path(big["path"]).is_file()
    assert src.downloads == ["tiny-unknown", "big-unknown"]


def test_downloads_top_n_only(monkeypatch, tmp_path):
    src = _FakeSource("wikimedia", [
        _cand("wikimedia", str(i), f"Voyager golden record view {i}") for i in range(5)
    ])
    _use_sources(monkeypatch, src)

    result = _run(tmp_path, [{"query": "voyager golden record", "slot_id": "s1"}],
                  download_per_query=2, contact_sheet=False)

    cands = result.data["results"][0]["candidates"]
    downloaded = [c for c in cands if c["downloaded"]]
    assert len(downloaded) == 2
    assert all(Path(c["path"]).is_file() for c in downloaded)
    assert all(c["path"] is None for c in cands if not c["downloaded"])
    assert result.data["per_source_counts"]["wikimedia"] == {"candidates": 5, "downloaded": 2}
    # Provenance for an asset_manifest entry.
    first = downloaded[0]
    for key in ("provider", "original_url", "license", "source_url", "creator"):
        assert first[key], key


def test_download_failure_moves_to_next_candidate(monkeypatch, tmp_path):
    src = _FakeSource("wikimedia", [
        _cand("wikimedia", "a", "Voyager record a"),
        _cand("wikimedia", "b", "Voyager record b"),
    ])
    original = src.download

    def flaky(candidate, out_path):
        if candidate.source_id == "a":
            raise OSError("HTTP 429 for https://example.org/a.jpg")
        return original(candidate, out_path)

    src.download = flaky
    _use_sources(monkeypatch, src)

    result = _run(tmp_path, [{"query": "voyager record"}], download_per_query=1,
                  contact_sheet=False)

    cands = {c["source_id"]: c for c in result.data["results"][0]["candidates"]}
    assert cands["b"]["downloaded"] is True
    assert "429" in cands["a"]["download_error"]
    assert result.data["errors"][0]["phase"] == "download"


# --- contact sheets --------------------------------------------------------


def test_contact_sheet_written_per_slot(monkeypatch, tmp_path):
    src = _FakeSource("nasa", [
        _cand("nasa", str(i), f"Pale Blue Dot Voyager photo {i}") for i in range(4)
    ])
    _use_sources(monkeypatch, src)

    result = _run(
        tmp_path,
        [{"query": "pale blue dot", "slot_id": "s07"}, {"query": "pale blue dot voyager"}],
        download_per_query=1,
    )

    sheets = result.data["sheets"]
    assert [Path(s).name for s in sheets] == ["s07.jpg", "q02.jpg"]
    for sheet in sheets:
        assert Path(sheet).parent == tmp_path / "stills" / "sheets"
        with Image.open(sheet) as img:
            assert img.width >= 640
    assert result.data["results"][0]["sheet"] == sheets[0]


def test_slot_id_cannot_escape_output_dir(monkeypatch, tmp_path):
    src = _FakeSource("nasa", [_cand("nasa", "1", "Voyager")])
    _use_sources(monkeypatch, src)

    result = _run(tmp_path, [{"query": "voyager", "slot_id": "../../evil"}])

    sheet = Path(result.data["sheets"][0]).resolve()
    assert (tmp_path / "stills" / "sheets").resolve() in sheet.parents


# --- sources, failures, timeout --------------------------------------------


def test_default_sources_are_available_image_sources(monkeypatch, tmp_path):
    img = _FakeSource("nasa", [_cand("nasa", "1", "Voyager")])
    video_only = _FakeSource("coverr", supports_image=False)
    keyed = _FakeSource("pexels", available=False)
    _use_sources(monkeypatch, img, video_only, keyed)

    result = _run(tmp_path, [{"query": "voyager"}], download=False, contact_sheet=False)

    assert result.data["resolved_sources"] == ["nasa"]
    assert video_only.searches == [] and keyed.searches == []
    filters = img.searches[0][1]
    assert filters.kind == "image"
    assert filters.max_width == 1920


def test_requested_source_without_image_support_is_an_error(monkeypatch, tmp_path):
    _use_sources(monkeypatch, _FakeSource("coverr", supports_image=False))

    result = _run(tmp_path, [{"query": "voyager"}], sources=["coverr"])

    assert result.success is False
    assert "coverr" in result.error


def test_circuit_breaker_skips_dead_source(monkeypatch, tmp_path):
    response = requests.Response()
    response.status_code = 401
    dead = _FakeSource("nara", error=requests.HTTPError("401", response=response))
    live = _FakeSource("nasa", [_cand("nasa", "1", "Voyager record")])
    _use_sources(monkeypatch, dead, live)

    result = _run(tmp_path, [{"query": "voyager record"}, {"query": "voyager"}],
                  download=False, contact_sheet=False)

    assert result.success
    assert len(dead.searches) == 1
    assert result.data["skipped_sources"] == ["nara"]
    assert result.data["source_errors"]["nara"].startswith("auth:")


def test_all_sources_failing_is_a_failure(monkeypatch, tmp_path):
    _use_sources(monkeypatch, _FakeSource("nasa", error=requests.ConnectionError("down")))

    result = _run(tmp_path, [{"query": "voyager"}], download=False, contact_sheet=False)

    assert result.success is False
    assert result.data["all_sources_failed"] is True


def test_timeout_returns_partial_results(monkeypatch, tmp_path):
    src = _FakeSource("nasa", [_cand("nasa", "1", "Voyager record")], delay=0.2)
    _use_sources(monkeypatch, src)

    result = _run(tmp_path, [{"query": "voyager record"}, {"query": "voyager"}],
                  timeout_seconds=0.1, contact_sheet=False)

    assert result.success is False
    assert result.data["timed_out"] is True
    assert result.data["queries_run"] == 1
    assert result.data["results"][0]["query"] == "voyager record"
    assert "timed out" in result.error


# --- registry / preflight ---------------------------------------------------


def test_registry_lists_tool_as_available_without_keys(monkeypatch):
    for key in ("PEXELS_API_KEY", "UNSPLASH_ACCESS_KEY", "PIXABAY_API_KEY",
                "NARA_API_KEY", "VIDEVO_API_KEY"):
        monkeypatch.setenv(key, "")
    from tools.tool_registry import ToolRegistry

    registry = ToolRegistry()
    registry.discover()
    tool = registry.get("stock_image_search")

    assert tool is not None
    assert tool.get_status() == ToolStatus.AVAILABLE
    # Preflight coverage for the stage's tools (provider_menu() groups the same
    # get_status() by capability but probes every tool, which is slow here).
    assert registry.capability_coverage(["stock_image_search"]) == {
        "image_acquisition": {"available": 1, "total": 1}
    }
    assert registry.uncovered_capabilities(["stock_image_search"]) == []
    summary = tool.get_info()["source_provider_summary"]
    assert {"nasa", "wikimedia", "openverse"} <= set(summary["available_source_names"])
    assert "coverr" not in summary["available_source_names"]  # video-only


def test_researched_documentary_assets_stage_lists_the_tool():
    from lib.pipeline_loader import get_stage_tools, load_pipeline_readonly

    manifest = load_pipeline_readonly("researched-documentary")
    assert "stock_image_search" in get_stage_tools(manifest, "assets")


def test_unrelated_single_word_match_is_dropped_by_default(monkeypatch, tmp_path):
    """"Bajaj Pulsar 180" shares one of three words with the query: junk."""
    _use_sources(monkeypatch, _FakeSource("wikimedia", [_cand("wikimedia", "1", "Bajaj Pulsar 180 motorcycle")]))

    result = _run(tmp_path, [{"query": "pulsar sweeping beams"}], download=False, contact_sheet=False)

    entry = result.data["results"][0]
    assert entry["candidates"] == []
    assert entry["dropped_low_relevance"] == 1
