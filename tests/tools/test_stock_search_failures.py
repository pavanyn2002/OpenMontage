"""Search failures must not look like "no footage exists" (issue #511).

`direct_clip_search` and `corpus_builder` report per-source search failures
in `source_errors`, list the queries/slots for which no source could be
searched in `search_failed_queries`, and return `success=False` with
`all_sources_failed=True` when every search attempt failed. A genuinely
empty search stays a successful, empty result.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import requests

import tools.video.stock_sources as stock_sources
from lib import http_retry
from lib.corpus import Corpus
from tools.video.corpus_builder import CorpusBuilder
from tools.video.direct_clip_search import DirectClipSearch
from tools.video.stock_sources.pexels import PexelsSource


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} Client Error", response=response)


class _Source:
    def __init__(self, name: str, outcome) -> None:
        self.name = name
        self.outcome = outcome
        self.searches = 0

    def is_available(self) -> bool:
        return True

    def search(self, query, filters):
        self.searches += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return list(self.outcome)

    def download(self, candidate, out_path: Path):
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


def _direct(tmp_path, **extra):
    inputs = {
        "output_dir": str(tmp_path / "raw"),
        "queries": [
            {"query": "printing press", "slot_id": "s1"},
            {"query": "newsboy", "slot_id": "s2"},
        ],
        "extract_thumbnails": False,
    }
    inputs.update(extra)
    return DirectClipSearch().execute(inputs)


# --- direct_clip_search ---------------------------------------------------


def test_direct_every_source_failing_is_a_failure_not_an_empty_search(monkeypatch, tmp_path):
    _use_sources(
        monkeypatch,
        _Source("archive_org", requests.ConnectionError("HTTP 503 via proxy")),
        _Source("pexels", _http_error(401)),
    )

    result = _direct(tmp_path)

    assert result.success is False
    assert result.data["all_sources_failed"] is True
    assert "all 2 stock sources failed" in result.error.lower()
    assert result.data["source_errors"]["archive_org"].startswith("transport:")
    assert result.data["source_errors"]["pexels"].startswith("auth:")
    assert [q["slot_id"] for q in result.data["search_failed_queries"]] == ["s1", "s2"]
    assert result.data["search_failed_queries"][0]["sources"] == ["archive_org", "pexels"]
    assert result.data["clips"] == []


def test_direct_partial_failure_is_success_with_source_errors(monkeypatch, tmp_path):
    _use_sources(
        monkeypatch,
        _Source("archive_org", requests.Timeout("read timed out")),
        _Source("wikimedia", []),
    )

    result = _direct(tmp_path)

    assert result.success is True
    assert result.data["all_sources_failed"] is False
    assert set(result.data["source_errors"]) == {"archive_org"}
    assert result.data["search_failed_queries"] == []
    assert result.data["total_clips"] == 0


def test_direct_genuinely_empty_search_has_no_source_errors(monkeypatch, tmp_path):
    _use_sources(monkeypatch, _Source("archive_org", []), _Source("wikimedia", []))

    result = _direct(tmp_path)

    assert result.success is True
    assert result.data["source_errors"] == {}
    assert result.data["all_sources_failed"] is False
    assert result.data["search_failed_queries"] == []


def test_direct_slot_whose_only_source_failed_is_listed(monkeypatch, tmp_path):
    class FlakyOnSecondQuery(_Source):
        def search(self, query, filters):
            if query == "newsboy":
                raise _http_error(429)
            return []

    _use_sources(monkeypatch, FlakyOnSecondQuery("pexels", []))

    result = _direct(tmp_path)

    assert result.success is True  # one query was searched cleanly
    assert result.data["source_errors"]["pexels"].startswith("rate_limit:")
    assert result.data["search_failed_queries"] == [
        {"query": "newsboy", "slot_id": "s2", "sources": ["pexels"]}
    ]


def test_direct_retries_real_adapter_transport_through_the_deadline_wrapper(
    monkeypatch, tmp_path
):
    """End to end: Pexels adapter -> retry helper -> deadline-clamped get."""
    monkeypatch.setenv("PEXELS_API_KEY", "test-key")
    waits: list[float] = []
    monkeypatch.setattr(http_retry, "_sleep", waits.append)
    monkeypatch.setattr(http_retry.random, "uniform", lambda a, b: 0.0)
    calls: list[dict] = []

    class Resp:
        def __init__(self, status, headers=None):
            self.status_code = status
            self.headers = headers or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise _http_error(self.status_code)

        def json(self):
            return {"videos": []}

        def close(self):
            pass

    script = [Resp(429, {"Retry-After": "2"}), Resp(500), Resp(200)]

    def fake_get(url, **kwargs):
        calls.append(kwargs)
        return script[min(len(calls) - 1, len(script) - 1)]

    monkeypatch.setattr(requests, "get", fake_get)
    source = PexelsSource()
    _use_sources(monkeypatch, source)

    result = _direct(tmp_path, queries=[{"query": "rain", "slot_id": "s1"}], sources=["pexels"])

    assert result.success is True
    assert result.data["source_errors"] == {}
    assert len(calls) == 3
    assert waits == [2.0, 1.0]
    # the deadline wrapper still clamps every attempt's timeout
    assert all(kw["timeout"] <= 30 for kw in calls)


def test_direct_exhausted_retries_surface_as_source_error(monkeypatch, tmp_path):
    monkeypatch.setenv("PEXELS_API_KEY", "test-key")
    monkeypatch.setattr(http_retry, "_sleep", lambda s: None)
    attempts = {"n": 0}

    def down(url, **kwargs):
        attempts["n"] += 1
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "get", down)
    _use_sources(monkeypatch, PexelsSource())

    result = _direct(tmp_path, queries=[{"query": "rain", "slot_id": "s1"}])

    assert attempts["n"] == http_retry.DEFAULT_RETRY.max_attempts
    assert result.success is False
    assert result.data["all_sources_failed"] is True
    assert "connection refused" in result.data["source_errors"]["pexels"]


# --- corpus_builder -------------------------------------------------------


@pytest.fixture
def run_corpus(monkeypatch, tmp_path):
    def run(*sources):
        _use_sources(monkeypatch, *sources)
        monkeypatch.setattr(Corpus, "has", lambda self, clip_id: False)
        return CorpusBuilder().execute({
            "corpus_dir": str(tmp_path / "corpus"),
            "queries": [{"query": "printing press"}, {"query": "newsboy"}],
            "max_new_clips": 10,
        })

    return run


def test_corpus_every_source_failing_fails_closed(run_corpus):
    result = run_corpus(
        _Source("archive_org", requests.ConnectionError("reset")),
        _Source("nasa", _http_error(503)),
    )

    assert result.success is False
    assert result.data["all_sources_failed"] is True
    assert "all 2 stock sources failed" in result.error.lower()
    assert result.data["source_errors"]["archive_org"].startswith("transport:")
    assert result.data["source_errors"]["nasa"].startswith("server:")
    assert [q["query"] for q in result.data["search_failed_queries"]] == [
        "printing press",
        "newsboy",
    ]


def test_corpus_partial_failure_stays_successful_with_source_errors(run_corpus):
    result = run_corpus(
        _Source("archive_org", requests.ConnectionError("reset")),
        _Source("nasa", []),
    )

    assert result.success is True
    assert result.data["all_sources_failed"] is False
    assert set(result.data["source_errors"]) == {"archive_org"}
    assert result.data["search_failed_queries"] == []


def test_corpus_empty_search_has_no_source_errors(run_corpus):
    result = run_corpus(_Source("archive_org", []))

    assert result.success is True
    assert result.data["source_errors"] == {}
    assert result.data["all_sources_failed"] is False


# --- per-run circuit breaker ----------------------------------------------


def _many_queries(n):
    return [{"query": f"q{i}", "slot_id": f"s{i}"} for i in range(n)]


def test_direct_unreachable_source_is_skipped_after_repeated_transport_failures(
    monkeypatch, tmp_path
):
    """A dead host costs (retries x timeout) per query; stop asking it."""
    dead = _Source("archive_org", requests.ConnectionError("unreachable"))
    healthy = _Source("wikimedia", [])
    _use_sources(monkeypatch, dead, healthy)

    result = _direct(tmp_path, queries=_many_queries(5))

    assert dead.searches == 2
    assert healthy.searches == 5
    assert result.success is True
    assert "transport:" in result.data["source_errors"]["archive_org"]
    assert result.data["skipped_sources"] == ["archive_org"]


def test_direct_auth_failure_trips_the_breaker_immediately(monkeypatch, tmp_path):
    bad_key = _Source("pexels", _http_error(401))
    _use_sources(monkeypatch, bad_key)

    result = _direct(tmp_path, queries=_many_queries(4))

    assert bad_key.searches == 1
    assert result.success is False
    assert result.data["all_sources_failed"] is True
    # every slot is flagged, including those the breaker skipped
    assert [q["slot_id"] for q in result.data["search_failed_queries"]] == [
        "s0", "s1", "s2", "s3"
    ]


def test_direct_a_success_resets_the_breaker(monkeypatch, tmp_path):
    class Flaky(_Source):
        def search(self, query, filters):
            self.searches += 1
            if self.searches % 2:
                raise requests.ConnectionError("blip")
            return []

    flaky = Flaky("archive_org", [])
    _use_sources(monkeypatch, flaky)

    _direct(tmp_path, queries=_many_queries(6))

    assert flaky.searches == 6


def test_corpus_unreachable_source_is_skipped(monkeypatch, tmp_path):
    dead = _Source("archive_org", requests.Timeout("connect timeout"))
    _use_sources(monkeypatch, dead)
    monkeypatch.setattr(Corpus, "has", lambda self, clip_id: False)

    result = CorpusBuilder().execute({
        "corpus_dir": str(tmp_path / "corpus"),
        "queries": _many_queries(5),
        "max_new_clips": 10,
    })

    assert dead.searches == 2
    assert result.success is False
    assert len(result.data["search_failed_queries"]) == 5
    assert result.data["skipped_sources"] == ["archive_org"]
