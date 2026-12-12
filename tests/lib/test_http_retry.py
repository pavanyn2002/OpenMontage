"""Retry/backoff helper for idempotent stock-footage HTTP calls.

Everything here is offline: `requests.get` is replaced by a scripted fake
that fails N times and then succeeds, and `http_retry._sleep` is captured
so the backoff schedule can be asserted without waiting.
"""
from __future__ import annotations

import time

import pytest
import requests

from lib import http_retry
from lib.http_retry import (
    EmptyDownloadError,
    RetryConfig,
    classify_failure,
    deadline_scope,
    download_to_path,
    get_with_retry,
)


class FakeResponse:
    def __init__(self, status_code=200, headers=None, chunks=(b"data",), json_body=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = list(chunks)
        self._json = json_body if json_body is not None else {}
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"{self.status_code} Error")
            err.response = self
            raise err

    def json(self):
        return self._json

    def iter_content(self, chunk_size=1024):
        for chunk in self._chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def close(self):
        self.closed = True


class ScriptedTransport:
    """Return/raise each scripted outcome in turn; repeat the last one."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        outcome = self.outcomes[min(len(self.calls) - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(http_retry, "_sleep", waited.append)
    return waited


@pytest.fixture
def no_jitter(monkeypatch):
    monkeypatch.setattr(http_retry.random, "uniform", lambda a, b: 0.0)


def _install(monkeypatch, transport):
    monkeypatch.setattr(requests, "get", transport)
    return transport


# --- get_with_retry -------------------------------------------------------


def test_connection_errors_are_retried_then_succeed(monkeypatch, sleeps, no_jitter):
    transport = _install(monkeypatch, ScriptedTransport(
        requests.ConnectionError("reset"),
        requests.Timeout("slow"),
        FakeResponse(200, json_body={"ok": True}),
    ))

    r = get_with_retry("https://api.test/search", params={"q": "x"}, timeout=30)

    assert r.json() == {"ok": True}
    assert len(transport.calls) == 3
    assert transport.calls[0][1] == {"params": {"q": "x"}, "timeout": 30}
    # exponential: base, 2*base
    assert sleeps == [0.5, 1.0]


def test_jitter_is_added_on_top_of_the_backoff(monkeypatch, sleeps):
    monkeypatch.setattr(http_retry.random, "uniform", lambda a, b: b)
    _install(monkeypatch, ScriptedTransport(requests.ConnectionError("x"), FakeResponse()))

    get_with_retry("https://api.test/")

    assert sleeps == [pytest.approx(0.5 * 1.5)]


def test_exhausted_connection_errors_reraise_the_last_error(monkeypatch, sleeps, no_jitter):
    transport = _install(monkeypatch, ScriptedTransport(requests.ConnectionError("down")))

    with pytest.raises(requests.ConnectionError, match="down"):
        get_with_retry("https://api.test/")

    assert len(transport.calls) == 3
    assert sleeps == [0.5, 1.0]


def test_429_honours_retry_after_seconds(monkeypatch, sleeps, no_jitter):
    transport = _install(monkeypatch, ScriptedTransport(
        FakeResponse(429, headers={"Retry-After": "7"}),
        FakeResponse(200),
    ))

    r = get_with_retry("https://api.test/")

    assert r.status_code == 200
    assert len(transport.calls) == 2
    assert sleeps == [7.0]
    assert transport.outcomes[0].closed is True


def test_retry_after_is_capped(monkeypatch, sleeps, no_jitter):
    _install(monkeypatch, ScriptedTransport(
        FakeResponse(429, headers={"Retry-After": "3600"}),
        FakeResponse(200),
    ))

    get_with_retry("https://api.test/", config=RetryConfig(max_retry_after=12.0))

    assert sleeps == [12.0]


def test_retry_after_http_date_is_understood(monkeypatch, sleeps, no_jitter):
    from email.utils import formatdate

    _install(monkeypatch, ScriptedTransport(
        FakeResponse(503, headers={"Retry-After": formatdate(time.time() + 5, usegmt=True)}),
        FakeResponse(200),
    ))

    get_with_retry("https://api.test/")

    assert len(sleeps) == 1
    assert 3.0 <= sleeps[0] <= 6.0


def test_5xx_is_retried_and_the_final_response_is_returned(monkeypatch, sleeps, no_jitter):
    transport = _install(monkeypatch, ScriptedTransport(FakeResponse(500)))

    r = get_with_retry("https://api.test/")

    assert r.status_code == 500  # caller's raise_for_status reports it
    assert len(transport.calls) == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_4xx_other_than_429_is_not_retried(monkeypatch, sleeps, status):
    transport = _install(monkeypatch, ScriptedTransport(FakeResponse(status), FakeResponse(200)))

    r = get_with_retry("https://api.test/")

    assert r.status_code == status
    assert len(transport.calls) == 1
    assert sleeps == []


def test_extra_retry_statuses_opt_in(monkeypatch, sleeps, no_jitter):
    transport = _install(monkeypatch, ScriptedTransport(FakeResponse(403), FakeResponse(200)))

    r = get_with_retry("https://cdn.test/", config=RetryConfig(extra_retry_statuses=frozenset({403})))

    assert r.status_code == 200
    assert len(transport.calls) == 2


def test_non_transport_exceptions_are_not_retried(monkeypatch, sleeps):
    transport = _install(monkeypatch, ScriptedTransport(ValueError("bad url"), FakeResponse()))

    with pytest.raises(ValueError):
        get_with_retry("https://api.test/")

    assert len(transport.calls) == 1


def test_backoff_delay_is_capped(monkeypatch, sleeps, no_jitter):
    _install(monkeypatch, ScriptedTransport(requests.ConnectionError("x")))

    with pytest.raises(requests.ConnectionError):
        get_with_retry(
            "https://api.test/",
            config=RetryConfig(max_attempts=5, base_delay=1.0, max_delay=3.0),
        )

    assert sleeps == [1.0, 2.0, 3.0, 3.0]


def test_deadline_scope_stops_retrying_when_the_wait_would_overrun(monkeypatch, sleeps, no_jitter):
    transport = _install(monkeypatch, ScriptedTransport(FakeResponse(429, headers={"Retry-After": "20"})))

    with deadline_scope(time.time() + 5):
        r = get_with_retry("https://api.test/")

    assert r.status_code == 429
    assert len(transport.calls) == 1
    assert sleeps == []


def test_requests_get_is_looked_up_at_call_time(monkeypatch, sleeps):
    """direct_clip_search clamps timeouts by patching `requests.get`; the
    helper must go through whatever `requests.get` is at call time."""
    seen = []
    monkeypatch.setattr(requests, "get", lambda url, **kw: seen.append(url) or FakeResponse())

    get_with_retry("https://api.test/a")

    assert seen == ["https://api.test/a"]


# --- download_to_path -----------------------------------------------------


def test_download_streams_to_temp_then_renames(monkeypatch, tmp_path, sleeps):
    transport = _install(monkeypatch, ScriptedTransport(FakeResponse(200, chunks=[b"ab", b"", b"cd"])))
    out = tmp_path / "nested" / "clip.mp4"

    assert download_to_path("https://cdn.test/clip.mp4", out, headers={"User-Agent": "UA"}) == out

    assert out.read_bytes() == b"abcd"
    assert list(out.parent.iterdir()) == [out]  # no leftover temp files
    kwargs = transport.calls[0][1]
    assert kwargs["stream"] is True
    assert kwargs["headers"] == {"User-Agent": "UA"}


def test_download_retries_a_mid_stream_failure_without_leaving_partials(
    monkeypatch, tmp_path, sleeps, no_jitter
):
    transport = _install(monkeypatch, ScriptedTransport(
        FakeResponse(200, chunks=[b"half", requests.exceptions.ChunkedEncodingError("cut")]),
        FakeResponse(503),
        FakeResponse(200, chunks=[b"whole"]),
    ))
    out = tmp_path / "clip.mp4"

    download_to_path("https://cdn.test/clip.mp4", out)

    assert out.read_bytes() == b"whole"
    assert len(transport.calls) == 3
    assert sleeps == [0.5, 1.0]
    assert list(tmp_path.iterdir()) == [out]


def test_download_does_not_clobber_existing_file_on_failure(monkeypatch, tmp_path, sleeps):
    _install(monkeypatch, ScriptedTransport(FakeResponse(404)))
    out = tmp_path / "clip.mp4"
    out.write_bytes(b"previous")

    with pytest.raises(requests.HTTPError):
        download_to_path("https://cdn.test/clip.mp4", out)

    assert out.read_bytes() == b"previous"
    assert sleeps == []


def test_download_rejects_an_empty_body(monkeypatch, tmp_path, sleeps):
    _install(monkeypatch, ScriptedTransport(FakeResponse(200, chunks=[])))
    out = tmp_path / "clip.mp4"

    with pytest.raises(EmptyDownloadError):
        download_to_path("https://cdn.test/clip.mp4", out)

    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_download_detects_truncation_against_content_length(monkeypatch, tmp_path, sleeps, no_jitter):
    transport = _install(monkeypatch, ScriptedTransport(
        FakeResponse(200, headers={"Content-Length": "10"}, chunks=[b"short"]),
        FakeResponse(200, headers={"Content-Length": "10"}, chunks=[b"0123456789"]),
    ))
    out = tmp_path / "clip.mp4"

    download_to_path("https://cdn.test/clip.mp4", out)

    assert out.read_bytes() == b"0123456789"
    assert len(transport.calls) == 2


def test_download_does_not_retry_foreign_errors_and_cleans_up(monkeypatch, tmp_path, sleeps):
    class Deadline(TimeoutError):
        pass

    transport = _install(monkeypatch, ScriptedTransport(
        FakeResponse(200, chunks=[b"part", Deadline("budget spent")]),
    ))
    out = tmp_path / "clip.mp4"

    with pytest.raises(Deadline):
        download_to_path("https://cdn.test/clip.mp4", out)

    assert len(transport.calls) == 1
    assert list(tmp_path.iterdir()) == []


# --- classify_failure -----------------------------------------------------


def _http_error(status):
    err = requests.HTTPError(f"{status} Error")
    err.response = FakeResponse(status)
    return err


@pytest.mark.parametrize(
    "exc, kind",
    [
        (requests.ConnectionError("x"), "transport"),
        (requests.Timeout("x"), "transport"),
        (_http_error(401), "auth"),
        (_http_error(403), "auth"),
        (_http_error(429), "rate_limit"),
        (_http_error(502), "server"),
        (_http_error(404), "client"),
        (ValueError("not json"), "error"),
    ],
)
def test_classify_failure(exc, kind):
    assert classify_failure(exc) == kind
