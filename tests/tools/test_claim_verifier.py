"""Offline tests for tools/analysis/claim_verifier.py.

Network is never touched: HTTP goes through a monkeypatched ``requests.get``
that serves local fixtures, and file:// URLs read fixtures directly.
"""

from __future__ import annotations

import subprocess
import types
from pathlib import Path

import pytest
import requests

from tools.analysis import claim_verifier as cv
from tools.analysis.claim_verifier import ClaimVerifier
from tools.base_tool import ToolRuntime, ToolTier

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "claim_verifier"
TITANIC_HTML = (FIXTURES / "titanic.html").read_bytes()
URL = "https://example.org/titanic"
REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200, content_type: str = "text/html; charset=utf-8", url: str = URL,
                 location: str | None = None):
        self._body = body
        self.status_code = status
        self.headers = {"Content-Type": content_type}
        if location:
            self.headers["Location"] = location
        self.url = url

    def iter_content(self, chunk_size: int = 1):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _force_stdlib_extractors(monkeypatch):
    """Tests are deterministic regardless of which optional extractors are installed."""
    monkeypatch.setattr(cv, "_import_optional", lambda name: None)


@pytest.fixture(autouse=True)
def _public_dns(monkeypatch):
    """Host names resolve to a public address offline; IP literals stay as-is."""
    monkeypatch.setattr(cv, "_resolve_host", lambda host: ["93.184.216.34"])


@pytest.fixture
def served(monkeypatch):
    """Serve fixtures over a fake requests.get and record every call."""
    calls: list[dict] = []
    routes: dict[str, FakeResponse] = {URL: FakeResponse(TITANIC_HTML)}

    def fake_get(url, **kwargs):
        calls.append({"url": url, **kwargs})
        if url not in routes:
            raise requests.ConnectionError("unreachable")
        return routes[url]

    monkeypatch.setattr(cv.requests, "get", fake_get)
    return types.SimpleNamespace(calls=calls, routes=routes)


def _run(tmp_path: Path, claims: list[dict], **extra):
    result = ClaimVerifier().execute({"claims": claims, "cache_dir": str(tmp_path / "cache"), **extra})
    assert result.success, result.error
    return result.data


def _one(tmp_path: Path, text: str, urls=(URL,), **extra) -> dict:
    data = _run(tmp_path, [{"id": "c1", "text": text, "source_urls": list(urls)}], **extra)
    return data["claims"][0]


# ---- contract -------------------------------------------------------------------


def test_identity_and_registry_discovery() -> None:
    from tools.tool_registry import registry

    registry.discover()
    tool = registry.get("claim_verifier")
    assert tool is not None
    assert tool.tier == ToolTier.ANALYZE
    assert tool.runtime == ToolRuntime.LOCAL
    assert tool.resource_profile.network_required is True
    assert tool.estimate_cost({}) == 0.0
    assert set(tool.input_schema["required"]) == {"claims"}


def test_cache_dir_is_gitignored() -> None:
    probe = REPO_ROOT / ".cache" / "claim_sources" / "probe.json"
    out = subprocess.run(
        ["git", "check-ignore", "-q", str(probe)], cwd=REPO_ROOT, capture_output=True
    )
    assert out.returncode == 0, ".cache/ must be gitignored"


def test_default_cache_dir_is_under_repo_root() -> None:
    assert cv.DEFAULT_CACHE_DIR == REPO_ROOT / ".cache" / "claim_sources"


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"claims": []},
        {"claims": [{"id": "c1", "text": "", "source_urls": []}]},
        {"claims": [{"text": "x", "source_urls": []}]},
        {"claims": [{"id": "c1", "text": "x", "source_urls": "https://a"}]},
        {"claims": [{"id": "c1", "text": "x", "source_urls": []}], "max_passages": 0},
    ],
)
def test_invalid_inputs_fail_cleanly(inputs: dict, tmp_path: Path) -> None:
    result = ClaimVerifier().execute({**inputs, "cache_dir": str(tmp_path)})
    assert result.success is False
    assert result.error


# ---- fetching, extraction, cache --------------------------------------------------


def test_html_fallback_extraction_drops_boilerplate(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "More than 1,500 people died when Titanic sank.")
    [source] = claim["sources"]
    assert source["fetched"] is True
    assert source["fetch_error"] is None
    assert source["title"] == "Titanic disaster | Example Encyclopedia"
    assert source["extractor"] == "html_parser"
    text = cv.read_cached_text(tmp_path / "cache", URL)
    assert "More than 1,500 people died" in text
    for boilerplate in ("8,888", "9,999", "2224", "7,777", "4,000", "font-family"):
        assert boilerplate not in text


def test_trafilatura_used_when_importable(served, monkeypatch, tmp_path: Path) -> None:
    fake = types.SimpleNamespace(extract=lambda html, **kw: "Titanic sank on April 15, 1912.")
    monkeypatch.setattr(cv, "_import_optional", lambda name: fake if name == "trafilatura" else None)
    claim = _one(tmp_path, "Titanic sank on April 15, 1912.")
    assert claim["sources"][0]["extractor"] == "trafilatura"
    assert claim["evidence_status"] == "strong"


def test_generic_user_agent_and_timeout(served, tmp_path: Path) -> None:
    _one(tmp_path, "Titanic sank.", timeout_seconds=7)
    [call] = served.calls
    assert call["headers"]["User-Agent"] == "OpenMontage-claim-verifier/1.0"
    assert call["timeout"] == 7


def test_cache_hit_skips_network(served, tmp_path: Path) -> None:
    first = _one(tmp_path, "More than 1,500 people died.")
    assert first["sources"][0]["from_cache"] is False
    second = _one(tmp_path, "More than 1,500 people died.")
    assert len(served.calls) == 1
    assert second["sources"][0]["from_cache"] is True
    assert second["sources"][0]["passages"] == first["sources"][0]["passages"]


def test_refresh_cache_refetches(served, tmp_path: Path) -> None:
    _one(tmp_path, "Titanic sank.")
    _one(tmp_path, "Titanic sank.", refresh_cache=True)
    assert len(served.calls) == 2


def test_shared_url_is_fetched_once_per_run(served, tmp_path: Path) -> None:
    _run(
        tmp_path,
        [
            {"id": "a", "text": "Titanic sank in 1912.", "source_urls": [URL]},
            {"id": "b", "text": "Only 705 people survived.", "source_urls": [URL]},
        ],
    )
    assert len(served.calls) == 1


def test_fetch_error_is_recorded_not_raised(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "Titanic sank in 1912.", urls=["https://down.example/x"])
    [source] = claim["sources"]
    assert source["fetched"] is False
    assert source["fetch_error"].startswith("connection_error")
    assert source["passages"] == []
    assert claim["evidence_status"] == "none"
    assert claim["suggested_verdict"] == "needs_review"


def test_http_error_status(served, tmp_path: Path) -> None:
    served.routes["https://example.org/gone"] = FakeResponse(b"nope", status=404)
    [source] = _one(tmp_path, "Titanic sank.", urls=["https://example.org/gone"])["sources"]
    assert source["fetch_error"] == "http_404"


def test_errors_are_not_cached(served, tmp_path: Path) -> None:
    served.routes["https://example.org/flaky"] = FakeResponse(b"", status=503)
    _one(tmp_path, "Titanic sank.", urls=["https://example.org/flaky"])
    served.routes["https://example.org/flaky"] = FakeResponse(TITANIC_HTML)
    claim = _one(tmp_path, "Titanic sank.", urls=["https://example.org/flaky"])
    assert claim["sources"][0]["fetched"] is True


def test_unsupported_scheme(tmp_path: Path) -> None:
    [source] = _one(tmp_path, "Titanic sank.", urls=["ftp://example.org/a"])["sources"]
    assert source["fetch_error"].startswith("unsupported_scheme")


def test_file_url_source(tmp_path: Path) -> None:
    claim = _one(tmp_path, "Only 705 people survived.", urls=[(FIXTURES / "titanic.html").as_uri()])
    assert claim["sources"][0]["fetched"] is True
    assert claim["evidence_status"] == "strong"


def test_file_url_outside_allowed_roots_is_refused(tmp_path: Path) -> None:
    # A source URL comes from web research; it must not be able to pull
    # arbitrary local files (e.g. a .env) into the fact-check output.
    secret = tmp_path / "secret.env"
    secret.write_text("API_KEY=do-not-leak 705 people survived", encoding="utf-8")

    [source] = _one(tmp_path, "Only 705 people survived.", urls=[secret.as_uri()])["sources"]

    assert source["fetched"] is False
    assert source["fetch_error"].startswith("local_file_not_allowed")
    assert "do-not-leak" not in str(source)


def test_pdf_without_pypdf_is_unsupported(served, tmp_path: Path) -> None:
    served.routes["https://example.org/r.pdf"] = FakeResponse(b"%PDF-1.4 binary", content_type="application/pdf")
    [source] = _one(tmp_path, "Titanic sank.", urls=["https://example.org/r.pdf"])["sources"]
    assert source["fetched"] is True
    assert source["fetch_error"].startswith("unsupported_content_type")
    assert source["passages"] == []


def test_pdf_with_pypdf(served, monkeypatch, tmp_path: Path) -> None:
    class Page:
        def extract_text(self):
            return "Only 705 people\nsurvived the sinking of Titanic."

    fake_pypdf = types.SimpleNamespace(PdfReader=lambda stream: types.SimpleNamespace(pages=[Page()], metadata=None))
    monkeypatch.setattr(cv, "_import_optional", lambda name: fake_pypdf if name == "pypdf" else None)
    served.routes["https://example.org/r.pdf"] = FakeResponse(b"%PDF-1.4 binary", content_type="application/pdf")
    claim = _one(tmp_path, "Only 705 people survived the sinking.", urls=["https://example.org/r.pdf"])
    assert claim["sources"][0]["extractor"] == "pypdf"
    assert claim["evidence_status"] == "strong"


def test_other_binary_types_are_unsupported(served, tmp_path: Path) -> None:
    served.routes["https://example.org/a.png"] = FakeResponse(b"\x89PNG", content_type="image/png")
    [source] = _one(tmp_path, "Titanic sank.", urls=["https://example.org/a.png"])["sources"]
    assert source["fetch_error"] == "unsupported_content_type: image/png"


# ---- evidence and verdict rules --------------------------------------------------


def test_strong_evidence_suggests_supported(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "More than 1,500 people died when Titanic sank on April 15, 1912.")
    assert claim["evidence_status"] == "strong"
    assert claim["suggested_verdict"] == "supported"
    assert claim["corroborating_sources"] == 1
    top = claim["sources"][0]["passages"][0]
    assert "1,500 people died" in top["text"]
    assert top["numbers_missing"] == []
    assert set(top["numbers_found"]) == {"1,500", "April 15, 1912"}
    assert top["score"] > 0


def test_number_words_and_percent(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "Roughly thirty-two percent of passengers lived.")
    assert claim["evidence_status"] == "strong"


def test_missing_number_is_never_supported(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "More than 2,000 people died in the sinking of Titanic.")
    assert claim["evidence_status"] == "partial"
    assert claim["suggested_verdict"] == "needs_review"
    assert "2,000" in claim["sources"][0]["passages"][0]["numbers_missing"]


def test_conflicting_number_flags_review(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "The ship carried 16 lifeboats.")
    assert claim["suggested_verdict"] == "needs_review"
    assert claim["conflicts_detected"] is True
    conflicts = claim["sources"][0]["passages"][0]["numbers_conflicting"]
    assert {"claim": "16", "source": "20", "context": "lifeboat"} in conflicts


def test_quote_found(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, 'A survivor said "we heard the band playing until the very end."')
    assert claim["evidence_status"] == "strong"
    assert claim["sources"][0]["passages"][0]["quotes_found"] == ["we heard the band playing until the very end."]


def test_altered_quote_is_missing(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, 'A survivor said "we heard the orchestra playing until the very end."')
    assert claim["evidence_status"] == "partial"
    assert claim["sources"][0]["passages"][0]["quotes_missing"]


def test_qualitative_claim_caps_at_partial(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "Titanic struck an iceberg during her maiden voyage.")
    assert claim["evidence_status"] == "partial"
    assert claim["suggested_verdict"] == "needs_review"
    assert any("no number, date, or quote" in r for r in claim["reasons"])


def test_unrelated_claim_not_found(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "The Eiffel Tower is 330 metres tall.")
    assert claim["evidence_status"] == "none"
    assert claim["suggested_verdict"] == "not_found"


def test_claim_without_sources_needs_review(tmp_path: Path) -> None:
    claim = _one(tmp_path, "Titanic sank in 1912.", urls=[])
    assert claim["evidence_status"] == "none"
    assert claim["suggested_verdict"] == "needs_review"


def test_document_checks_cover_whole_source(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "The wreck was found in 1985, and 705 people survived.")
    doc = claim["sources"][0]["document_checks"]
    assert doc["numbers_missing"] == []


def test_max_passages_limits_output(served, tmp_path: Path) -> None:
    claim = _one(tmp_path, "Titanic people ship", max_passages=1)
    assert len(claim["sources"][0]["passages"]) == 1


def test_summary_and_rules_present(served, tmp_path: Path) -> None:
    data = _run(
        tmp_path,
        [
            {"id": "a", "text": "Only 705 people survived.", "source_urls": [URL]},
            {"id": "b", "text": "The Eiffel Tower is 330 metres tall.", "source_urls": [URL]},
        ],
    )
    assert data["summary"]["strong"] == 1
    assert data["summary"]["none"] == 1
    assert data["summary"]["total_claims"] == 2
    assert "strong" in data["rules"]


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8080/admin",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.5/internal",
    "http://[::1]/",
])
def test_private_and_internal_addresses_are_refused(served, tmp_path: Path, url: str) -> None:
    [source] = _one(tmp_path, "Titanic sank.", urls=[url])["sources"]

    assert source["fetched"] is False
    assert source["fetch_error"].startswith("blocked_address")
    assert not any(call["url"] == url for call in served.calls)


def test_host_resolving_to_private_address_is_refused(served, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cv, "_resolve_host", lambda host: ["192.168.1.10"])

    [source] = _one(tmp_path, "Titanic sank.")["sources"]

    assert source["fetch_error"].startswith("blocked_address")
    assert served.calls == []


def test_redirect_to_internal_address_is_refused(served, tmp_path: Path) -> None:
    served.routes[URL] = FakeResponse(b"", status=302, location="http://169.254.169.254/latest/")

    [source] = _one(tmp_path, "Titanic sank.")["sources"]

    assert source["fetch_error"].startswith("blocked_address")
    assert [call["url"] for call in served.calls] == [URL]


def test_public_redirect_is_followed(served, tmp_path: Path) -> None:
    served.routes[URL] = FakeResponse(b"", status=301, location="/titanic-moved")
    served.routes["https://example.org/titanic-moved"] = FakeResponse(TITANIC_HTML)

    claim = _one(tmp_path, "Only 705 people survived.")

    assert claim["sources"][0]["fetched"] is True
    assert all(call.get("allow_redirects") is False for call in served.calls)
