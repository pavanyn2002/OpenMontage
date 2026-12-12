"""Claim verifier: fetch each claim's sources and gather deterministic evidence.

The fact-check stage asks the agent to judge every script claim against its
source. This tool does the mechanical half so the verdict rests on evidence:

1. Fetch each source URL (http/https/file), with a generic User-Agent, and
   cache raw bytes plus extracted text under ``cache_dir`` keyed by URL hash.
2. Extract the main text: ``trafilatura`` when installed, otherwise a stdlib
   HTML parser that drops script/style/nav/footer/etc. PDFs use ``pypdf`` when
   installed and are reported as ``unsupported_content_type`` otherwise.
3. Split the text into 1-3 sentence passages and rank them against the claim
   with BM25 (``lib/claim_evidence.py``).
4. For each top passage, check whether every number, date and quote in the
   claim literally appears, is missing, or is contradicted by a same-context
   value.

Evidence rules (``RULES`` below, also returned in the output):

* A passage *corroborates* a claim when the claim has at least one checkable
  fact (number, date or quote), every one of them is found in the passage,
  the passage shows no conflicting value, and at least
  ``STRONG_COVERAGE`` of the claim's content words appear in it.
* ``strong``  - at least one source has a corroborating passage.
* ``partial`` - not strong, but some passage is on topic (coverage at least
  ``PARTIAL_COVERAGE``) or some claim fact appears in a source.
* ``none``    - nothing relevant was found, or no source could be read.

``suggested_verdict``: strong -> ``supported``, partial -> ``needs_review``,
none -> ``not_found``. Two exceptions push to ``needs_review``: a relevant
passage contradicts a claim value (``conflicts_detected``), and no source
could be read at all (a failed fetch is not evidence of absence).

The tool never decides the fact-check verdict. Claims without any number,
date or quote cannot go above ``partial``: word overlap cannot verify
meaning, negation or causality. The agent reads the passages and decides.
"""

from __future__ import annotations

import hashlib
import ipaddress
import socket
import importlib
import io
import json
import mimetypes
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional

import requests

from lib.claim_evidence import (
    ClaimFacts,
    build_passages,
    check_facts,
    extract_facts,
    rank_passages,
)
from lib.paths import REPO_ROOT
from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolTier,
)

DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "claim_sources"
USER_AGENT = "OpenMontage-claim-verifier/1.0"
DEFAULT_TIMEOUT_SECONDS = 20
DEFAULT_MAX_PASSAGES = 3
MAX_BYTES = 15 * 1024 * 1024
MAX_PASSAGE_CHARS = 1500
STRONG_COVERAGE = 0.6
PARTIAL_COVERAGE = 0.3

RULES = {
    "corroborating_passage": (
        "claim has >=1 number/date/quote; all of them appear in the passage; no conflicting "
        f"value; term_coverage >= {STRONG_COVERAGE}; BM25 score > 0"
    ),
    "strong": "at least one source has a corroborating passage",
    "partial": (
        f"not strong, but a passage has term_coverage >= {PARTIAL_COVERAGE} or a claim "
        "number/date/quote appears in a source"
    ),
    "none": "no relevant passage and no claim fact in any readable source, or no source was readable",
    "suggested_verdict": (
        "strong->supported, partial->needs_review, none->not_found; needs_review instead when a "
        "relevant passage conflicts with a claim value or no source could be read"
    ),
    "limits": (
        "claims with no number, date or quote are capped at partial; matches are literal "
        "(rounding, 'more than', paraphrase are not interpreted). The agent decides the verdict."
    ),
}


# ---------------------------------------------------------------------------
# Fetching and extraction
# ---------------------------------------------------------------------------


class FetchError(Exception):
    """A source could not be fetched; ``str(error)`` is the reported code."""


@dataclass(frozen=True)
class Fetched:
    raw: bytes
    content_type: str
    final_url: str


def _import_optional(name: str) -> Any:
    """Import an optional extractor (trafilatura, pypdf); None when absent."""
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def _cache_stem(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]


def read_cached_text(cache_dir: Path | str, url: str) -> Optional[str]:
    """Extracted text cached for ``url``, if any."""
    path = Path(cache_dir) / f"{_cache_stem(url)}.txt"
    return path.read_text(encoding="utf-8") if path.is_file() else None


MAX_REDIRECTS = 5


def _resolve_host(host: str) -> list[str]:
    """Addresses ``host`` resolves to (test seam)."""
    return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})


def _check_public_host(url: str) -> None:
    """Refuse loopback, private, link-local and other non-public targets.

    Source URLs come from web research, so a hostile page could otherwise
    steer the tool at cloud metadata endpoints or services on the local
    network. (A DNS answer that changes between this check and the request
    is not covered; this is a guard for an agent tool, not a proxy.)
    """
    host = urllib.parse.urlparse(url).hostname
    if not host:
        raise FetchError("blocked_address: URL has no host")
    try:
        addresses = [host] if _is_ip_literal(host) else _resolve_host(host)
    except OSError as exc:
        raise FetchError(f"connection_error: cannot resolve {host}: {exc}") from exc
    for address in addresses:
        if not ipaddress.ip_address(address.split("%")[0]).is_global:
            raise FetchError(f"blocked_address: {host} resolves to non-public {address}")


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _fetch_http(url: str, timeout: float) -> Fetched:
    for _ in range(MAX_REDIRECTS + 1):
        _check_public_host(url)
        resp = _get_once(url, timeout)
        location = resp.headers.get("Location") if 300 <= resp.status_code < 400 else None
        if not location:
            return _read_body(resp, url)
        resp.close()
        url = urllib.parse.urljoin(url, location)
    raise FetchError(f"too_many_redirects: more than {MAX_REDIRECTS}")


def _get_once(url: str, timeout: float):
    try:
        return requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.5"},
            timeout=timeout,
            stream=True,
            allow_redirects=False,
        )
    except requests.Timeout as exc:
        raise FetchError(f"timeout: {exc}") from exc
    except requests.ConnectionError as exc:
        raise FetchError(f"connection_error: {exc}") from exc
    except requests.RequestException as exc:
        raise FetchError(f"request_error: {exc}") from exc


def _read_body(resp, url: str) -> Fetched:
    try:
        if resp.status_code >= 400:
            raise FetchError(f"http_{resp.status_code}")
        chunks, size = [], 0
        for chunk in resp.iter_content(chunk_size=65536):
            size += len(chunk)
            if size > MAX_BYTES:
                raise FetchError(f"too_large: over {MAX_BYTES} bytes")
            chunks.append(chunk)
        content_type = resp.headers.get("Content-Type", "") or ""
        return Fetched(b"".join(chunks), content_type, str(getattr(resp, "url", url) or url))
    except requests.RequestException as exc:
        raise FetchError(f"request_error: {exc}") from exc
    finally:
        resp.close()


def _local_file_roots() -> tuple[Path, ...]:
    """Directories file:// sources may come from.

    Source URLs originate in web research, so an unrestricted file:// reader
    would let a hostile page steer the agent into quoting local secrets
    (.env, keys) into the fact-check report. Only project material and the
    test fixtures are readable.
    """
    from lib.paths import PROJECTS_DIR, REPO_ROOT

    return (PROJECTS_DIR.resolve(), (REPO_ROOT / "tests" / "fixtures").resolve())


def _fetch_file(url: str) -> Fetched:
    path = Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path)).resolve()
    if not any(path.is_relative_to(root) for root in _local_file_roots()):
        raise FetchError("local_file_not_allowed: file:// sources must be inside projects/")
    if not path.is_file():
        raise FetchError("file_not_found")
    if path.stat().st_size > MAX_BYTES:
        raise FetchError(f"too_large: over {MAX_BYTES} bytes")
    content_type = mimetypes.guess_type(path.name)[0] or ""
    return Fetched(path.read_bytes(), content_type, url)


def fetch_source(url: str, timeout: float) -> Fetched:
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme in ("http", "https"):
        return _fetch_http(url, timeout)
    if scheme == "file":
        return _fetch_file(url)
    raise FetchError(f"unsupported_scheme: {scheme or 'none'}")


def _media_type(content_type: str, raw: bytes) -> str:
    media = content_type.split(";")[0].strip().lower()
    head = raw[:1024].lstrip().lower()
    if raw.startswith(b"%PDF"):
        return "application/pdf"
    if not media or media in ("application/octet-stream", "binary/octet-stream"):
        if head.startswith((b"<!doctype html", b"<html")) or b"<html" in head:
            return "text/html"
    return media or "application/octet-stream"


def _decode(raw: bytes, content_type: str) -> str:
    match = re.search(r"charset=([\w-]+)", content_type, re.I)
    if not match:
        match = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", raw[:4096], re.I)
    charset = match.group(1) if match else "utf-8"
    if isinstance(charset, bytes):
        charset = charset.decode("ascii", "ignore")
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


class _TextExtractor(HTMLParser):
    """Stdlib fallback: visible text minus boilerplate, one line per block."""

    SKIP = frozenset({"script", "style", "noscript", "nav", "footer", "head", "template",
                      "svg", "iframe", "form", "button", "select"})
    BLOCK = frozenset({"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
                       "tr", "td", "th", "section", "article", "blockquote", "pre", "table",
                       "dd", "dt", "figcaption", "main", "hr", "header", "aside"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif not self._skip:
            # Source newlines are layout, not structure: only block tags break lines.
            self.parts.append(re.sub(r"\s+", " ", data))

    @property
    def text(self) -> str:
        lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(self.parts).split("\n"))
        return "\n".join(line for line in lines if line)

    @property
    def title(self) -> Optional[str]:
        title = re.sub(r"\s+", " ", "".join(self.title_parts)).strip()
        return title or None


def _extract_html(html: str) -> tuple[str, Optional[str], str]:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    trafilatura = _import_optional("trafilatura")
    if trafilatura is not None:
        try:
            text = trafilatura.extract(html, include_comments=False, include_tables=True)
        except Exception:
            text = None
        if text and text.strip():
            return text.strip(), parser.title, "trafilatura"
    return parser.text, parser.title, "html_parser"


def _extract_pdf(raw: bytes) -> tuple[str, Optional[str], str]:
    pypdf = _import_optional("pypdf")
    if pypdf is None:
        raise FetchError("unsupported_content_type: application/pdf (install pypdf to read PDFs)")
    try:
        reader = pypdf.PdfReader(io.BytesIO(raw))
        pages = [(page.extract_text() or "") for page in reader.pages]
        title = getattr(reader.metadata, "title", None) if reader.metadata else None
    except Exception as exc:
        raise FetchError(f"pdf_extract_error: {exc}") from exc
    text = "\n".join(pages).replace("-\n", "")
    # PDF lines are hard-wrapped: join single newlines, keep paragraph breaks.
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return text.strip(), (str(title).strip() or None) if title else None, "pypdf"


def extract_text(raw: bytes, content_type: str) -> tuple[str, Optional[str], str]:
    """(text, title, extractor) for a fetched body; FetchError if unreadable."""
    media = _media_type(content_type, raw)
    if media == "application/pdf":
        return _extract_pdf(raw)
    if media in ("text/html", "application/xhtml+xml"):
        return _extract_html(_decode(raw, content_type))
    if media.startswith("text/"):
        return _decode(raw, content_type).strip(), None, "plain_text"
    raise FetchError(f"unsupported_content_type: {media}")


# ---------------------------------------------------------------------------
# Source loading with cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    url: str
    fetched: bool
    from_cache: bool
    fetch_error: Optional[str] = None
    final_url: Optional[str] = None
    content_type: Optional[str] = None
    title: Optional[str] = None
    extractor: Optional[str] = None
    text: Optional[str] = None


def _load_cached(cache_dir: Path, url: str) -> Optional[Source]:
    stem = _cache_stem(url)
    meta_path, raw_path = cache_dir / f"{stem}.json", cache_dir / f"{stem}.raw"
    if not (meta_path.is_file() and raw_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if meta.get("url") != url:
        return None
    base = {"url": url, "fetched": True, "from_cache": True,
            "final_url": meta.get("final_url"), "content_type": meta.get("content_type")}
    text = read_cached_text(cache_dir, url)
    if text is not None:
        return Source(**base, title=meta.get("title"), extractor=meta.get("extractor"), text=text)
    return _with_text(Source(**base), raw_path.read_bytes(), cache_dir)


def _with_text(source: Source, raw: bytes, cache_dir: Path) -> Source:
    """Extract text from raw bytes and cache it; unreadable types become errors."""
    try:
        text, title, extractor = extract_text(raw, source.content_type or "")
    except FetchError as exc:
        return Source(**{**source.__dict__, "fetch_error": str(exc)})
    stem = _cache_stem(source.url)
    (cache_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
    meta_path = cache_dir / f"{stem}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps({**meta, "title": title, "extractor": extractor}, indent=2), encoding="utf-8")
    return Source(**{**source.__dict__, "title": title, "extractor": extractor, "text": text})


def load_source(url: str, cache_dir: Path, timeout: float, refresh: bool) -> Source:
    """Cached or freshly fetched source. Never raises for fetch problems."""
    if not refresh and (cached := _load_cached(cache_dir, url)) is not None:
        return cached
    try:
        fetched = fetch_source(url, timeout)
    except FetchError as exc:
        return Source(url=url, fetched=False, from_cache=False, fetch_error=str(exc))
    except Exception as exc:  # defensive: a fetch must never crash the run
        return Source(url=url, fetched=False, from_cache=False, fetch_error=f"fetch_failed: {type(exc).__name__}: {exc}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = _cache_stem(url)
    (cache_dir / f"{stem}.raw").write_bytes(fetched.raw)
    (cache_dir / f"{stem}.txt").unlink(missing_ok=True)
    meta = {"url": url, "final_url": fetched.final_url, "content_type": fetched.content_type,
            "fetched_at": datetime.now(timezone.utc).isoformat(), "bytes": len(fetched.raw)}
    (cache_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    source = Source(url=url, fetched=True, from_cache=False,
                    final_url=fetched.final_url, content_type=fetched.content_type)
    return _with_text(source, fetched.raw, cache_dir)


# ---------------------------------------------------------------------------
# Evidence assembly
# ---------------------------------------------------------------------------


def _passage_record(ranked: Any, facts: ClaimFacts) -> dict[str, Any]:
    text = ranked.passage.text
    shown = text if len(text) <= MAX_PASSAGE_CHARS else text[:MAX_PASSAGE_CHARS].rstrip() + "…"
    return {"text": shown, "score": ranked.score, "term_coverage": ranked.coverage,
            **check_facts(facts, text)}


def _corroborates(passage: dict[str, Any], facts: ClaimFacts) -> bool:
    return (facts.checkable and passage["score"] > 0
            and not passage["numbers_missing"] and not passage["quotes_missing"]
            and not passage["numbers_conflicting"]
            and passage["term_coverage"] >= STRONG_COVERAGE)


def _source_record(source: Source, claim_text: str, facts: ClaimFacts, max_passages: int) -> dict[str, Any]:
    record: dict[str, Any] = {
        "url": source.url, "final_url": source.final_url, "fetched": source.fetched,
        "from_cache": source.from_cache, "fetch_error": source.fetch_error,
        "content_type": source.content_type, "title": source.title,
        "extractor": source.extractor, "text_chars": len(source.text or ""),
        "passages": [], "document_checks": None,
    }
    if source.text:
        ranked = rank_passages(claim_text, build_passages(source.text), max_passages)
        record["passages"] = [_passage_record(r, facts) for r in ranked]
        doc = check_facts(facts, source.text)
        record["document_checks"] = {k: v for k, v in doc.items() if k != "numbers_conflicting"}
    return record


def assess(facts: ClaimFacts, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply RULES to per-source records -> status, verdict, reasons."""
    readable = [s for s in sources if s["document_checks"] is not None]
    corroborating = [s for s in readable if any(_corroborates(p, facts) for p in s["passages"])]
    relevant = [p for s in readable for p in s["passages"] if p["term_coverage"] >= PARTIAL_COVERAGE]
    conflicts = any(p["numbers_conflicting"] for p in relevant)
    fact_seen = any(
        s["document_checks"]["numbers_found"] or s["document_checks"]["quotes_found"] for s in readable
    )
    reasons: list[str] = []
    if not sources:
        reasons.append("no source URLs were given")
    elif not readable:
        reasons.append("no source could be read; see fetch_error on each source")
    if not facts.checkable:
        reasons.append("claim has no number, date, or quote to check; evidence is capped at partial, read the passages")

    if corroborating:
        status = "strong"
        reasons.append(f"{len(corroborating)} source(s) have a passage containing every claim number/date/quote")
    elif relevant or fact_seen:
        status = "partial"
        if facts.checkable:
            reasons.append("no single passage contains every claim number/date/quote without conflict")
    else:
        status = "none"
        if readable:
            reasons.append("no passage in the readable sources matches the claim")

    verdict = {"strong": "supported", "partial": "needs_review", "none": "not_found"}[status]
    if conflicts:
        verdict = "needs_review"
        reasons.append("a relevant passage gives a different value for the same context")
    if status == "none" and not readable:
        verdict = "needs_review"
    return {"evidence_status": status, "suggested_verdict": verdict,
            "corroborating_sources": len(corroborating), "conflicts_detected": conflicts,
            "reasons": reasons}


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


def _validate(inputs: dict[str, Any]) -> Optional[str]:
    claims = inputs.get("claims")
    if not isinstance(claims, list) or not claims:
        return "claims must be a non-empty list"
    for i, claim in enumerate(claims):
        if not isinstance(claim, dict):
            return f"claims[{i}] must be an object"
        if not isinstance(claim.get("id"), str) or not claim["id"].strip():
            return f"claims[{i}].id must be a non-empty string"
        if not isinstance(claim.get("text"), str) or not claim["text"].strip():
            return f"claims[{i}].text must be a non-empty string"
        urls = claim.get("source_urls", [])
        if not isinstance(urls, list) or not all(isinstance(u, str) and u.strip() for u in urls):
            return f"claims[{i}].source_urls must be a list of URL strings"
    max_passages = inputs.get("max_passages", DEFAULT_MAX_PASSAGES)
    if isinstance(max_passages, bool) or not isinstance(max_passages, int) or not 1 <= max_passages <= 20:
        return "max_passages must be an integer from 1 to 20"
    timeout = inputs.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 300:
        return "timeout_seconds must be a number in (0, 300]"
    return None


class ClaimVerifier(BaseTool):
    name = "claim_verifier"
    version = "0.1.0"
    tier = ToolTier.ANALYZE
    capability = "fact_check"
    provider = "openmontage"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["python:requests"]
    install_instructions = (
        "Core needs only requests. Optional: pip install trafilatura (better main-text "
        "extraction) and pypdf (PDF sources)."
    )
    agent_skills = []

    capabilities = ["fetch_sources", "rank_passages", "check_claim_numbers", "check_claim_quotes"]
    supports = {
        "schemes": ["http", "https", "file"],
        "content_types": ["text/html", "text/plain", "application/pdf (with pypdf)"],
        "optional_extractors": ["trafilatura", "pypdf"],
        "cache": True,
    }
    best_for = [
        "fact-check stage: finding the passage in each source that supports a claim",
        "checking that every number, date and quote in a claim appears in its source",
        "flagging sources that give a different value for the same quantity",
    ]
    not_good_for = [
        "judging meaning, negation, causality or paraphrase (the agent decides the verdict)",
        "finding new sources (use web search first)",
        "pages that need JavaScript or a login to show their text",
    ]

    input_schema = {
        "type": "object",
        "required": ["claims"],
        "properties": {
            "claims": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["id", "text", "source_urls"],
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string", "description": "The claim exactly as narrated"},
                        "source_urls": {"type": "array", "items": {"type": "string"},
                                        "description": "http(s) URLs to check the claim against; file:// only for files inside projects/"},
                    },
                },
            },
            "cache_dir": {"type": "string", "description": "Source cache directory (default .cache/claim_sources/ under the repo root)"},
            "max_passages": {"type": "integer", "minimum": 1, "maximum": 20, "default": DEFAULT_MAX_PASSAGES},
            "timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 300, "default": DEFAULT_TIMEOUT_SECONDS},
            "refresh_cache": {"type": "boolean", "default": False, "description": "Re-fetch sources even when cached"},
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "claim_facts": {"type": "object"},
                        "sources": {"type": "array", "items": {"type": "object", "properties": {
                            "url": {"type": "string"}, "fetched": {"type": "boolean"},
                            "fetch_error": {"type": ["string", "null"]}, "title": {"type": ["string", "null"]},
                            "passages": {"type": "array"}, "document_checks": {"type": ["object", "null"]},
                        }}},
                        "evidence_status": {"enum": ["strong", "partial", "none"]},
                        "suggested_verdict": {"enum": ["supported", "needs_review", "not_found"]},
                        "corroborating_sources": {"type": "integer"},
                        "conflicts_detected": {"type": "boolean"},
                        "reasons": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
            "summary": {"type": "object"},
            "rules": {"type": "object"},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=200, network_required=True)
    idempotency_key_fields = ["claims", "max_passages"]
    side_effects = [
        "HTTP GET to each source URL (generic User-Agent, no credentials)",
        "writes fetched pages and extracted text to cache_dir",
    ]
    user_visible_verification = [
        "Read the top passage for each claim before accepting suggested_verdict",
        "Check numbers_conflicting and fetch_error entries",
    ]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        start = time.time()
        error = _validate(inputs)
        if error:
            return ToolResult(success=False, error=error)
        cache_dir = Path(inputs.get("cache_dir") or DEFAULT_CACHE_DIR)
        max_passages = inputs.get("max_passages", DEFAULT_MAX_PASSAGES)
        timeout = float(inputs.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))
        refresh = bool(inputs.get("refresh_cache", False))

        loaded: dict[str, Source] = {}
        claims_out = []
        for claim in inputs["claims"]:
            facts = extract_facts(claim["text"])
            sources = []
            for url in dict.fromkeys(u.strip() for u in claim.get("source_urls", [])):
                if url not in loaded:
                    loaded[url] = load_source(url, cache_dir, timeout, refresh)
                sources.append(_source_record(loaded[url], claim["text"], facts, max_passages))
            claims_out.append({"id": claim["id"], "text": claim["text"],
                               "claim_facts": facts.to_dict(), "sources": sources,
                               **assess(facts, sources)})

        statuses = [c["evidence_status"] for c in claims_out]
        summary = {
            "total_claims": len(claims_out),
            **{s: statuses.count(s) for s in ("strong", "partial", "none")},
            "conflicts": sum(1 for c in claims_out if c["conflicts_detected"]),
            "sources_read": sum(1 for s in loaded.values() if s.text),
            "sources_failed": sum(1 for s in loaded.values() if not s.text),
        }
        return ToolResult(
            success=True,
            data={"claims": claims_out, "summary": summary, "rules": RULES, "cache_dir": str(cache_dir)},
            duration_seconds=round(time.time() - start, 2),
        )
