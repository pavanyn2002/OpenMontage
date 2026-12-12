"""Stock image search: keyless archival stills, ranked, downloaded, on contact sheets.

Archival stills with slow movement are the default look of a documentary,
and the keyless stock adapters (NASA, Wikimedia Commons, Openverse, Library
of Congress, ESA, NOAA, ...) all answer ``SearchFilters(kind="image")``.
This tool is the still-image counterpart of ``direct_clip_search``:

1. Fan each query out across the image-capable sources that are available
   (or the ``sources`` given), asking adapters that can size-cap for at most
   ``max_width_px`` (Wikimedia then serves a 1920px thumbnail, not a
   7200px original).
2. Score every candidate's title/description/tags against the query
   (``stock_sources.relevance.score_candidate``), drop junk below
   ``min_relevance`` (zero overlap always), and keep the top ``per_query``.
3. Download the top ``download_per_query``; widths the source did not give
   (NASA gives none) are probed with PIL after download, and a file below
   ``min_width`` is discarded in favour of the next candidate.
4. Write ``<output_dir>/sheets/<slot_id or qNN>.jpg``: a grid of the
   candidates labelled with index, source, size, score and title.

Failure reporting follows ``direct_clip_search``: ``source_errors``,
``search_failed_queries``, ``all_sources_failed`` and ``skipped_sources``
(per-run circuit breaker from ``SearchFailureTracker``). On timeout the
result is ``success=False`` with ``timed_out=True`` and everything gathered
so far.
"""
from __future__ import annotations

import dataclasses
import re
import time
import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from tools.base_tool import (
    BaseTool,
    DependencyError,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

DEFAULT_PER_QUERY = 6
DEFAULT_DOWNLOAD_PER_QUERY = 2
DEFAULT_MIN_WIDTH = 1000
DEFAULT_MAX_WIDTH_PX = 1920
DEFAULT_TIMEOUT_SECONDS = 600.0
SEARCH_PER_PAGE_FLOOR = 10
MAX_REPORTED_ERRORS = 25
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff"}
from tools.video.stock_sources.relevance import DEFAULT_MIN_RELEVANCE  # noqa: E402

_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class _DeadlineExceeded(TimeoutError):
    """The tool's wall-clock budget ran out; ``str(exc)`` names the phase."""


def _supports_image(source: Any) -> bool:
    return bool((getattr(source, "supports", None) or {}).get("image"))


class StockImageSearch(BaseTool):
    name = "stock_image_search"
    version = "0.1.0"
    tier = ToolTier.SOURCE
    capability = "image_acquisition"
    provider = "openmontage"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.HYBRID  # local disk + network APIs

    dependencies = ["python:requests", "python:PIL"]
    install_instructions = (
        "No API keys needed: nasa, wikimedia, openverse, loc, esa, noaa and other "
        "keyless stock sources answer image searches. Optional keyed sources "
        "(UNSPLASH_ACCESS_KEY, PEXELS_API_KEY, NARA_API_KEY) add more results."
    )
    agent_skills = []

    capabilities = [
        "multi_source_image_search",
        "relevance_ranking",
        "image_download",
        "contact_sheet",
    ]
    supports = {
        "multi_source": True,
        "keyless": True,
        "contact_sheets": True,
        "size_capped_downloads": True,
    }
    best_for = [
        "archival stills for documentaries (NASA, Wikimedia Commons, LOC, Openverse)",
        "real photographs, maps and documents for still-image slots, with license provenance",
        "picking shots by eye from one labelled contact sheet per slot",
    ]
    not_good_for = [
        "generated or stylised imagery (use image_selector)",
        "video footage (use direct_clip_search)",
    ]
    fallback_tools = ["image_selector"]

    input_schema = {
        "type": "object",
        "required": ["output_dir", "queries"],
        "properties": {
            "output_dir": {
                "type": "string",
                "description": "Directory for images/, thumbs/ and sheets/.",
            },
            "queries": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": ["object", "string"],
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string", "description": "Search text."},
                        "slot_id": {"type": "string", "description": "Names the contact sheet."},
                        "description": {
                            "type": "string",
                            "description": "What the shot should show; breaks ranking ties.",
                        },
                        "must_include": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Words/phrases a candidate's metadata must contain.",
                        },
                    },
                },
            },
            "sources": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Source names (e.g. ['nasa','wikimedia']). Default: all "
                               "available sources that support images.",
            },
            "per_query": {"type": "integer", "default": DEFAULT_PER_QUERY, "minimum": 1,
                          "maximum": 24, "description": "Ranked candidates kept per query."},
            "download": {"type": "boolean", "default": True},
            "download_per_query": {"type": "integer", "default": DEFAULT_DOWNLOAD_PER_QUERY,
                                   "minimum": 0, "maximum": 24},
            "min_width": {"type": "integer", "default": DEFAULT_MIN_WIDTH, "minimum": 0,
                          "description": "Known widths below this are dropped; unknown "
                                         "widths are probed after download."},
            "max_width_px": {"type": "integer", "default": DEFAULT_MAX_WIDTH_PX, "minimum": 120,
                             "description": "Size cap passed to adapters that can serve a "
                                            "resized rendition (Wikimedia thumbnails)."},
            "min_relevance": {"type": "number", "default": DEFAULT_MIN_RELEVANCE,
                              "minimum": 0, "maximum": 1,
                              "description": "Fraction of query words a candidate's metadata "
                                             "must contain. Zero overlap is always dropped."},
            "contact_sheet": {"type": "boolean", "default": True},
            "timeout_seconds": {"type": "number", "default": DEFAULT_TIMEOUT_SECONDS,
                                "minimum": 0.01},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=1000, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=1, retryable_errors=["timeout", "rate_limit"])
    side_effects = [
        "downloads images to <output_dir>/images/",
        "downloads preview thumbnails to <output_dir>/thumbs/",
        "writes contact sheets to <output_dir>/sheets/",
        "calls external stock APIs",
    ]
    user_visible_verification = [
        "Look at <output_dir>/sheets/<slot>.jpg and pick by index",
        "Open the picked file in <output_dir>/images/ to check it at full size",
    ]

    def get_status(self) -> ToolStatus:
        try:
            self.check_dependencies()
            from tools.video.stock_sources import available_sources

            if any(_supports_image(s) for s in available_sources()):
                return ToolStatus.AVAILABLE
        except (DependencyError, ImportError):
            pass
        return ToolStatus.UNAVAILABLE

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        try:
            from tools.video.stock_sources import source_catalog

            menu = [e for e in source_catalog() if (e.get("supports") or {}).get("image")]
        except Exception:  # noqa: BLE001 - discovery must not break the registry
            menu = []
        available = [e["name"] for e in menu if e["status"] == "available"]
        info["source_provider_menu"] = menu
        info["source_provider_summary"] = {
            "configured": len(available),
            "total": len(menu),
            "available_source_names": available,
            "unavailable_source_names": [e["name"] for e in menu if e["name"] not in available],
        }
        return info

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        start = time.time()
        try:
            opts = _Options.from_inputs(inputs)
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(success=False, error=f"Invalid input: {exc}")
        try:
            sources, error = _resolve_sources(opts.sources)
            if error:
                return ToolResult(success=False, error=error)
            return _SearchRun(opts, sources, start).execute()
        except Exception as exc:  # noqa: BLE001 - tool boundary
            import traceback

            return ToolResult(
                success=False,
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}",
            )


# ----------------------------------------------------------------------
# Inputs and sources
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Options:
    output_dir: Path
    queries: tuple[dict[str, Any], ...]
    sources: Optional[tuple[str, ...]]
    per_query: int
    download: bool
    download_per_query: int
    min_width: int
    max_width_px: int
    min_relevance: float
    contact_sheet: bool
    timeout_seconds: float

    @classmethod
    def from_inputs(cls, inputs: dict[str, Any]) -> "_Options":
        if not inputs.get("output_dir"):
            raise ValueError("output_dir is required")
        queries = tuple(_normalize_query(q) for q in inputs.get("queries") or ())
        if not queries:
            raise ValueError("queries must list at least one query")
        sources = inputs.get("sources")
        return cls(
            output_dir=Path(inputs["output_dir"]),
            queries=queries,
            sources=tuple(sources) if sources else None,
            per_query=max(1, int(inputs.get("per_query", DEFAULT_PER_QUERY))),
            download=bool(inputs.get("download", True)),
            download_per_query=max(0, int(inputs.get("download_per_query",
                                                     DEFAULT_DOWNLOAD_PER_QUERY))),
            min_width=max(0, int(inputs.get("min_width", DEFAULT_MIN_WIDTH))),
            max_width_px=max(120, int(inputs.get("max_width_px", DEFAULT_MAX_WIDTH_PX))),
            min_relevance=float(inputs.get("min_relevance", DEFAULT_MIN_RELEVANCE)),
            contact_sheet=bool(inputs.get("contact_sheet", True)),
            timeout_seconds=float(inputs.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
        )


def _normalize_query(spec: Any) -> dict[str, Any]:
    if isinstance(spec, str):
        spec = {"query": spec}
    if not isinstance(spec, dict) or not str(spec.get("query") or "").strip():
        raise ValueError(f"each query needs a non-empty 'query': {spec!r}")
    must = spec.get("must_include") or []
    if isinstance(must, str):
        must = [must]
    return {
        "query": str(spec["query"]).strip(),
        "slot_id": str(spec.get("slot_id") or ""),
        "description": str(spec.get("description") or ""),
        "must_include": [str(m) for m in must],
    }


def _resolve_sources(names: Optional[tuple[str, ...]]) -> tuple[list[Any], Optional[str]]:
    from tools.video import stock_sources

    if not names:
        sources = [s for s in stock_sources.available_sources() if _supports_image(s)]
        if not sources:
            return [], "No image-capable stock sources are available."
        return sources, None
    known = {s.name: s for s in stock_sources.all_sources()}
    image_names = sorted(n for n, s in known.items() if _supports_image(s))
    unknown = [n for n in names if n not in known]
    if unknown:
        return [], f"Unknown stock source(s): {', '.join(unknown)}. Image sources: {', '.join(image_names)}."
    no_image = [n for n in names if not _supports_image(known[n])]
    if no_image:
        return [], f"Source(s) without image search: {', '.join(no_image)}. Image sources: {', '.join(image_names)}."
    unavailable = [n for n in names if not known[n].is_available()]
    if unavailable:
        return [], f"Requested sources unavailable (missing keys?): {', '.join(unavailable)}."
    return [known[n] for n in names], None


# ----------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------


@dataclass
class _Ranked:
    source: Any
    cand: Any
    title: str
    score: Optional[float]               # None: the candidate had no text to judge
    matched: list[str]
    record: dict[str, Any] = field(default_factory=dict)


class _SearchRun:
    def __init__(self, opts: _Options, sources: list[Any], start: float) -> None:
        from tools.video.stock_sources.base import SearchFailureTracker

        self.opts = opts
        self.sources = sources
        self.start = start
        self.deadline = start + opts.timeout_seconds
        self.tracker = SearchFailureTracker()
        self.results: list[dict[str, Any]] = []
        self.sheets: list[str] = []
        self.errors: list[dict[str, Any]] = []
        self.counts = {s.name: {"candidates": 0, "downloaded": 0} for s in sources}
        self.queries_run = 0
        self._sheet_names: set[str] = set()

    def execute(self) -> ToolResult:
        try:
            for index, spec in enumerate(self.opts.queries, start=1):
                self._check_deadline("query")
                self.queries_run += 1
                self._run_query(index, spec)
        except _DeadlineExceeded as exc:
            return self._timeout_result(str(exc))
        elapsed = round(time.time() - self.start, 2)
        failed = self.tracker.all_sources_failed
        return ToolResult(
            success=not failed,
            error=self.tracker.summary_error() if failed else None,
            data=self._data(),
            cost_usd=0.0,
            duration_seconds=elapsed,
        )

    def _check_deadline(self, phase: str) -> None:
        if time.time() >= self.deadline:
            raise _DeadlineExceeded(phase)

    def _run_query(self, index: int, spec: dict[str, Any]) -> None:
        entry: dict[str, Any] = {**spec, "candidates": [], "sheet": None,
                                 "dropped_low_relevance": 0, "dropped_small": 0}
        self.results.append(entry)
        found = self._search(spec)
        ranked, low, small = self._rank(spec, found)
        entry["dropped_low_relevance"] = low
        entry["dropped_small"] = small
        entry["candidates"] = [r.record for r in ranked]
        if self.opts.download and self.opts.download_per_query:
            self._download_top(ranked)
        if self.opts.contact_sheet and ranked:
            entry["sheet"] = self._contact_sheet(index, spec, ranked)

    # --- search ---------------------------------------------------------

    def _search(self, spec: dict[str, Any]) -> list[tuple[Any, Any]]:
        from tools.video.stock_sources import SearchFilters

        filters = SearchFilters(
            kind="image",
            per_page=max(self.opts.per_query * 2, SEARCH_PER_PAGE_FLOOR),
            min_width=self.opts.min_width or None,
            max_width=self.opts.max_width_px,
        )
        found: list[tuple[Any, Any]] = []
        self.tracker.start_query(spec["query"], spec["slot_id"])
        try:
            for src in self.sources:
                self._check_deadline("search")
                if self.tracker.is_tripped(src.name):
                    self.tracker.record_skip(src.name)
                    continue
                try:
                    with _requests_deadline(self.deadline):
                        candidates = src.search(spec["query"], filters)
                except _DeadlineExceeded:
                    raise
                except Exception as exc:  # noqa: BLE001 - reported per source
                    self.errors.append({"phase": "search", "source": src.name,
                                        "query": spec["query"],
                                        "error": self.tracker.record_failure(src.name, exc)})
                    continue
                self.tracker.record_success(src.name)
                found.extend((src, c) for c in candidates if (c.kind or "image") == "image")
        finally:
            self.tracker.end_query()
        return found

    def _rank(self, spec: dict[str, Any], found: list[tuple[Any, Any]]):
        from tools.video.stock_sources.relevance import rank_pool

        source_index = {src.name: i for i, src in enumerate(self.sources)}
        by_clip: dict[str, Any] = {}
        pool, seen_urls, small = [], set(), 0
        for order, (src, cand) in enumerate(found):
            url = cand.download_url or cand.clip_id
            if url in seen_urls or cand.clip_id in by_clip:
                continue
            seen_urls.add(url)
            if cand.width and self.opts.min_width and cand.width < self.opts.min_width:
                small += 1
                continue
            by_clip[cand.clip_id] = src
            pool.append((_titled(cand), source_index.get(src.name, len(source_index)), order))
        query_spec = {"query": spec["query"], "description": spec["description"],
                      "must_include": spec["must_include"]}
        ranked, dropped = rank_pool(pool, query_spec, min_relevance=self.opts.min_relevance)
        low = len(dropped)
        kept = []
        for item in ranked:
            if item.score == 0:
                low += 1
                continue
            cand = item.candidate
            kept.append(_Ranked(by_clip[cand.clip_id], cand, _title_of(cand), item.score,
                                list(item.relevance.matched_terms)))
        top = kept[: self.opts.per_query]
        for index, ranked in enumerate(top, start=1):
            ranked.record = _candidate_record(index, ranked)
            self.counts[ranked.source.name]["candidates"] += 1
        return top, low, small

    # --- download -------------------------------------------------------

    def _download_top(self, ranked: list[_Ranked]) -> None:
        got = 0
        for item in ranked:
            if got >= self.opts.download_per_query:
                return
            self._check_deadline("download")
            if self._download_one(item):
                got += 1

    def _download_one(self, item: _Ranked) -> bool:
        cand = item.cand
        path = self.opts.output_dir / "images" / f"{_safe_name(cand.clip_id)}{_guess_ext(cand.download_url)}"
        reused = path.is_file() and path.stat().st_size > 0
        if not reused:
            try:
                with _requests_deadline(self.deadline):
                    item.source.download(cand, path)
            except _DeadlineExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 - try the next candidate
                message = f"{type(exc).__name__}: {exc}"[:400]
                item.record["download_error"] = message
                self.errors.append({"phase": "download", "source": item.source.name,
                                    "clip_id": cand.clip_id, "error": message})
                return False
        size = _probe_size(path)
        reason = "not_an_image" if size is None else (
            "below_min_width" if self.opts.min_width and size[0] < self.opts.min_width else ""
        )
        if reason:
            item.record["rejected_reason"] = reason
            _unlink(path)
            return False
        item.record.update(width=size[0], height=size[1], downloaded=True,
                           path=str(path), reused_existing=reused)
        if not item.record["original_width"]:
            item.record.update(original_width=size[0], original_height=size[1])
        self.counts[item.source.name]["downloaded"] += 1
        return True

    # --- contact sheet --------------------------------------------------

    def _contact_sheet(self, index: int, spec: dict[str, Any], ranked: list[_Ranked]) -> str:
        from lib.contact_sheet import SheetTile, render_contact_sheet

        tiles = []
        for item in ranked:
            self._check_deadline("contact_sheet")
            rec = item.record
            image = Path(rec["path"]) if rec.get("path") else self._fetch_thumbnail(item)
            size = f"{rec['width']}x{rec['height']}" if rec["width"] else "size ?"
            flag = "  [downloaded]" if rec.get("downloaded") else ""
            label = f"#{rec['index']}  {rec['source']}  {size}  score {rec['relevance_score']:.2f}{flag}"
            tiles.append(SheetTile(image, label, rec["title"]))
        name = _safe_name(spec["slot_id"]) or f"q{index:02d}"
        if name in self._sheet_names:
            name = f"{name}_q{index:02d}"
        self._sheet_names.add(name)
        out = render_contact_sheet(tiles, self.opts.output_dir / "sheets" / f"{name}.jpg")
        self.sheets.append(str(out))
        return str(out)

    def _fetch_thumbnail(self, item: _Ranked) -> Optional[Path]:
        cand = item.cand
        fetch = getattr(item.source, "download_thumbnail", None)
        if not callable(fetch) and not _is_http_url(cand.thumbnail_url):
            return None
        path = self.opts.output_dir / "thumbs" / f"{_safe_name(cand.clip_id)}.jpg"
        if not (path.is_file() and path.stat().st_size > 0):
            try:
                with _requests_deadline(self.deadline):
                    if callable(fetch):
                        fetch(cand, path)
                    else:
                        from tools.video.stock_sources.wikimedia import polite_download

                        polite_download(cand.thumbnail_url, path, timeout=60)
            except _DeadlineExceeded:
                raise
            except Exception:  # noqa: BLE001 - a missing preview is not fatal
                return None
        item.record["thumbnail_path"] = str(path)
        return path

    # --- results --------------------------------------------------------

    def _data(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.opts.output_dir),
            "resolved_sources": [s.name for s in self.sources],
            "queries_run": self.queries_run,
            "results": self.results,
            "sheets": list(self.sheets),
            "per_source_counts": self.counts,
            "candidates_total": sum(c["candidates"] for c in self.counts.values()),
            "downloaded_total": sum(c["downloaded"] for c in self.counts.values()),
            "errors": self.errors[:MAX_REPORTED_ERRORS],
            **self.tracker.as_data(),
            "elapsed_seconds": round(time.time() - self.start, 2),
        }

    def _timeout_result(self, phase: str) -> ToolResult:
        data = {**self._data(), "timed_out": True, "phase": phase,
                "timeout_seconds": self.opts.timeout_seconds}
        return ToolResult(
            success=False,
            error=(f"stock_image_search timed out after {self.opts.timeout_seconds:.1f}s "
                   f"during {phase}; partial results returned."),
            data=data,
            cost_usd=0.0,
            duration_seconds=data["elapsed_seconds"],
        )


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _titled(cand: Any) -> Any:
    """The candidate with its cleaned title in ``extra["title"]`` for scoring."""
    title = _title_of(cand)
    extra = dict(cand.extra or {})
    if extra.get("title") == title:
        return cand
    extra["title"] = title
    return dataclasses.replace(cand, extra=extra) if dataclasses.is_dataclass(cand) else cand


def _title_of(cand: Any) -> str:
    title = str((cand.extra or {}).get("title") or "").strip()
    if title.startswith("File:"):
        title = title[len("File:"):]
    return title or (cand.source_tags or "")[:120].strip() or cand.clip_id


def _candidate_record(index: int, item: _Ranked) -> dict[str, Any]:
    cand = item.cand
    extra = cand.extra or {}
    return {
        "index": index,
        "source": cand.source,
        "provider": getattr(item.source, "provider", None) or cand.source,
        "source_id": cand.source_id,
        "clip_id": cand.clip_id,
        "title": item.title,
        "source_url": cand.source_url,
        "download_url": cand.download_url,
        "thumbnail_url": cand.thumbnail_url,
        "original_url": extra.get("original_url") or cand.download_url,
        "license": cand.license,
        "creator": cand.creator,
        "width": cand.width,
        "height": cand.height,
        "original_width": extra.get("original_width") or cand.width,
        "original_height": extra.get("original_height") or cand.height,
        "relevance_score": item.score,
        "matched_terms": list(item.matched),
        "downloaded": False,
        "path": None,
        "thumbnail_path": None,
    }


def _safe_name(value: str) -> str:
    return _UNSAFE_NAME_RE.sub("_", value or "").strip("._-")[:80]


def _guess_ext(url: str) -> str:
    ext = Path(urllib.parse.urlsplit(url or "").path).suffix.lower()
    if ext in _IMAGE_EXTS:
        return ".jpg" if ext == ".jpeg" else ext
    return ".jpg"


def _is_http_url(url: str) -> bool:
    return urllib.parse.urlsplit(url or "").scheme in ("http", "https")


def _probe_size(path: Path) -> Optional[tuple[int, int]]:
    from PIL import Image

    try:
        with Image.open(path) as img:
            return int(img.width), int(img.height)
    except Exception:  # noqa: BLE001 - not an image PIL can read
        return None


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _remaining(deadline: float) -> float:
    remaining = deadline - time.time()
    if remaining <= 0:
        raise _DeadlineExceeded("request")
    return remaining


def _clamp_timeout(timeout: Any, remaining: float) -> Any:
    if timeout is None:
        return remaining
    if isinstance(timeout, tuple):
        return tuple(min(float(part), remaining) for part in timeout)
    try:
        return min(float(timeout), remaining)
    except (TypeError, ValueError):
        return remaining


@contextmanager
def _requests_deadline(deadline: float) -> Iterator[None]:
    """Clamp adapter ``requests.get`` calls and retry waits to the deadline.

    Same approach as ``direct_clip_search``: adapters look ``requests.get``
    up at call time (through ``lib.http_retry``), so wrapping it here bounds
    every request and streamed chunk without widening adapter signatures.
    """
    import requests

    from lib.http_retry import deadline_scope

    original_get = requests.get

    def get_with_deadline(*args: Any, **kwargs: Any) -> Any:
        kwargs["timeout"] = _clamp_timeout(kwargs.get("timeout"), _remaining(deadline))
        response = original_get(*args, **kwargs)
        original_iter = getattr(response, "iter_content", None)
        if callable(original_iter):
            def iter_with_deadline(*a: Any, **kw: Any) -> Iterator[bytes]:
                for chunk in original_iter(*a, **kw):
                    _remaining(deadline)
                    yield chunk

            response.iter_content = iter_with_deadline
        return response

    requests.get = get_with_deadline
    try:
        with deadline_scope(deadline):
            yield
    finally:
        requests.get = original_get
