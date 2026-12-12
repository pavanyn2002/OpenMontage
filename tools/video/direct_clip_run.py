"""Run engine for `direct_clip_search`: search, rank, then download per query.

Per query:

1. **Search phase.** Every selected source is searched concurrently
   (respecting the run deadline, a per-query budget and the
   `SearchFailureTracker` circuit breaker) and the candidates are pooled.
2. **Rank.** `tools.video.stock_sources.relevance.rank_pool` scores each candidate's
   text against the query (plus optional ``description`` / ``must_include``)
   and drops those under ``min_relevance``. Ties go to candidates whose
   known size/duration fit the filters, then to source order.
3. **Download phase** (skipped with ``search_only``). Best first until
   ``clips_per_query`` clips exist. A candidate whose declared size, HTTP
   ``Content-Length`` or streamed byte count passes ``max_file_mb`` is
   abandoned and reported in ``skipped_oversize``.

Time: each query gets ``max(2 x remaining / queries_left, 30 s)`` capped at
what is left, and its search phase at most 60 % of that, so one slow query
or source cannot eat the whole deadline. The run deadline still returns
partial results.

The deadline and the size cap are enforced by wrapping ``requests.get``
(`_requests_deadline`): adapters call it through `lib.http_retry`, which
looks it up at call time, so no adapter signature had to change.
"""
from __future__ import annotations

import contextvars
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

from tools.base_tool import ToolResult

from tools.video.stock_sources.relevance import DEFAULT_MIN_RELEVANCE  # noqa: E402  (re-exported)
DEFAULT_MAX_FILE_MB = 150.0
# A video file smaller than this is a listing, preview or stub, not footage.
DEFAULT_MIN_VIDEO_KB = 100.0
MIN_QUERY_BUDGET_SECONDS = 30.0
_FAIR_SHARE_MULTIPLIER = 2.0
_SEARCH_BUDGET_SHARE = 0.6
_SEARCH_ONLY_MAX_PER_QUERY = 15
_MAX_SEARCH_WORKERS = 8
_MAX_REPORTED_ERRORS = 25
_MB = 1024 * 1024

# `Candidate.extra` keys adapters use for a file size in bytes.
_DECLARED_SIZE_KEYS = ("file_size_bytes", "filesize", "size_bytes", "rendition_size")


class _DeadlineExceeded(TimeoutError):
    """Raised when the direct-clip-search wall-clock deadline is exhausted."""


class _QueryBudgetExceeded(Exception):
    """The current query used its share of the deadline."""


class _RunTimedOut(Exception):
    """The run deadline passed; carries where it happened."""

    def __init__(self, phase: str, *, query: str = "", source: str = "", clip_id: str = "") -> None:
        super().__init__(phase)
        self.phase = phase
        self.query = query
        self.source = source
        self.clip_id = clip_id


class _OversizeDownload(Exception):
    """A download passed the size cap. Not retryable by `lib.http_retry`."""

    def __init__(self, size_bytes: Optional[int], max_bytes: int, detected: str) -> None:
        super().__init__(f"{size_bytes} bytes > cap {max_bytes} ({detected})")
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes
        self.detected = detected


# ----------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------


def parse_settings(inputs: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Normalise tool inputs; returns ``(settings, error_message)``."""
    min_relevance = float(inputs.get("min_relevance", DEFAULT_MIN_RELEVANCE))
    if not 0.0 <= min_relevance <= 1.0:
        return {}, f"min_relevance must be between 0 and 1, got {min_relevance}"
    raw_cap = inputs.get("max_file_mb", DEFAULT_MAX_FILE_MB)
    max_file_mb = float(raw_cap) if raw_cap is not None else 0.0
    if max_file_mb < 0:
        return {}, f"max_file_mb must be >= 0 (0 disables the cap), got {max_file_mb}"
    raw_floor = inputs.get("min_video_kb", DEFAULT_MIN_VIDEO_KB)
    min_video_kb = float(raw_floor) if raw_floor is not None else 0.0
    if min_video_kb < 0:
        return {}, f"min_video_kb must be >= 0 (0 disables the floor), got {min_video_kb}"
    return {
        "output_dir": Path(inputs["output_dir"]),
        "filters": dict(inputs.get("filters") or {}),
        "clips_per_query": int(inputs.get("clips_per_query", 3)),
        "extract_thumbnails": bool(inputs.get("extract_thumbnails", True)),
        "skip_existing": bool(inputs.get("skip_existing", True)),
        "timeout_seconds": float(inputs.get("timeout_seconds", 600)),
        "min_relevance": min_relevance,
        "max_file_mb": max_file_mb,
        "min_video_kb": min_video_kb,
        "search_only": bool(inputs.get("search_only", False)),
    }, ""


def resolve_sources(source_names: Optional[list[str]], install_instructions: str):
    """Return the adapters to search, or a failed `ToolResult`."""
    from tools.video.stock_sources import (
        all_sources,
        available_sources,
        get_source,
        source_summary,
    )

    if not source_names:
        sources = available_sources()
    else:
        sources = []
        unavailable: list[str] = []
        known = {src.name: src for src in all_sources()}
        for name in source_names:
            s = known.get(name)
            if s is None:
                try:
                    s = get_source(name)
                except KeyError:
                    return ToolResult(
                        success=False,
                        error=f"Unknown stock source: {name!r}. "
                              f"Available: {[src.name for src in all_sources()]}",
                    )
            if s.is_available():
                sources.append(s)
            else:
                unavailable.append(name)
        if unavailable:
            summary = source_summary()
            return ToolResult(
                success=False,
                error=(
                    f"Requested sources unavailable: {', '.join(unavailable)}. "
                    f"Available: {', '.join(summary['available_source_names']) or 'none'}."
                ),
            )
    if not sources:
        return ToolResult(
            success=False,
            error="No stock sources available. " + install_instructions,
        )
    return sources


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------


class SearchRun:
    """One `direct_clip_search` call."""

    def __init__(self, *, settings: dict[str, Any], sources: list, start: float, failures) -> None:
        self.s = settings
        self.sources = sources
        self.start = start
        self.deadline = start + settings["timeout_seconds"]
        self.failures = failures
        max_mb = settings["max_file_mb"]
        self.max_bytes = int(max_mb * _MB) if max_mb > 0 else None
        self.clips_dir = settings["output_dir"] / "clips"
        self.thumbs_dir = settings["output_dir"] / "thumbnails"
        self.downloaded: list[dict] = []
        self.errors: list[dict] = []
        self.reused = 0
        self.per_source_counts: dict[str, int] = {s.name: 0 for s in sources}
        self.queries_started = 0
        self.dropped_low_relevance = 0
        self.skipped_oversize: list[dict] = []
        self.skipped_undersize: list[dict] = []
        self.query_reports: list[dict] = []
        self.candidates: list[dict] = []

    def run(self, queries: list[dict]) -> ToolResult:
        if not self.s["search_only"]:
            self.clips_dir.mkdir(parents=True, exist_ok=True)
            if self.s["extract_thumbnails"]:
                self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        try:
            for index, q_spec in enumerate(queries):
                if self._timed_out():
                    raise _RunTimedOut("query", query=q_spec.get("query", ""))
                self._run_query(q_spec, queries_left=len(queries) - index)
        except _RunTimedOut as t:
            return self._timeout_result(t)
        return self._final_result()

    def _timed_out(self) -> bool:
        return time.time() >= self.deadline

    def _run_query(self, q_spec: dict, *, queries_left: int) -> None:
        from tools.video.stock_sources.relevance import rank_pool

        query = q_spec["query"]
        slot_id = q_spec.get("slot_id", "")
        self.queries_started += 1
        now = time.time()
        budget = _query_budget_seconds(self.deadline - now, queries_left)
        query_deadline = min(self.deadline, now + budget)
        search_share = 1.0 if self.s["search_only"] else _SEARCH_BUDGET_SHARE
        search_deadline = min(query_deadline, now + budget * search_share)
        report = {
            "query": query, "slot_id": slot_id, "candidates_found": 0,
            "candidates_kept": 0, "dropped_low_relevance": 0, "clips": 0,
            "budget_exhausted": False,
        }
        self.query_reports.append(report)

        self.failures.start_query(query, slot_id)
        pool = self._search_all(q_spec, search_deadline, report)
        self.failures.end_query()

        kept, dropped = rank_pool(
            pool, q_spec, filters=self.s["filters"], min_relevance=self.s["min_relevance"]
        )
        report["candidates_found"] = len(pool)
        report["candidates_kept"] = len(kept)
        report["dropped_low_relevance"] = len(dropped)
        self.dropped_low_relevance += len(dropped)

        if self.s["search_only"]:
            limit = max(_SEARCH_ONLY_MAX_PER_QUERY, self.s["clips_per_query"])
            for rank, ranked in enumerate(kept[:limit], 1):
                self.candidates.append(self._candidate_record(ranked, rank, query, slot_id))
            return
        self._download_ranked(kept, query, slot_id, query_deadline, report)

    # --- search -------------------------------------------------------------

    def _search_all(self, q_spec: dict, search_deadline: float, report: dict) -> list:
        from tools.video.stock_sources import SearchFilters

        query = q_spec["query"]
        filters_in = self.s["filters"]
        filters = SearchFilters(
            kind=q_spec.get("kind", "video"),
            per_page=max(self.s["clips_per_query"] * 2, 10),  # fetch extra for ranking
            min_duration=filters_in.get("min_duration"),
            max_duration=filters_in.get("max_duration"),
            orientation=filters_in.get("orientation"),
            min_width=filters_in.get("min_width"),
        )
        eligible: list[tuple[int, Any]] = []
        for index, src in enumerate(self.sources):
            if self._timed_out():
                raise _RunTimedOut("search", query=query, source=src.name)
            if self.failures.is_tripped(src.name):
                self.failures.record_skip(src.name)
                continue
            eligible.append((index, src))

        outcomes = _search_concurrently(
            [src for _, src in eligible], query, filters, search_deadline
        )

        # Outcomes are recorded in source order, so reports stay deterministic.
        pool: list = []
        for (index, src), (status, value) in zip(eligible, outcomes):
            if status == "deadline":
                if self._timed_out():
                    raise _RunTimedOut("search", query=query, source=src.name)
                self.failures.record_skip(src.name)
                self._note_budget(report, stage="search", source=src.name)
            elif status == "error":
                self.errors.append({
                    "phase": "search",
                    "source": src.name,
                    "query": query,
                    "error": self.failures.record_failure(src.name, value),
                })
            else:
                self.failures.record_success(src.name)
                pool.extend((cand, index, rank) for rank, cand in enumerate(value))
        return pool

    def _note_budget(self, report: dict, *, stage: str, source: str = "") -> None:
        report["budget_exhausted"] = True
        entry = {
            "phase": "query_budget",
            "stage": stage,
            "query": report["query"],
            "slot_id": report["slot_id"],
            "error": f"per-query time budget exhausted during {stage}; moved to next query",
        }
        if source:
            entry["source"] = source
        self.errors.append(entry)

    # --- download -----------------------------------------------------------

    def _download_ranked(
        self, kept: list, query: str, slot_id: str, query_deadline: float, report: dict
    ) -> None:
        collected = 0
        for ranked in kept:
            if collected >= self.s["clips_per_query"]:
                break
            cand = ranked.candidate
            if self._timed_out():
                raise _RunTimedOut("download", query=query, source=cand.source, clip_id=cand.clip_id)
            if time.time() >= query_deadline:
                self._note_budget(report, stage="download")
                break
            try:
                if self._acquire(ranked, query, slot_id, query_deadline):
                    collected += 1
            except _QueryBudgetExceeded:
                self._note_budget(report, stage="download", source=cand.source)
                break
            finally:
                report["clips"] = collected

    def _acquire(self, ranked, query: str, slot_id: str, query_deadline: float) -> bool:
        """Download (or reuse) one ranked candidate; True if it became a clip."""
        cand = ranked.candidate
        src = self.sources[ranked.source_index]
        clip_id = cand.clip_id
        clip_path = self.clips_dir / f"{clip_id}{_guess_ext(cand)}"

        if self.s["skip_existing"] and clip_path.exists() and clip_path.stat().st_size > 1024:
            self.reused += 1
            thumb_path = self.thumbs_dir / f"{clip_id}.jpg"
            thumb = str(thumb_path) if thumb_path.exists() else ""
            self.downloaded.append(self._clip_record(ranked, query, slot_id, clip_path, thumb, True))
            return True

        declared = _declared_size_bytes(cand)
        if self.max_bytes and declared and declared > self.max_bytes:
            self._note_oversize(cand, query, slot_id, declared, "declared")
            return False
        if self._declared_too_small(cand, declared):
            self._note_undersize(cand, query, slot_id, declared)
            return False

        existed_before = clip_path.exists()
        try:
            with _requests_deadline(query_deadline, max_bytes=self.max_bytes):
                src.download(cand, clip_path)
        except _OversizeDownload as e:
            if not existed_before:
                _unlink_quietly(clip_path)
            self._note_oversize(cand, query, slot_id, e.size_bytes, e.detected)
            return False
        except _DeadlineExceeded:
            if not existed_before:
                _unlink_quietly(clip_path)
            if self._timed_out():
                raise _RunTimedOut("download", query=query, source=src.name, clip_id=clip_id)
            raise _QueryBudgetExceeded()
        except Exception as e:
            self.errors.append({
                "phase": "download",
                "clip_id": clip_id,
                "source": src.name,
                "error": f"{type(e).__name__}: {e}",
            })
            return False

        if not clip_path.exists() or clip_path.stat().st_size < 1024:
            self.errors.append({
                "phase": "download",
                "clip_id": clip_id,
                "source": src.name,
                "error": "Download produced empty or tiny file",
            })
            _unlink_quietly(clip_path)
            return False

        record = self._clip_record(ranked, query, slot_id, clip_path, "", False)
        self.downloaded.append(record)
        self.per_source_counts[src.name] = self.per_source_counts.get(src.name, 0) + 1
        if self.s["extract_thumbnails"] and cand.kind == "video":
            self._thumbnail(record, clip_path, query=query, source=src.name)
        return True

    def _thumbnail(self, record: dict, clip_path: Path, *, query: str, source: str) -> None:
        clip_id = record["clip_id"]
        if self._timed_out():
            raise _RunTimedOut("thumbnail", query=query, source=source, clip_id=clip_id)
        thumb_path = self.thumbs_dir / f"{clip_id}.jpg"
        try:
            _extract_mid_thumbnail(
                clip_path,
                thumb_path,
                timeout_seconds=remaining_seconds(self.deadline),
            )
            if thumb_path.exists():
                record["thumbnail"] = str(thumb_path)
        except _DeadlineExceeded:
            raise _RunTimedOut("thumbnail", query=query, source=source, clip_id=clip_id)
        except Exception:
            pass  # thumbnail failure is non-fatal

    def _declared_too_small(self, cand, declared: Optional[int]) -> bool:
        floor_kb = self.s["min_video_kb"]
        is_video = (getattr(cand, "kind", "") or "video") == "video"
        return bool(is_video and floor_kb and declared and declared < floor_kb * 1024)

    def _note_undersize(self, cand, query: str, slot_id: str, size_bytes: int) -> None:
        floor_kb = self.s["min_video_kb"]
        size_kb = round(size_bytes / 1024, 1)
        self.skipped_undersize.append({
            "clip_id": cand.clip_id,
            "source": cand.source,
            "query": query,
            "slot_id": slot_id,
            "size_kb": size_kb,
            "min_video_kb": floor_kb,
        })
        self.errors.append({
            "phase": "download",
            "clip_id": cand.clip_id,
            "source": cand.source,
            "error": f"undersize: declared {size_kb} KB < min_video_kb {floor_kb}; not footage, skipped",
        })

    def _note_oversize(
        self, cand, query: str, slot_id: str, size_bytes: Optional[int], detected: str
    ) -> None:
        size_mb = round(size_bytes / _MB, 2) if size_bytes else None
        cap_mb = self.s["max_file_mb"]
        self.skipped_oversize.append({
            "clip_id": cand.clip_id,
            "source": cand.source,
            "query": query,
            "slot_id": slot_id,
            "size_mb": size_mb,
            "max_file_mb": cap_mb,
            "detected": detected,
        })
        at_least = "at least " if detected == "stream" else ""
        self.errors.append({
            "phase": "download",
            "clip_id": cand.clip_id,
            "source": cand.source,
            "error": f"oversize: {at_least}{size_mb} MB > max_file_mb {cap_mb} ({detected}); skipped",
        })

    # --- records ------------------------------------------------------------

    def _clip_record(
        self, ranked, query: str, slot_id: str, clip_path: Path, thumbnail: str, reused: bool
    ) -> dict:
        cand = ranked.candidate
        return {
            "clip_id": cand.clip_id,
            "source": cand.source,
            "source_id": cand.source_id,
            "source_url": cand.source_url,
            "query": query,
            "slot_id": slot_id,
            "kind": cand.kind,
            "path": str(clip_path),
            "thumbnail": thumbnail,
            "duration": cand.duration,
            "width": cand.width,
            "height": cand.height,
            "creator": cand.creator,
            "license": cand.license,
            "source_tags": cand.source_tags,
            "relevance_score": ranked.score,
            "matched_terms": list(ranked.relevance.matched_terms),
            "skipped_existing": reused,
        }

    def _candidate_record(self, ranked, rank: int, query: str, slot_id: str) -> dict:
        cand = ranked.candidate
        declared = _declared_size_bytes(cand)
        return {
            "rank": rank,
            "query": query,
            "slot_id": slot_id,
            "clip_id": cand.clip_id,
            "source": cand.source,
            "source_id": cand.source_id,
            "source_url": cand.source_url,
            "download_url": cand.download_url,
            "thumbnail_url": cand.thumbnail_url,
            "kind": cand.kind,
            "duration": cand.duration,
            "width": cand.width,
            "height": cand.height,
            "creator": cand.creator,
            "license": cand.license,
            "source_tags": cand.source_tags,
            "relevance_score": ranked.score,
            "matched_terms": list(ranked.relevance.matched_terms),
            "declared_size_mb": round(declared / _MB, 2) if declared else None,
            "oversize": bool(self.max_bytes and declared and declared > self.max_bytes),
        }

    def _data(self) -> dict[str, Any]:
        data = {
            "output_dir": str(self.s["output_dir"]),
            "clips_downloaded": len([d for d in self.downloaded if not d.get("skipped_existing")]),
            "clips_reused": self.reused,
            "total_clips": len(self.downloaded),
            "per_source_counts": self.per_source_counts,
            "queries_run": self.queries_started,
            "resolved_sources": [s.name for s in self.sources],
            "clips": self.downloaded,
            "errors": self.errors[:_MAX_REPORTED_ERRORS],
            **self.failures.as_data(),
            "search_only": self.s["search_only"],
            "min_relevance": self.s["min_relevance"],
            "max_file_mb": self.s["max_file_mb"],
            "dropped_low_relevance": self.dropped_low_relevance,
            "skipped_oversize": self.skipped_oversize,
            "min_video_kb": self.s["min_video_kb"],
            "skipped_undersize": self.skipped_undersize,
            "query_reports": self.query_reports,
        }
        if self.s["search_only"]:
            data["candidates"] = self.candidates
        return data

    def _timeout_result(self, t: _RunTimedOut) -> ToolResult:
        elapsed = time.time() - self.start
        timeout_seconds = self.s["timeout_seconds"]
        return ToolResult(
            success=False,
            error=(
                f"Direct clip search timed out after {timeout_seconds:.1f}s "
                f"during {t.phase}."
            ),
            data={
                "timed_out": True,
                "phase": t.phase,
                "query": t.query,
                "source": t.source,
                "clip_id": t.clip_id,
                **self._data(),
                "elapsed_seconds": round(elapsed, 2),
                "timeout_seconds": timeout_seconds,
            },
            cost_usd=0.0,
            duration_seconds=round(elapsed, 2),
        )

    def _final_result(self) -> ToolResult:
        # Every search raised: the run learned nothing about whether
        # footage exists, so it must not read as an empty success that
        # sends the slots to paid generation.
        all_failed = self.failures.all_sources_failed
        return ToolResult(
            success=not all_failed,
            error=self.failures.summary_error() if all_failed else None,
            data=self._data(),
            cost_usd=0.0,
            duration_seconds=round(time.time() - self.start, 2),
        )


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _search_concurrently(
    sources: list, query: str, filters: Any, search_deadline: float
) -> list[tuple[str, Any]]:
    """Run every source's search at once; ``[(status, value)]`` in input order.

    status is ``ok`` (value: candidates), ``deadline`` or ``error`` (value:
    the exception). Each task runs in a copy of the caller's context so
    `lib.http_retry.deadline_scope` (a ContextVar) bounds its retry waits;
    the `requests.get` wrapper is process-wide and outlives every task.
    """
    if not sources:
        return []

    def search_one(src) -> tuple[str, Any]:
        try:
            remaining_seconds(search_deadline)
            return "ok", list(src.search(query, filters) or [])
        except _DeadlineExceeded as e:
            return "deadline", e
        except Exception as e:  # noqa: BLE001 - reported per source by the caller
            return "error", e

    with _requests_deadline(search_deadline):
        workers = min(len(sources), _MAX_SEARCH_WORKERS)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clip-search") as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, search_one, src)
                for src in sources
            ]
            return [f.result() for f in futures]


def _query_budget_seconds(remaining: float, queries_left: int) -> float:
    """Seconds the next query may use: twice its fair share, at least
    `MIN_QUERY_BUDGET_SECONDS`, never more than what is left."""
    if remaining <= 0:
        return 0.0
    fair = remaining / max(1, queries_left) * _FAIR_SHARE_MULTIPLIER
    return min(remaining, max(fair, MIN_QUERY_BUDGET_SECONDS))


def _declared_size_bytes(cand: Any) -> Optional[int]:
    """File size the adapter reported at search time, if any."""
    extra = getattr(cand, "extra", None) or {}
    if not isinstance(extra, dict):
        return None
    for key in _DECLARED_SIZE_KEYS:
        try:
            value = int(extra.get(key) or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _unlink_quietly(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _guess_ext(cand) -> str:
    """Extract a sensible file extension from a candidate's URL."""
    known = {".mp4", ".mov", ".mkv", ".webm", ".ogv", ".m4v",
             ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    path = urllib.parse.urlparse(cand.download_url).path
    ext = Path(path).suffix.lower()
    if ext in known:
        return ".jpg" if ext == ".jpeg" else ext
    return ".mp4" if cand.kind == "video" else ".jpg"


def remaining_seconds(deadline: float) -> float:
    remaining = deadline - time.time()
    if remaining <= 0:
        raise _DeadlineExceeded("direct_clip_search deadline exceeded")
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


def _content_length(response: Any) -> Optional[int]:
    headers = getattr(response, "headers", None) or {}
    try:
        raw = headers.get("Content-Length") or headers.get("content-length")
        return int(raw) if raw is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


def _close_quietly(response: Any) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


@contextmanager
def _requests_deadline(deadline: float, *, max_bytes: Optional[int] = None):
    """Clamp adapter requests calls to a deadline and, optionally, a size cap.

    Stock-source adapters are intentionally simple and call `requests.get`
    (through `lib.http_retry`, which looks it up at call time). Keeping the
    wrapper here avoids widening every adapter method signature while still
    preventing streaming downloads from running past the tool-level budget.
    The same deadline bounds the adapters' retry backoff
    (`lib.http_retry.deadline_scope`): a retry whose wait would overrun the
    budget is not attempted.

    With ``max_bytes``, a streaming GET whose ``Content-Length`` passes the
    cap is closed before its body is read, and one without a usable length
    is aborted as soon as the bytes received pass the cap. Both raise
    `_OversizeDownload`, which `lib.http_retry` does not retry and whose
    temp file it removes. Non-streaming calls (search JSON) are not capped.
    """
    import requests

    from lib.http_retry import deadline_scope

    original_get = requests.get

    def get_with_deadline(*args, **kwargs):
        remaining = remaining_seconds(deadline)
        kwargs["timeout"] = _clamp_timeout(kwargs.get("timeout"), remaining)
        response = original_get(*args, **kwargs)
        capped = bool(max_bytes) and bool(kwargs.get("stream"))
        if capped:
            declared = _content_length(response)
            if declared is not None and declared > max_bytes:
                _close_quietly(response)
                raise _OversizeDownload(declared, max_bytes, "content_length")
        original_iter_content = getattr(response, "iter_content", None)
        if callable(original_iter_content):
            def iter_content_with_deadline(*iter_args, **iter_kwargs):
                received = 0
                for chunk in original_iter_content(*iter_args, **iter_kwargs):
                    remaining_seconds(deadline)
                    if capped and chunk:
                        received += len(chunk)
                        if received > max_bytes:
                            raise _OversizeDownload(received, max_bytes, "stream")
                    yield chunk

            response.iter_content = iter_content_with_deadline
        return response

    requests.get = get_with_deadline
    try:
        with deadline_scope(deadline):
            yield
    finally:
        requests.get = original_get


def _extract_mid_thumbnail(
    video_path: Path,
    thumb_path: Path,
    *,
    timeout_seconds: float = 15,
) -> None:
    """Extract a single frame from the middle of the video via ffmpeg.

    This is deliberately simple — one frame, no CLIP, no motion score.
    The agent or user inspects the thumbnail visually to decide if the
    clip is a good match.
    """
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + timeout_seconds

    # Probe duration first
    probe_cmd = [
        "ffprobe", "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(video_path),
    ]
    try:
        probe_timeout = min(10, remaining_seconds(deadline))
        result = subprocess.run(
            probe_cmd, capture_output=True, text=True, timeout=probe_timeout
        )
        duration = float(result.stdout.strip() or "0")
    except (ValueError, subprocess.TimeoutExpired, FileNotFoundError):
        duration = 0

    # Seek to the middle (or 2 seconds in if duration unknown)
    seek_time = max(0.5, duration / 2) if duration > 1 else 2.0

    extract_cmd = [
        "ffmpeg", "-y",
        "-ss", str(round(seek_time, 2)),
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", "3",
        str(thumb_path),
    ]
    extract_timeout = min(15, remaining_seconds(deadline))
    subprocess.run(
        extract_cmd, capture_output=True, timeout=extract_timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
