"""Unified protocol for stock media source adapters.

Every source (Pexels, Archive.org, NASA, Wikimedia, Unsplash, ...)
implements the same small interface. The corpus builder fans out across
all enabled sources, normalises their results into `Candidate` objects,
downloads what it decides to keep, and writes everything to the local
corpus. During selection the agent never sees which source a clip came
from — it only sees `ClipRecord` rows retrieved by similarity.

Design intent
-------------
- **Separation of concerns.** Adapters handle API shape, licensing
  metadata, and downloading. `lib/corpus.py` handles indexing and
  retrieval math. The agent handles WHAT to search for and WHICH
  results to accept.
- **Interchangeable.** Any adapter satisfies the same protocol, so the
  corpus builder can iterate `for src in sources: src.search(q, f)`
  without branching on source type.
- **Dumb by design.** No ranking, no de-dup, no filtering beyond what
  the API itself accepts. Judgment work happens after embedding, in
  the agent. Adapters just convert "API JSON" → "normalised Candidate".

Adding a new source
-------------------
1. Create `tools/video/stock_sources/<name>.py` with a class that
   satisfies `StockSource` — a `name` attribute plus `is_available`,
   `search`, and `download` methods.
2. Normalise the API's response into `Candidate` objects. Keep every
   field the corpus might later want to display or attribute (creator,
   licence, source URL, description/tags for the text channel of the
   CLIP fused ranking).
3. Give the class a stable `name` attribute and optional discoverability
   metadata such as `display_name`, `install_instructions`, `supports`,
   and `priority`. The package auto-discovers concrete adapters.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable


@dataclass
class Candidate:
    """One pre-download search result, normalised across sources.

    A `Candidate` is what a source adapter returns from `search()`. It
    carries everything the corpus builder needs to decide whether to
    download, plus the provenance fields that later get copied into the
    `ClipRecord`.

    Fields that don't apply to a given kind default to zero/empty — for
    an image, `duration` is 0.0; for a source that doesn't expose fps,
    `extra` may hold it or it may be absent entirely. Adapters should
    populate as much as they cheaply can and leave the rest alone.
    """

    source: str                             # adapter name, e.g. "pexels"
    source_id: str                          # unique within that source
    source_url: str                         # landing page (human readable)
    download_url: str                       # direct file URL
    kind: str                               # "video" or "image"
    width: int = 0
    height: int = 0
    duration: float = 0.0                   # seconds (0 for images)
    creator: str = ""                       # attribution name
    license: str = ""                       # licence string or URL
    source_tags: str = ""                   # title + description + tags joined
    thumbnail_url: str = ""                 # for previews and image-fallback embeds
    extra: dict[str, Any] = field(default_factory=dict)  # source-specific junk

    @property
    def clip_id(self) -> str:
        """Stable ID used as the corpus row key.

        Format is ``"<source>_<source_id>"``. Matches the convention in
        `lib/corpus.ClipRecord`, so the corpus builder can copy this
        directly when it materialises the row.
        """
        return f"{self.source}_{self.source_id}"


def stable_url_id(url: str) -> str:
    """Return a process-independent identifier for a URL-backed result.

    Python's built-in ``hash`` is randomized between interpreter processes, so
    it cannot identify cached media or corpus rows across separate runs.
    """
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


@dataclass
class SearchFilters:
    """Filters a source adapter applies when searching.

    Not every source supports every filter — adapters MAY ignore fields
    they don't understand. The corpus builder sets these liberally and
    trusts each source to do the best it can with what it has. The
    missing filters are caught later by the agent at retrieval time.
    """

    kind: str = "video"                     # "video", "image", or "any"
    min_duration: Optional[float] = None    # seconds; None = no floor
    max_duration: Optional[float] = None    # seconds; None = no ceiling
    orientation: Optional[str] = None       # "landscape" | "portrait" | "square"
    min_width: Optional[int] = None         # resolution floor in pixels
    # Size cap in pixels for adapters that can serve a resized rendition
    # (e.g. Wikimedia thumbnails, transcoded derivatives). None = adapter default.
    max_width: Optional[int] = None
    per_page: int = 20
    page: int = 1


@runtime_checkable
class StockSource(Protocol):
    """Protocol every stock source adapter must satisfy.

    Attributes
    ----------
    name:
        Stable key used in the corpus (becomes the prefix of each
        `ClipRecord.clip_id`) and in any agent-facing source list. Do
        NOT change it after a corpus has been built against it —
        existing rows would orphan.

    Methods
    -------
    is_available:
        Cheap, non-network check. Answers "does the environment have
        the keys / dependencies this source needs?" The corpus builder
        silently skips unavailable sources during fan-out.

    search:
        Returns a flat list of `Candidate` objects in whatever order
        the source's own relevance ranking gave them. An empty list
        means exactly one thing: the source answered and nothing
        matched. Any failure to get an answer (connection error,
        timeout, 401/403, 429, 5xx, unparseable body) MUST raise —
        never `return []` from an `except`. Callers classify the
        exception with `lib.http_retry.classify_failure` and report it
        per source (`source_errors`), so a dead source is never
        mistaken for "no footage exists". Send GETs through
        `lib.http_retry.get_with_retry` so transient failures are
        retried before they are reported.

    download:
        Saves the candidate's file to `out_path` (creating parent
        directories if needed) and returns the final path, raising on
        failure. Use `lib.http_retry.download_to_path`, which retries
        transient failures and writes atomically (temp file + rename,
        non-empty check). This is a blocking call; any caching is the
        corpus builder's responsibility, not the adapter's.
    """

    name: str

    def is_available(self) -> bool: ...

    def search(self, query: str, filters: SearchFilters) -> list[Candidate]: ...

    def download(self, candidate: Candidate, out_path: Path) -> Path: ...


def hydrate_all(items: list[Any], hydrate: Any) -> list[Candidate]:
    """Run a per-item ``hydrate(item) -> Candidate | None`` over search hits.

    One item whose metadata fetch fails is skipped. If every item failed,
    the source never answered the question, so the last error is raised
    instead of returning ``[]`` ("nothing matched").
    """
    out: list[Candidate] = []
    last_error: Optional[BaseException] = None
    failures = 0
    for item in items:
        try:
            cand = hydrate(item)
        except Exception as exc:  # noqa: BLE001 - counted, re-raised below
            failures += 1
            last_error = exc
            continue
        if cand is not None:
            out.append(cand)
    if items and failures == len(items) and last_error is not None:
        raise last_error
    return out


@dataclass
class SearchFailureTracker:
    """Per-run record of which source searches failed, for tool results.

    Fan-out tools (`direct_clip_search`, `corpus_builder`) call
    `start_query` before searching a query's sources, then
    `record_success` / `record_failure` per source search, then
    `end_query`. The result payload carries:

    - ``source_errors``: ``{source: "<kind>: <ExcType>: <message>"}``, first
      failure per source; kind is one of transport, auth, rate_limit,
      server, client, error (see `lib.http_retry.classify_failure`).
    - ``search_failed_queries``: queries (with ``slot_id``) for which at
      least one source failed and none answered, i.e. "no footage" there
      is unknown, not established.
    - ``all_sources_failed``: at least one search ran and none answered.
    - ``skipped_sources``: sources the per-run circuit breaker stopped
      asking (see `is_tripped`); their skipped queries still count as
      failed for that source.
    """

    source_errors: dict[str, str] = field(default_factory=dict)
    search_failed_queries: list[dict[str, Any]] = field(default_factory=list)
    attempts: int = 0
    successes: int = 0
    _query: Optional[dict[str, Any]] = None
    _consecutive: dict[str, int] = field(default_factory=dict)
    _tripped: dict[str, bool] = field(default_factory=dict)

    def start_query(self, query: str, slot_id: str = "") -> None:
        self._query = {"query": query, "slot_id": slot_id, "sources": [], "ok": False}

    def record_success(self, source: str) -> None:
        self.attempts += 1
        self.successes += 1
        self._consecutive[source] = 0
        if self._query is not None:
            self._query["ok"] = True

    def record_failure(self, source: str, exc: BaseException) -> str:
        from lib.http_retry import classify_failure, describe_failure

        message = describe_failure(exc)
        self.attempts += 1
        self.source_errors.setdefault(source, message)
        self._mark_query_failed(source)
        kind = classify_failure(exc)
        if kind in _BREAKER_THRESHOLDS:
            self._consecutive[source] = self._consecutive.get(source, 0) + 1
            if self._consecutive[source] >= _BREAKER_THRESHOLDS[kind]:
                self._tripped[source] = True
        return message

    def is_tripped(self, source: str) -> bool:
        """True once a source has failed in a way retrying will not fix.

        A dead host costs ``max_attempts x timeout`` per query; a rejected
        key fails every query identically. Callers skip tripped sources
        for the rest of the run and call `record_skip` instead.
        """
        return self._tripped.get(source, False)

    def record_skip(self, source: str) -> None:
        self._mark_query_failed(source)

    def _mark_query_failed(self, source: str) -> None:
        if self._query is not None:
            self._query["sources"].append(source)

    def end_query(self) -> None:
        q = self._query
        self._query = None
        if q is not None and q["sources"] and not q["ok"]:
            self.search_failed_queries.append(
                {"query": q["query"], "slot_id": q["slot_id"], "sources": q["sources"]}
            )

    @property
    def all_sources_failed(self) -> bool:
        return self.attempts > 0 and self.successes == 0

    def summary_error(self) -> str:
        details = "; ".join(f"{src}: {msg}" for src, msg in self.source_errors.items())
        return (
            f"All {len(self.source_errors)} stock sources failed to search "
            f"({self.attempts} attempt(s), none answered). This is a source "
            f"failure, not an empty result; retry later or use other sources. "
            f"{details}"
        )[:800]

    def as_data(self) -> dict[str, Any]:
        return {
            "source_errors": dict(self.source_errors),
            "search_failed_queries": [dict(q) for q in self.search_failed_queries],
            "all_sources_failed": self.all_sources_failed,
            "skipped_sources": sorted(self._tripped),
        }


# Consecutive failures of a kind (after the adapter's own retries) that make
# a run stop asking a source. Auth failures are deterministic; transport and
# server failures get one more chance in case the first was a blip.
_BREAKER_THRESHOLDS = {"auth": 1, "transport": 2, "server": 2, "rate_limit": 2}
