"""Direct clip search: lightweight provider-agnostic stock footage acquisition.

This tool replaces the heavy corpus_builder → clip_search pipeline when
you already know what you want and just need clips downloaded fast. It
uses the same StockSource adapter protocol (Pexels, Archive.org, NASA,
Wikimedia, Unsplash, ...) but skips CLIP embeddings, motion scoring,
index.jsonl, and .npy files entirely.

When to use this instead of corpus_builder
------------------------------------------
- You have a shot list and know the queries for each slot.
- You want clips downloaded in minutes, not tens of minutes.
- You plan to inspect thumbnails yourself (or via a sub-agent) rather
  than relying on CLIP similarity ranking.
- You are doing act-by-act production and can reuse clips across acts
  by pointing at previously downloaded directories.

When to use corpus_builder instead
----------------------------------
- You need CLIP-based semantic ranking (clip_search.rank_for_slot).
- You have 50+ slots and want automated diversification.
- The visual match between query text and actual footage matters more
  than speed.

What it does per query
----------------------
1. Search every available (or specified) StockSource adapter and pool
   the candidates.
2. Rank the pool by text relevance to the query (title/description/tags,
   `tools/video/stock_sources/relevance.py`) and drop candidates under
   `min_relevance`, so the source that answers first no longer wins.
3. Download the best `clips_per_query`, skipping any file over
   `max_file_mb` (declared size, Content-Length, or bytes streamed).
   With `search_only` it stops after ranking and returns the pool.
4. Extract one thumbnail per clip via ffmpeg (for visual inspection).
5. Return full metadata: paths, durations, sources, thumbnails,
   `relevance_score` and `matched_terms`.

No CLIP model. No embeddings. No corpus index. Just files on disk.
The engine lives in `tools/video/direct_clip_run.py`.

Failure reporting
-----------------
A source that could not be searched is not a source with no footage.
Adapters retry transient failures (`lib/http_retry.py`) and then raise;
the result payload carries:

- `source_errors`: `{source: "<kind>: <ExcType>: <message>"}` where kind
  is transport, auth, rate_limit, server, client or error.
- `search_failed_queries`: `[{query, slot_id, sources}]` for queries where
  at least one source failed and none answered. For these slots "no clips"
  is unknown, not established: retry before falling back to generation.
- `all_sources_failed`: True when every search attempt failed. The result
  is then `success=False` with an explanatory `error`, matching the
  fail-closed convention of `corpus_builder` and of the timeout path.
- `skipped_sources`: sources dropped for the rest of the run after a
  rejected key (one 401/403) or two consecutive transport/server/rate-limit
  failures, so a dead host cannot stall the run query after query.
"""
from __future__ import annotations

import time
from typing import Any

from tools.base_tool import (
    BaseTool,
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
from tools.video.direct_clip_run import (  # noqa: F401 - re-exported for callers/tests
    DEFAULT_MAX_FILE_MB,
    DEFAULT_MIN_RELEVANCE,
    DEFAULT_MIN_VIDEO_KB,
    MIN_QUERY_BUDGET_SECONDS,
    SearchRun,
    _DeadlineExceeded,
    _extract_mid_thumbnail,
    _guess_ext,
    _query_budget_seconds,
    _requests_deadline,
    parse_settings,
    remaining_seconds,
    resolve_sources,
)


class DirectClipSearch(BaseTool):
    name = "direct_clip_search"
    version = "0.2.0"
    tier = ToolTier.SOURCE
    capability = "clip_acquisition"
    provider = "openmontage"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.HYBRID  # local disk + network APIs

    dependencies = [
        "python:requests",
    ]
    install_instructions = (
        "At least one stock source must be configured:\n"
        "  PEXELS_API_KEY for Pexels (free at https://www.pexels.com/api/)\n"
        "  UNSPLASH_ACCESS_KEY for Unsplash (see https://unsplash.com/documentation)\n"
        "  archive.org, nasa, and wikimedia work without API keys"
    )
    agent_skills = []

    capabilities = [
        "multi_source_search",
        "clip_download",
        "thumbnail_extraction",
    ]
    supports = {
        "multi_source": True,
        "video_and_image": True,
        "provider_agnostic": True,
        "cross_act_reuse": True,
    }
    best_for = [
        "act-by-act documentary production with manual clip selection",
        "fast B-roll acquisition when you know what you need",
        "downloading clips from multiple providers in one call",
        "building clip libraries without CLIP embedding overhead",
    ]
    not_good_for = [
        "semantic similarity ranking (use corpus_builder + clip_search)",
        "automated slot filling without human review",
    ]
    fallback_tools = ["corpus_builder", "pexels_video"]

    input_schema = {
        "type": "object",
        "required": ["output_dir", "queries"],
        "properties": {
            "output_dir": {
                "type": "string",
                "description": (
                    "Directory where clips and thumbnails are saved. "
                    "e.g. projects/foo/assets/video/raw_act2"
                ),
            },
            "queries": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search term for stock APIs",
                        },
                        "slot_id": {
                            "type": "string",
                            "description": (
                                "Optional slot reference (e.g. 'slot_03'). "
                                "Used to organize output and track provenance."
                            ),
                        },
                        "kind": {
                            "type": "string",
                            "enum": ["video", "image", "any"],
                            "default": "video",
                        },
                        "description": {
                            "type": "string",
                            "description": (
                                "Optional longer description of the wanted shot. Its "
                                "terms add a small ranking bonus (never rescue a "
                                "candidate that matches no query term)."
                            ),
                        },
                        "must_include": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Optional terms every candidate's title/description/tags "
                                "must contain (e.g. ['voyager']). Candidates missing one, "
                                "or with no text to check, are dropped."
                            ),
                        },
                    },
                },
            },
            "sources": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Source adapter names to search (e.g. ['pexels','archive_org']). "
                    "Defaults to all available sources."
                ),
            },
            "clips_per_query": {
                "type": "integer",
                "default": 3,
                "minimum": 1,
                "maximum": 20,
                "description": (
                    "How many clips to download per query: the best-ranked across "
                    "all sources. Lower = faster. 2-3 is enough for manual selection."
                ),
            },
            "filters": {
                "type": "object",
                "properties": {
                    "min_duration": {"type": "number"},
                    "max_duration": {"type": "number"},
                    "orientation": {
                        "type": "string",
                        "enum": ["landscape", "portrait", "square"],
                    },
                    "min_width": {"type": "integer"},
                },
            },
            "extract_thumbnails": {
                "type": "boolean",
                "default": True,
                "description": (
                    "Extract a mid-frame thumbnail from each video for visual "
                    "inspection. Uses ffmpeg, not CLIP."
                ),
            },
            "skip_existing": {
                "type": "boolean",
                "default": True,
                "description": "Skip download if a file with the same clip_id already exists.",
            },
            "timeout_seconds": {
                "type": "number",
                "default": 600,
                "minimum": 1,
                "description": (
                    "Overall wall-clock deadline for search, download, and thumbnail "
                    "work. Defaults to 10 minutes. On timeout, returns partial progress "
                    "instead of relying on an external process interrupt. Each query "
                    "gets at most max(2 x remaining / queries_left, 30 s) of it (search "
                    "at most 60% of that), so one slow query cannot starve the rest; "
                    "a query that runs out is listed with budget_exhausted in "
                    "query_reports and the run moves on."
                ),
            },
            "min_relevance": {
                "type": "number",
                "default": DEFAULT_MIN_RELEVANCE,
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Drop candidates whose title/description/tags match the query "
                    "worse than this (0-1: 0.8 x share of query terms found + 0.2 x "
                    "share of adjacent query word pairs found). The default 0.35 keeps "
                    "a 2-term query matching 1 term and a 3-term query matching 2, "
                    "and drops zero-match results such as an unrelated studio logo. "
                    "Candidates with no text at all are kept but ranked last. 0 keeps "
                    "everything (ranking still applies)."
                ),
            },
            "max_file_mb": {
                "type": "number",
                "default": DEFAULT_MAX_FILE_MB,
                "minimum": 0,
                "description": (
                    "Skip any file larger than this many MB, judged by the size the "
                    "source reports, the HTTP Content-Length, or (failing both) the "
                    "bytes streamed, aborting the download once it passes the cap. "
                    "Skips are listed in skipped_oversize and errors. 0 disables."
                ),
            },
            "min_video_kb": {
                "type": "number",
                "default": DEFAULT_MIN_VIDEO_KB,
                "minimum": 0,
                "description": (
                    "Skip a video whose source-reported size is below this many KB: "
                    "such files are listings, previews or stubs, not footage (e.g. a "
                    "7.7 KB .mp4 in an archive.org CD-set item). Skips are listed in "
                    "skipped_undersize and errors. Images are exempt. 0 disables."
                ),
            },
            "search_only": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Search and rank only; download nothing. Returns `candidates` "
                    "(best first per query, up to max(15, clips_per_query), with "
                    "thumbnail_url, download_url, relevance_score, matched_terms, "
                    "declared_size_mb) so you can review contact sheets, then "
                    "re-run the chosen queries with downloads."
                ),
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=2000, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=1, retryable_errors=["timeout", "rate_limit"])
    side_effects = [
        "downloads clips to <output_dir>/clips/",
        "extracts thumbnails to <output_dir>/thumbnails/",
        "calls external stock APIs",
    ]
    user_visible_verification = [
        "Browse <output_dir>/thumbnails/ to visually verify clip matches",
        "Play clips from <output_dir>/clips/ to check quality",
    ]

    def get_status(self) -> ToolStatus:
        try:
            from tools.video.stock_sources import available_sources
        except Exception:
            return ToolStatus.UNAVAILABLE
        if len(available_sources()) == 0:
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        try:
            from tools.video.stock_sources import source_catalog, source_summary
            info["source_provider_menu"] = source_catalog()
            info["source_provider_summary"] = source_summary()
        except Exception:
            info["source_provider_menu"] = []
            info["source_provider_summary"] = {
                "configured": 0,
                "total": 0,
                "available_source_names": [],
                "unavailable_source_names": [],
            }
        return info

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0  # all sources are free-tier

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        start = time.time()
        try:
            from tools.video.stock_sources.base import SearchFailureTracker

            settings, error = parse_settings(inputs)
            if error:
                return ToolResult(success=False, error=error)

            sources = resolve_sources(inputs.get("sources"), self.install_instructions)
            if isinstance(sources, ToolResult):
                return sources

            run = SearchRun(
                settings=settings,
                sources=sources,
                start=start,
                failures=SearchFailureTracker(),
            )
            return run.run(list(inputs["queries"]))

        except Exception as e:
            import traceback
            return ToolResult(
                success=False,
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}",
            )
