"""Chapter-by-chapter rendering for ``video_compose`` operation ``render_chapters``.

Long films render more reliably in pieces. For each entry of
``edit_decisions.metadata.chapters[]`` (``id``, ``first_cut``, ``last_cut``,
inclusive indices) this module:

1. renders that chapter's cuts through ``VideoCompose._render`` to
   ``<output_dir>/chapters/<id>.mp4`` with no audio mix, music or subtitles;
2. checks the file's duration against the sum of the chapter's cut durations
   (``(out - in) / speed``) within ``DURATION_TOLERANCE`` seconds;
3. retries a failed chapter once, then stops and reports it;
4. skips a chapter whose file exists and whose fingerprint (its cuts, the size
   and mtime of each resolved source file, and the render settings) matches the
   one stored in ``<output_dir>/chapters/manifest.json``.

Then it joins the chapter files with one more ``_render`` call on the FFmpeg
runtime (same ``renderer_family``) that adds the final audio mix, the
subtitles, the scene plan and the script text, so the normal final
self-review runs on the finished film.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from tools.base_tool import ToolResult

if TYPE_CHECKING:  # pragma: no cover
    from tools.video.video_compose import VideoCompose

DURATION_TOLERANCE = 0.5
MAX_ATTEMPTS = 2
MANIFEST_NAME = "manifest.json"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

# Inputs a chapter render inherits. Audio, subtitles and script are left out on
# purpose: they belong to the assembled film. scene_plan is kept so the
# pre-compose slideshow check judges the whole plan, not one chapter's cuts.
_CHAPTER_INPUTS = (
    "profile", "output_profile", "remotion_timeout_ms", "remotion_browser_executable",
    "remotion_concurrency", "public_dir", "proposal_packet", "codec", "crf", "preset",
    "playbook", "playbook_name", "quality", "fps", "workspace_path", "strict",
    "strict_check", "skip_contrast", "scene_plan",
)
_ASSEMBLY_INPUTS = (
    "profile", "output_profile", "codec", "crf", "preset", "options", "subtitle_style",
    "audio_path", "subtitle_path", "scene_plan", "script_text", "script_path",
    "narration_transcript_path", "playbook", "playbook_name",
)
# Top-level edit_decisions keys a chapter render must not see.
_CHAPTER_DROPPED_KEYS = ("audio", "music", "subtitles", "delivery_promise")
_CHAPTER_DROPPED_METADATA = ("chapters", "delivery_promise")


@dataclass(frozen=True)
class ChapterSpec:
    id: str
    first_cut: int
    last_cut: int


@dataclass(frozen=True)
class ChapterJob:
    id: str
    cuts: tuple[dict[str, Any], ...]
    output_path: Path
    expected_seconds: float
    fingerprint: str


@dataclass(frozen=True)
class ChapterOutcome:
    id: str
    status: str  # rendered | skipped | failed | pending
    path: str
    expected_seconds: float
    duration_seconds: Optional[float] = None
    attempts: int = 0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ helpers


def probe_duration(path: str | Path) -> Optional[float]:
    """Container duration in seconds via ffprobe, or None when unreadable."""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        return float(proc.stdout.strip()) if proc.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def cut_seconds(cut: dict[str, Any]) -> float:
    """Timeline length of one cut, matching the CinematicRenderer adapter."""
    source_in = float(cut.get("in_seconds", 0))
    source_out = float(cut.get("out_seconds", source_in))
    speed = max(float(cut.get("speed", 1.0)), 0.1)
    return max(0.0, (source_out - source_in) / speed)


def parse_chapters(edit_decisions: dict[str, Any]) -> list[ChapterSpec]:
    """Read metadata.chapters[]; they must cover every cut in order, without overlap."""
    raw = (edit_decisions.get("metadata") or {}).get("chapters")
    cut_count = len(edit_decisions.get("cuts") or [])
    if not raw:
        raise ValueError("edit_decisions.metadata.chapters is required for render_chapters")
    if not cut_count:
        raise ValueError("No cuts in edit_decisions")
    specs, expected_first, seen = [], 0, set()
    for entry in raw:
        cid = str(entry.get("id") or "")
        if not _SAFE_ID.match(cid) or cid in seen:
            raise ValueError(f"chapter id {cid!r} is missing, duplicated or not filename-safe")
        try:
            first, last = int(entry["first_cut"]), int(entry["last_cut"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"chapter {cid!r} needs integer first_cut and last_cut") from None
        if first != expected_first or last < first or last >= cut_count:
            raise ValueError(
                f"chapter {cid!r} covers cuts {first}..{last}; chapters must cover cuts "
                f"0..{cut_count - 1} in order without gaps or overlap (expected first_cut {expected_first})"
            )
        specs.append(ChapterSpec(cid, first, last))
        seen.add(cid)
        expected_first = last + 1
    if expected_first != cut_count:
        raise ValueError(f"chapters end at cut {expected_first - 1} but there are {cut_count} cuts")
    return specs


def resolve_cuts(cuts: list[dict[str, Any]], asset_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Copy cuts with asset ids replaced by file paths, as ``_render`` does."""
    lookup = {a.get("id"): a.get("path") for a in asset_manifest.get("assets") or []}
    return [
        {**cut, "source": lookup[cut.get("source")]} if cut.get("source") in lookup else dict(cut)
        for cut in cuts
    ]


def _source_stamp(source: str) -> list[Any]:
    path = Path(source)
    try:
        stat = path.stat()
        return [source, stat.st_size, stat.st_mtime_ns]
    except OSError:
        return [source, None, None]


def fingerprint(cuts: list[dict[str, Any]], resolved: list[dict[str, Any]], settings: dict[str, Any]) -> str:
    sources = [_source_stamp(str(c["source"])) for c in resolved if c.get("source")]
    payload = json.dumps({"cuts": cuts, "sources": sources, "settings": settings},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Tool inputs that change how a chapter looks or is encoded.
_RENDER_INPUT_KEYS = ("profile", "output_profile", "codec", "crf", "preset", "fps", "quality",
                      "playbook", "playbook_name", "theme")
# Edit-level keys that do not change a chapter's picture (cuts are fingerprinted
# per chapter; audio, subtitles and chapters are dropped from chapter renders).
_EDIT_KEYS_NOT_IN_CHAPTER = frozenset({"cuts", "metadata", "audio", "subtitles", "version"})


def _render_settings(edit_decisions: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    edit_level = {k: v for k, v in edit_decisions.items() if k not in _EDIT_KEYS_NOT_IN_CHAPTER}
    tool_level = {k: inputs[k] for k in _RENDER_INPUT_KEYS if inputs.get(k) is not None}
    return {"edit": edit_level, "inputs": tool_level}


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        chapters = data.get("chapters")
        return dict(chapters) if isinstance(chapters, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def save_manifest(path: Path, records: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "chapters": records}, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ chapters


def build_jobs(edit_decisions: dict[str, Any], asset_manifest: dict[str, Any],
               inputs: dict[str, Any], chapter_dir: Path) -> list[ChapterJob]:
    cuts = list(edit_decisions.get("cuts") or [])
    settings = _render_settings(edit_decisions, inputs)
    jobs = []
    for spec in parse_chapters(edit_decisions):
        chapter_cuts = cuts[spec.first_cut:spec.last_cut + 1]
        resolved = resolve_cuts(chapter_cuts, asset_manifest)
        jobs.append(ChapterJob(
            id=spec.id,
            cuts=tuple(chapter_cuts),
            output_path=chapter_dir / f"{spec.id}.mp4",
            expected_seconds=round(sum(cut_seconds(c) for c in chapter_cuts), 3),
            fingerprint=fingerprint(chapter_cuts, resolved, settings),
        ))
    return jobs


def chapter_edit_decisions(edit_decisions: dict[str, Any], cuts: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    metadata = {k: v for k, v in (edit_decisions.get("metadata") or {}).items()
                if k not in _CHAPTER_DROPPED_METADATA}
    base = {k: v for k, v in edit_decisions.items() if k not in _CHAPTER_DROPPED_KEYS}
    return {**base, "cuts": list(cuts), "metadata": metadata}


def _chapter_inputs(job: ChapterJob, edit_decisions: dict[str, Any],
                    asset_manifest: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    passthrough = {k: inputs[k] for k in _CHAPTER_INPUTS if inputs.get(k) is not None}
    return {
        **passthrough,
        "operation": "render",
        "edit_decisions": chapter_edit_decisions(edit_decisions, job.cuts),
        "asset_manifest": asset_manifest,
        "output_path": str(job.output_path),
    }


def _attempt(tool: "VideoCompose", job: ChapterJob, render_inputs: dict[str, Any]) -> tuple[Optional[float], Optional[str]]:
    result = tool._render(render_inputs)
    if not result.success:
        return None, result.error or "render failed without an error message"
    actual = probe_duration(job.output_path)
    if actual is None:
        return None, f"could not read the duration of {job.output_path} (ffprobe)"
    if abs(actual - job.expected_seconds) > DURATION_TOLERANCE:
        return None, (
            f"rendered duration {actual:.2f}s differs from the planned "
            f"{job.expected_seconds:.2f}s by more than {DURATION_TOLERANCE}s"
        )
    return actual, None


def _reusable(job: ChapterJob, record: Optional[dict[str, Any]]) -> Optional[float]:
    """Recorded duration when the existing chapter file can be reused, else None."""
    if not record or record.get("fingerprint") != job.fingerprint or not job.output_path.is_file():
        return None
    duration = record.get("duration_seconds")
    return float(duration) if isinstance(duration, (int, float)) else probe_duration(job.output_path)


def process_chapter(tool: "VideoCompose", job: ChapterJob, reused: Optional[float],
                    render_inputs: dict[str, Any]) -> ChapterOutcome:
    """Reuse the chapter (``reused`` = its recorded duration) or render it, retrying once."""
    outcome = ChapterOutcome(job.id, "pending", str(job.output_path), job.expected_seconds)
    if reused is not None:
        return replace(outcome, status="skipped", duration_seconds=reused)
    error: Optional[str] = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        actual, error = _attempt(tool, job, render_inputs)
        if error is None:
            return replace(outcome, status="rendered", duration_seconds=actual, attempts=attempt)
    return replace(outcome, status="failed", attempts=MAX_ATTEMPTS, error=error)


def render_all_chapters(tool: "VideoCompose", jobs: list[ChapterJob], edit_decisions: dict[str, Any],
                        asset_manifest: dict[str, Any], inputs: dict[str, Any],
                        manifest_path: Path) -> list[ChapterOutcome]:
    """Render or reuse each chapter in order; stop at the first chapter that fails."""
    records = load_manifest(manifest_path)
    outcomes: list[ChapterOutcome] = []
    for job in jobs:
        reused = _reusable(job, records.get(job.id))
        if reused is None and job.id in records:
            # Forget the stale record first so a half-written file is never reused.
            records = {k: v for k, v in records.items() if k != job.id}
            save_manifest(manifest_path, records)
        outcome = process_chapter(tool, job, reused,
                                  _chapter_inputs(job, edit_decisions, asset_manifest, inputs))
        outcomes.append(outcome)
        if outcome.status == "failed":
            pending = [ChapterOutcome(j.id, "pending", str(j.output_path), j.expected_seconds)
                       for j in jobs[len(outcomes):]]
            return outcomes + pending
        records = {**records, job.id: {
            "fingerprint": job.fingerprint,
            "duration_seconds": outcome.duration_seconds,
            "path": str(job.output_path),
        }}
        save_manifest(manifest_path, records)
    return outcomes


# ------------------------------------------------------------------ assembly


def assembly_edit_decisions(edit_decisions: dict[str, Any], outcomes: list[ChapterOutcome]) -> dict[str, Any]:
    metadata = {k: v for k, v in (edit_decisions.get("metadata") or {}).items()
                if k != "proposal_render_runtime"}
    metadata["assembled_from_chapters"] = True
    metadata["chapter_render_runtime"] = edit_decisions.get("render_runtime")
    cuts = [
        {"id": f"chapter_{o.id}", "source": o.path, "in_seconds": 0,
         "out_seconds": o.duration_seconds, "reason": f"chapter {o.id}"}
        for o in outcomes
    ]
    return {**edit_decisions, "render_runtime": "ffmpeg", "cuts": cuts, "metadata": metadata}


def _assembly_inputs(edit_decisions: dict[str, Any], asset_manifest: dict[str, Any],
                     outcomes: list[ChapterOutcome], inputs: dict[str, Any],
                     output_path: Path) -> dict[str, Any]:
    passthrough = {k: inputs[k] for k in _ASSEMBLY_INPUTS if inputs.get(k) is not None}
    return {
        **passthrough,
        "operation": "render",
        "edit_decisions": assembly_edit_decisions(edit_decisions, outcomes),
        "asset_manifest": asset_manifest,
        "output_path": str(output_path),
    }


def _precheck(tool: "VideoCompose", inputs: dict[str, Any]) -> Optional[ToolResult]:
    edit_decisions = inputs.get("edit_decisions")
    asset_manifest = inputs.get("asset_manifest")
    if not edit_decisions:
        return ToolResult(success=False, error="edit_decisions required for render_chapters")
    if not asset_manifest:
        return ToolResult(success=False, error="asset_manifest required for render_chapters")
    if (edit_decisions.get("composition_mode") == "atelier"
            or edit_decisions.get("renderer_family") == "bespoke"):
        return ToolResult(success=False, error=(
            "render_chapters splits a cut list; atelier/bespoke compositions are authored "
            "projects without one. Use operation='render'."
        ))
    if (edit_decisions.get("render_runtime") or "").strip().lower() not in {"remotion", "hyperframes", "ffmpeg"}:
        return ToolResult(success=False, error=(
            "edit_decisions.render_runtime must be locked to remotion, hyperframes or ffmpeg "
            "at proposal stage before render_chapters."
        ))
    resolved = resolve_cuts(list(edit_decisions.get("cuts") or []), asset_manifest)
    # Whole-film gate: delivery promise and slideshow risk judged on every cut.
    return tool._pre_compose_validation(edit_decisions, resolved, inputs.get("scene_plan"))


def run(tool: "VideoCompose", inputs: dict[str, Any]) -> ToolResult:
    """Entry point for ``video_compose`` operation ``render_chapters``."""
    blocked = _precheck(tool, inputs)
    if blocked is not None:
        return blocked
    edit_decisions, asset_manifest = inputs["edit_decisions"], inputs["asset_manifest"]
    output_path = Path(inputs.get("output_path") or "renders/output.mp4")
    chapter_dir = output_path.parent / "chapters"
    try:
        jobs = build_jobs(edit_decisions, asset_manifest, inputs, chapter_dir)
    except ValueError as exc:
        return ToolResult(success=False, error=f"render_chapters: {exc}")

    outcomes = render_all_chapters(tool, jobs, edit_decisions, asset_manifest, inputs,
                                   chapter_dir / MANIFEST_NAME)
    report = {"chapters": [o.to_dict() for o in outcomes], "chapter_dir": str(chapter_dir)}
    failed = next((o for o in outcomes if o.status == "failed"), None)
    if failed is not None:
        return ToolResult(success=False, data=report, error=(
            f"Chapter {failed.id!r} failed after {failed.attempts} attempts: {failed.error}. "
            "Not assembling; fix the chapter and re-run (finished chapters are reused)."
        ))

    assembled = tool._render(_assembly_inputs(edit_decisions, asset_manifest, outcomes, inputs, output_path))
    data = {**(assembled.data or {}), **report, "output": str(output_path)}
    if not assembled.success:
        return ToolResult(success=False, data=data,
                          error=f"Chapter assembly failed: {assembled.error}")
    return ToolResult(success=True, data=data,
                      artifacts=[str(output_path), *(o.path for o in outcomes)])
