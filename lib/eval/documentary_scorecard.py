"""Scorecard for researched-documentary projects.

``score_project(project_dir)`` reads whatever a run left on disk and turns it
into comparable numbers, so a change to a skill or tool can be shown to help
(or hurt) instead of argued about. Every metric is computed independently; a
missing or malformed artifact makes that metric ``None`` and never raises.

Where artifacts come from (later sources win for the same artifact name):

1. ``<project>/artifacts/<name>.json`` files.
2. ``artifacts`` inside ``<project>/checkpoint_<stage>.json``, applied in
   timestamp order, so the assets-stage ``asset_manifest`` replaces the
   narration-stage one.

Checkpoints are read as raw JSON (not ``lib.checkpoint.read_checkpoint``) on
purpose: a scorer must still report on a broken or half-finished run.

Metrics
-------
fact_check_pass_rate   (supported + unverifiable) / claims, from fact_check_report.
                       ``unverifiable`` claims stay in the script only with explicit
                       hedging, so they count as passing; corrected/softened/removed
                       claims were wrong as first written.
claims_total           number of claims checked.
clip_match_mean        mean ``quality_score`` of footage assets (video/image/animation),
                       on footage_match's CLIP-cosine scale (accept >= 0.22).
generated_ratio        AI-generated seconds / footage seconds (stock + still +
                       generated) from asset_manifest.metadata.footage_stats, else
                       summed from footage asset durations.
rendered_duration_seconds  ffprobe of the final render (falls back to render_report).
planned_duration_seconds   the edit_decisions timeline (primary cuts, (out-in)/speed,
                           so the tail and any end card count); else
                           asset_manifest.metadata.narration_total_seconds, else
                           the sum of narration asset durations.
duration_error_seconds |rendered - planned|.
render_success         final render exists and final_review.status == "pass".
cost_usd               cost_log.json budget_spent_usd (else completed actual_usd sum).
cost_per_minute        cost_usd per rendered (else planned) minute.
wall_time_seconds      first to last checkpoint timestamp, history/ included.

Overall (0-10)
--------------
Weighted mean of per-metric sub-scores in [0, 1], renormalised over the metrics
that are available, times 10. See ``WEIGHTS`` and ``_subscores``:

- fact_check 0.25: the pass rate itself.
- render     0.25: 1 if render_success else 0.
- duration   0.15: 1 at 0s error, falling linearly to 0 at 5s.
- clip_match 0.15: the mean match score itself.
- generated  0.10: 1 up to 10% generated, falling linearly to 0 at 50%.
- cost       0.10: 1 up to $0.50/min, falling linearly to 0 at $2.00/min.

``claims_total`` and ``wall_time_seconds`` are reported but not scored.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

log = logging.getLogger(__name__)

SCORECARD_VERSION = "1.0"

FOOTAGE_TYPES = frozenset({"video", "image", "animation"})
GENERATED_SUBTYPES = frozenset({"ai_generated", "generated"})
HEDGED_VERDICTS = frozenset({"supported", "unverifiable"})

WEIGHTS: dict[str, float] = {
    "fact_check_pass_rate": 0.25,
    "render_success": 0.25,
    "duration_error_seconds": 0.15,
    "clip_match_mean": 0.15,
    "generated_ratio": 0.10,
    "cost_per_minute": 0.10,
}

# Sub-score breakpoints (value where the score starts falling, value where it hits 0).
DURATION_ERROR_ZERO_AT_SECONDS = 5.0
GENERATED_RATIO_FULL_UP_TO = 0.10
GENERATED_RATIO_ZERO_AT = 0.50
COST_PER_MINUTE_FULL_UP_TO = 0.50
COST_PER_MINUTE_ZERO_AT = 2.00
# quality_score is footage_match's raw CLIP ViT-B/32 cosine (asset-director):
# footage_match rejects below 0.18 and accepts from 0.22; strong matches ~0.30.
CLIP_SCORE_ZERO_AT = 0.18
CLIP_SCORE_FULL_AT = 0.30

# Pass/fail gates. Budget and wall time mirror pipeline_defs/researched-documentary.yaml
# (budget_default_usd: 5.00, max_wall_time_minutes: 120); duration mirrors the
# compose stage's "final duration within 1s of the narration length".
THRESHOLDS: dict[str, tuple[str, Any]] = {
    "fact_check_pass_rate": (">=", 0.90),
    "clip_match_mean": (">=", 0.22),
    "generated_ratio": ("<=", 0.20),
    "duration_error_seconds": ("<=", 1.0),
    "render_success": ("==", True),
    "cost_usd": ("<=", 5.00),
    "cost_per_minute": ("<=", 1.00),
    "wall_time_seconds": ("<=", 7200.0),
}

METRIC_KEYS = (
    "fact_check_pass_rate",
    "claims_total",
    "clip_match_mean",
    "generated_ratio",
    "duration_error_seconds",
    "rendered_duration_seconds",
    "planned_duration_seconds",
    "render_success",
    "cost_usd",
    "cost_per_minute",
    "wall_time_seconds",
)

_COMPARATORS: dict[str, Callable[[Any, Any], bool]] = {
    ">=": lambda value, limit: value >= limit,
    "<=": lambda value, limit: value <= limit,
    "==": lambda value, limit: value == limit,
}


# ---------------------------------------------------------------- small helpers


def _number(value: Any) -> Optional[float]:
    """Return value as float when it is a real number (bools excluded)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _dicts(value: Any) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _load_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        log.warning("Skipping unreadable JSON %s: %s", path, exc)
        return None


def _parse_timestamp(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp if stamp.tzinfo is not None else None


def probe_duration(path: Path) -> Optional[float]:
    """Container duration in seconds via ffprobe, or None when unavailable."""
    if shutil.which("ffprobe") is None:
        return None
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return None
        return _number(float(json.loads(proc.stdout)["format"]["duration"]))
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------- loading


def _checkpoint_files(project_dir: Path) -> list[Path]:
    return sorted(project_dir.glob("checkpoint_*.json"))


def _load_checkpoints(project_dir: Path) -> list[dict]:
    """Current checkpoints as dicts, oldest first (unparseable timestamps first)."""
    loaded = [cp for cp in map(_load_json, _checkpoint_files(project_dir)) if isinstance(cp, dict)]

    def sort_key(cp: dict) -> tuple[int, str]:
        stamp = _parse_timestamp(cp.get("timestamp"))
        return (1, stamp.isoformat()) if stamp else (0, "")

    return sorted(loaded, key=sort_key)


def load_artifacts(project_dir: Path) -> dict[str, dict]:
    """Merge artifacts/<name>.json files, then checkpoint artifacts in time order."""
    artifacts: dict[str, dict] = {}
    for path in sorted((project_dir / "artifacts").glob("*.json")):
        data = _load_json(path)
        if isinstance(data, dict):
            artifacts[path.stem] = data
    for checkpoint in _load_checkpoints(project_dir):
        for name, data in _dict(checkpoint.get("artifacts")).items():
            if isinstance(data, dict):
                artifacts[name] = data
    return artifacts


# ---------------------------------------------------------------- metrics


def fact_check_metrics(report: Optional[dict]) -> tuple[Optional[float], Optional[int]]:
    """(pass_rate, claims_total) from a fact_check_report."""
    report = _dict(report)
    claims = _dicts(report.get("claims"))
    if claims:
        passing = sum(1 for claim in claims if claim.get("verdict") in HEDGED_VERDICTS)
        return passing / len(claims), len(claims)

    summary = _dict(report.get("summary"))
    total = _number(summary.get("total_claims"))
    if not total:
        return None, None
    passing = (_number(summary.get("supported")) or 0.0) + (_number(summary.get("unverifiable")) or 0.0)
    return passing / total, int(total)


def _footage_assets(manifest: Optional[dict]) -> list[dict]:
    return [a for a in _dicts(_dict(manifest).get("assets")) if a.get("type") in FOOTAGE_TYPES]


def clip_match_mean(manifest: Optional[dict]) -> Optional[float]:
    scores = [
        score
        for score in (_number(a.get("quality_score")) for a in _footage_assets(manifest))
        if score is not None
    ]
    return sum(scores) / len(scores) if scores else None


def generated_ratio(manifest: Optional[dict]) -> Optional[float]:
    stats = _dict(_dict(_dict(manifest).get("metadata")).get("footage_stats"))
    generated = _number(stats.get("generated_seconds"))
    if generated is not None:
        footage = sum(
            _number(stats.get(key)) or 0.0
            for key in ("stock_seconds", "still_seconds", "generated_seconds")
        )
        return generated / footage if footage > 0 else None

    total = generated_total = 0.0
    for asset in _footage_assets(manifest):
        seconds = _number(asset.get("duration_seconds"))
        if seconds is None:
            continue
        total += seconds
        if asset.get("subtype") in GENERATED_SUBTYPES:
            generated_total += seconds
    return generated_total / total if total > 0 else None


def edit_timeline_seconds(edit: Optional[dict]) -> Optional[float]:
    """Planned timeline length: primary-layer cuts, (out - in) / speed each."""
    cuts = [c for c in _dicts(_dict(edit).get("cuts")) if c.get("layer", "primary") == "primary"]
    total = 0.0
    for cut in cuts:
        start, end = _number(cut.get("in_seconds")), _number(cut.get("out_seconds"))
        speed = _number(cut.get("speed")) or 1.0
        if start is None or end is None or end <= start or speed <= 0:
            return None
        total += (end - start) / speed
    return total if cuts else None


def planned_duration(manifest: Optional[dict]) -> Optional[float]:
    manifest = _dict(manifest)
    total = _number(_dict(manifest.get("metadata")).get("narration_total_seconds"))
    if total is not None:
        return total
    durations = [
        _number(a.get("duration_seconds"))
        for a in _dicts(manifest.get("assets"))
        if a.get("type") == "narration"
    ]
    known = [d for d in durations if d is not None]
    return sum(known) if known else None


def _resolve_path(raw: Any, project_dir: Path) -> Optional[Path]:
    """Resolve an output path written absolute, project-relative, or repo-relative."""
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    candidates = [path] if path.is_absolute() else [project_dir / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def render_output(artifacts: dict[str, dict], project_dir: Path) -> Optional[Path]:
    """Path of the final render named by render_report or final_review."""
    outputs = _dicts(_dict(artifacts.get("render_report")).get("outputs"))
    raw = outputs[0].get("path") if outputs else _dict(artifacts.get("final_review")).get("output_path")
    return _resolve_path(raw, project_dir)


def _review_status(artifacts: dict[str, dict]) -> Optional[str]:
    status = _dict(artifacts.get("final_review")).get("status")
    if status is None:
        status = _dict(_dict(artifacts.get("render_report")).get("metadata")).get("final_review_status")
    return status if isinstance(status, str) else None


def render_success(artifacts: dict[str, dict], output: Optional[Path]) -> Optional[bool]:
    if "render_report" not in artifacts and "final_review" not in artifacts:
        return None
    return bool(output is not None and output.exists() and _review_status(artifacts) == "pass")


def rendered_duration(artifacts: dict[str, dict], output: Optional[Path]) -> Optional[float]:
    if output is None or not output.exists():
        return None
    probed = probe_duration(output)
    if probed is not None:
        return probed
    outputs = _dicts(_dict(artifacts.get("render_report")).get("outputs"))
    return _number(outputs[0].get("duration_seconds")) if outputs else None


def cost_usd(project_dir: Path) -> Optional[float]:
    path = project_dir / "cost_log.json"
    cost_log = _dict(_load_json(path)) if path.exists() else {}
    spent = _number(cost_log.get("budget_spent_usd"))
    if spent is not None:
        return spent
    actuals = [
        _number(entry.get("actual_usd"))
        for entry in _dicts(cost_log.get("entries"))
        if entry.get("status") == "completed"
    ]
    known = [a for a in actuals if a is not None]
    return sum(known) if known else None


def wall_time_seconds(project_dir: Path) -> Optional[float]:
    files = _checkpoint_files(project_dir) + sorted((project_dir / "history").glob("checkpoint_*.json"))
    stamps = [
        stamp
        for stamp in (_parse_timestamp(_dict(_load_json(path)).get("timestamp")) for path in files)
        if stamp is not None
    ]
    if len(stamps) < 2:
        return None
    return (max(stamps) - min(stamps)).total_seconds()


def _abs_difference(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return abs(a - b) if a is not None and b is not None else None


def _per_minute(cost: Optional[float], seconds: Optional[float]) -> Optional[float]:
    return cost / (seconds / 60.0) if cost is not None and seconds else None


# ---------------------------------------------------------------- scoring


def _falling(value: float, full_up_to: float, zero_at: float) -> float:
    """1.0 up to ``full_up_to``, linear down to 0.0 at ``zero_at``."""
    if value <= full_up_to:
        return 1.0
    if value >= zero_at:
        return 0.0
    return 1.0 - (value - full_up_to) / (zero_at - full_up_to)


def _subscores(metrics: dict[str, Any]) -> dict[str, float]:
    scorers: dict[str, Callable[[Any], float]] = {
        "fact_check_pass_rate": lambda v: max(0.0, min(1.0, v)),
        "render_success": lambda v: 1.0 if v else 0.0,
        "duration_error_seconds": lambda v: _falling(v, 0.0, DURATION_ERROR_ZERO_AT_SECONDS),
        "clip_match_mean": lambda v: max(0.0, min(1.0, (v - CLIP_SCORE_ZERO_AT) / (CLIP_SCORE_FULL_AT - CLIP_SCORE_ZERO_AT))),
        "generated_ratio": lambda v: _falling(v, GENERATED_RATIO_FULL_UP_TO, GENERATED_RATIO_ZERO_AT),
        "cost_per_minute": lambda v: _falling(v, COST_PER_MINUTE_FULL_UP_TO, COST_PER_MINUTE_ZERO_AT),
    }
    return {name: scorers[name](metrics[name]) for name in WEIGHTS if metrics.get(name) is not None}


def overall_score(metrics: dict[str, Any]) -> Optional[float]:
    subscores = _subscores(metrics)
    if not subscores:
        return None
    weight = sum(WEIGHTS[name] for name in subscores)
    return round(10.0 * sum(WEIGHTS[name] * s for name, s in subscores.items()) / weight, 2)


def evaluate_thresholds(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    results = {}
    for name, (op, limit) in THRESHOLDS.items():
        value = metrics.get(name)
        passed = None if value is None else bool(_COMPARATORS[op](value, limit))
        results[name] = {"op": op, "limit": limit, "value": value, "passed": passed}
    return results


def _resolve_project_dir(project_dir: Path, pipeline_dir: Optional[Path]) -> Path:
    project_dir = Path(project_dir)
    if pipeline_dir is None or (project_dir.is_absolute() and project_dir.exists()):
        return project_dir
    return Path(pipeline_dir) / project_dir.name


def collect_metrics(project_dir: Path) -> dict[str, Any]:
    artifacts = load_artifacts(project_dir) if project_dir.is_dir() else {}
    manifest = artifacts.get("asset_manifest")
    pass_rate, claims = fact_check_metrics(artifacts.get("fact_check_report"))
    output = render_output(artifacts, project_dir)
    rendered = rendered_duration(artifacts, output)
    planned = edit_timeline_seconds(artifacts.get("edit_decisions"))
    if planned is None:
        planned = planned_duration(manifest)
    cost = cost_usd(project_dir)
    return {
        "fact_check_pass_rate": pass_rate,
        "claims_total": claims,
        "clip_match_mean": clip_match_mean(manifest),
        "generated_ratio": generated_ratio(manifest),
        "duration_error_seconds": _abs_difference(rendered, planned),
        "rendered_duration_seconds": rendered,
        "planned_duration_seconds": planned,
        "render_success": render_success(artifacts, output),
        "cost_usd": cost,
        "cost_per_minute": _per_minute(cost, rendered or planned),
        "wall_time_seconds": wall_time_seconds(project_dir),
    }


def score_project(project_dir: Path, pipeline_dir: Optional[Path] = None) -> dict[str, Any]:
    """Score one researched-documentary project.

    Args:
        project_dir: ``projects/<id>``. When ``pipeline_dir`` is given and
            ``project_dir`` is not an existing absolute path, the project is
            looked up as ``pipeline_dir / project_dir.name`` (the same layout
            ``lib.checkpoint`` uses).
        pipeline_dir: Projects root that holds ``<id>/checkpoint_*.json``.

    Returns:
        ``{"scorecard_version", "project_id", "project_dir", "metrics",
        "overall", "weights", "thresholds", "missing"}``. ``metrics`` holds
        every key in ``METRIC_KEYS`` (``None`` when it could not be computed);
        ``thresholds[name]`` is ``{"op", "limit", "value", "passed"}``.
    """
    resolved = _resolve_project_dir(Path(project_dir), pipeline_dir)
    metrics = collect_metrics(resolved)
    return {
        "scorecard_version": SCORECARD_VERSION,
        "project_id": resolved.name,
        "project_dir": str(resolved),
        "metrics": metrics,
        "overall": overall_score(metrics),
        "weights": dict(WEIGHTS),
        "thresholds": evaluate_thresholds(metrics),
        "missing": [name for name in METRIC_KEYS if metrics[name] is None],
    }


def _delta(a: Any, b: Any) -> Optional[float]:
    a_num, b_num = _number(a), _number(b)
    return b_num - a_num if a_num is not None and b_num is not None else None


def compare_scorecards(a: dict[str, Any], b: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-metric ``{"a", "b", "delta"}`` (delta = b - a; None when not numeric)."""
    names: Iterable[str] = ["overall", *dict.fromkeys([*_dict(a.get("metrics")), *_dict(b.get("metrics"))])]
    result = {}
    for name in names:
        a_value = a.get(name) if name == "overall" else _dict(a.get("metrics")).get(name)
        b_value = b.get(name) if name == "overall" else _dict(b.get("metrics")).get(name)
        result[name] = {"a": a_value, "b": b_value, "delta": _delta(a_value, b_value)}
    return result
