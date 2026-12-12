"""Motion mix of an edit: how much of the screen time actually moves.

A documentary built from archival stills, even with a slow zoom, reads as a
slideshow when stills dominate. The rule enforced by the researched-documentary
edit gate:

* at least ``min_motion_ratio`` (default 60%) of footage time is motion, and
* no more than ``max_consecutive_stills`` (default 2) stills play back to back.

Each primary-layer cut is one of:

``video``    real footage (a clip or a video asset)
``graphic``  a diagram CinematicRenderer can draw, or a stat card with a
             value: counts as motion
``still``    a photograph or other image, with or without a Ken Burns move,
             including a still pre-rendered to an mp4 (the asset manifest
             records its type as ``image``, or the file shares its name with
             an image asset). A source the manifest does not list counts as a
             still: unknown footage never earns motion credit.
``card``     a title or text card, and anything the documentary renderer
             draws as a static title card instead (an undrawable diagram, a
             stat card without a value, chart types it has no scene for):
             excluded from the ratio and skipped (it neither breaks nor
             extends a run of stills)

Footage time = video + graphic + still seconds. A project tunes the rule in
``proposal_packet.metadata.motion_mix``:
``{"min_motion_ratio": 0.5, "max_consecutive_stills": 3, "enabled": true}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any, Mapping, Optional

DEFAULT_MIN_MOTION_RATIO = 0.6
DEFAULT_MAX_CONSECUTIVE_STILLS = 2

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"})
CARD_TYPES = frozenset({"text_card", "title", "title_card", "hero_title", "callout", "section_title"})
# CinematicRenderer has no scene for these and draws a static title card.
UNDRAWN_GRAPHIC_TYPES = frozenset({
    "bar_chart", "line_chart", "pie_chart", "kpi_grid", "comparison", "progress_bar",
})
STAT_TYPES = frozenset({"stat_card", "stat"})
STILL_ASSET_TYPES = frozenset({"image", "diagram"})
MOTION_ASSET_TYPES = frozenset({"video", "animation"})


@dataclass(frozen=True)
class MotionPolicy:
    min_motion_ratio: float = DEFAULT_MIN_MOTION_RATIO
    max_consecutive_stills: int = DEFAULT_MAX_CONSECUTIVE_STILLS
    enabled: bool = True

    @classmethod
    def from_proposal(cls, proposal: Any) -> "MotionPolicy":
        meta = proposal.get("metadata") if isinstance(proposal, dict) else None
        raw = meta.get("motion_mix") if isinstance(meta, dict) else None
        if not isinstance(raw, dict):
            return cls()
        ratio = raw.get("min_motion_ratio", DEFAULT_MIN_MOTION_RATIO)
        run = raw.get("max_consecutive_stills", DEFAULT_MAX_CONSECUTIVE_STILLS)
        valid_ratio = isinstance(ratio, (int, float)) and not isinstance(ratio, bool) and 0 <= ratio <= 1
        valid_run = isinstance(run, int) and not isinstance(run, bool) and run >= 1
        return cls(
            min_motion_ratio=float(ratio) if valid_ratio else DEFAULT_MIN_MOTION_RATIO,
            max_consecutive_stills=run if valid_run else DEFAULT_MAX_CONSECUTIVE_STILLS,
            enabled=raw.get("enabled", True) is not False,
        )


@dataclass(frozen=True)
class MotionMixReport:
    motion_seconds: float
    still_seconds: float
    card_seconds: float
    still_runs: tuple[tuple[str, ...], ...]
    classes: tuple[tuple[str, str], ...]          # (cut id, class) in timeline order
    assets_by_ref: Mapping[str, dict] = field(default_factory=dict)

    @property
    def footage_seconds(self) -> float:
        return self.motion_seconds + self.still_seconds

    @property
    def motion_ratio(self) -> Optional[float]:
        return self.motion_seconds / self.footage_seconds if self.footage_seconds > 0 else None

    @property
    def longest_still_run(self) -> int:
        return max((len(run) for run in self.still_runs), default=0)

    def to_dict(self) -> dict[str, Any]:
        ratio = self.motion_ratio
        return {
            "motion_seconds": round(self.motion_seconds, 2),
            "still_seconds": round(self.still_seconds, 2),
            "card_seconds": round(self.card_seconds, 2),
            "motion_ratio": None if ratio is None else round(ratio, 3),
            "longest_still_run": self.longest_still_run,
            "still_runs": [list(run) for run in self.still_runs if len(run) > 1],
        }


def _norm_path(path: str) -> str:
    return str(PurePath(path.replace("\\", "/"))).replace("\\", "/").lower()


def _asset_index(manifest: Any) -> dict[str, dict]:
    """Assets keyed by id and by normalised path."""
    index: dict[str, dict] = {}
    assets = manifest.get("assets") if isinstance(manifest, dict) else None
    for asset in assets if isinstance(assets, list) else []:
        if not isinstance(asset, dict):
            continue
        if isinstance(asset.get("id"), str):
            index[asset["id"]] = asset
        if isinstance(asset.get("path"), str) and asset["path"]:
            index[_norm_path(asset["path"])] = asset
    return index


def _lookup(source: str, assets_by_ref: Mapping[str, dict]) -> Optional[dict]:
    if source in assets_by_ref:
        return assets_by_ref[source]
    norm = _norm_path(source)
    if norm in assets_by_ref:
        return assets_by_ref[norm]
    # One path is the other plus leading folders (absolute vs project-relative).
    for key, asset in assets_by_ref.items():
        if "/" in key and (norm.endswith("/" + key) or key.endswith("/" + norm)):
            return asset
    # A still pre-rendered to a clip under the same name ("kenburns/ch1_shot01.mp4"
    # for "images/ch1_shot01.jpg") is still that still.
    stem = PurePath(norm).stem
    return next((a for key, a in assets_by_ref.items()
                 if "/" in key and a.get("type") in STILL_ASSET_TYPES and PurePath(key).stem == stem), None)


def _is_image(source: str, asset: Optional[dict]) -> bool:
    if asset is not None:
        return asset.get("type") in STILL_ASSET_TYPES
    return PurePath(source.split("?")[0]).suffix.lower() in IMAGE_EXTENSIONS


def _graphic_class(cut: Mapping[str, Any], cut_type: str, source: str,
                   assets_by_ref: Mapping[str, dict]) -> str:
    """``graphic`` when the documentary renderer animates the cut, else ``card``."""
    if cut_type in STAT_TYPES:
        return "graphic" if str(cut.get("value") or "").strip() else "card"
    if cut_type in UNDRAWN_GRAPHIC_TYPES:
        return "card"
    # Same check the renderer adapter uses to fall back to a title card.
    from tools.video.cinematic_diagrams import diagram_problem

    has_image = bool(source) and _is_image(source, _lookup(source, assets_by_ref))
    return "graphic" if diagram_problem(dict(cut), has_image) is None else "card"


def classify_cut(cut: Mapping[str, Any], assets_by_ref: Mapping[str, dict]) -> str:
    """``video`` | ``graphic`` | ``still`` | ``card`` (see module docstring)."""
    cut_type = str(cut.get("type") or "").lower()
    source = str(cut.get("source") or "").strip()
    if cut_type == "diagram" or cut_type in STAT_TYPES or cut_type in UNDRAWN_GRAPHIC_TYPES:
        return _graphic_class(cut, cut_type, source, assets_by_ref)
    if cut_type in CARD_TYPES or not source:
        return "card"
    asset = _lookup(source, assets_by_ref)
    if asset is not None:
        return "video" if asset.get("type") in MOTION_ASSET_TYPES else "still"
    if assets_by_ref:
        return "still"  # not in the manifest: no motion credit for unknown footage
    return "still" if _is_image(source, None) else "video"


def _cut_seconds(cut: Mapping[str, Any]) -> float:
    try:
        length = float(cut.get("out_seconds", 0)) - float(cut.get("in_seconds", 0))
        speed = float(cut.get("speed", 1.0) or 1.0)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, length / speed) if speed > 0 else 0.0


def motion_mix_report(edit: Any, asset_manifest: Any = None) -> MotionMixReport:
    assets_by_ref = _asset_index(asset_manifest)
    cuts = edit.get("cuts") if isinstance(edit, dict) else None
    seconds = {"motion": 0.0, "still": 0.0, "card": 0.0}
    runs: list[tuple[str, ...]] = []
    current: list[str] = []
    classes: list[tuple[str, str]] = []
    for i, cut in enumerate(c for c in (cuts if isinstance(cuts, list) else []) if isinstance(c, dict)):
        if cut.get("layer", "primary") != "primary":
            continue
        cid = str(cut.get("id") or f"#{i}")
        kind = classify_cut(cut, assets_by_ref)
        classes.append((cid, kind))
        seconds["motion" if kind in ("video", "graphic") else kind] += _cut_seconds(cut)
        if kind == "still":
            current.append(cid)
        elif kind != "card" and current:
            runs.append(tuple(current))
            current = []
    if current:
        runs.append(tuple(current))
    return MotionMixReport(seconds["motion"], seconds["still"], seconds["card"],
                           tuple(runs), tuple(classes), assets_by_ref)


def motion_mix_violations(edit: Any, asset_manifest: Any = None, proposal: Any = None) -> list[str]:
    policy = MotionPolicy.from_proposal(proposal)
    if not policy.enabled:
        return []
    report = motion_mix_report(edit, asset_manifest)
    ratio = report.motion_ratio
    if ratio is None:
        return []
    violations: list[str] = []
    if ratio + 1e-9 < policy.min_motion_ratio:
        violations.append(
            f"edit: only {ratio:.0%} of footage time moves ({report.motion_seconds:.1f}s video/diagrams vs "
            f"{report.still_seconds:.1f}s stills); the documentary needs at least {policy.min_motion_ratio:.0%}. "
            f"Replace stills with archival video or animated diagrams (cut type \"diagram\") where the "
            f"narration explains a number, distance, process or map"
        )
    for run in report.still_runs:
        if len(run) > policy.max_consecutive_stills:
            violations.append(
                f"edit: {len(run)} stills in a row ({', '.join(run)}); at most "
                f"{policy.max_consecutive_stills} may play back to back. Break the run with video or a diagram"
            )
    return violations
