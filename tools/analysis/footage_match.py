"""Footage match: score stock-footage candidates against their shot-list slot.

A candidate is a video clip or a still image (by extension: jpg, jpeg, png,
webp, bmp, tif, tiff). For a clip the tool samples a few frames; a still is
its own single frame and is scored from the image file directly (nothing is
extracted). Then it runs cheap deterministic checks, and (when CLIP is installed) measures how well the
frames show the slot description and the narration line. It returns a
verdict per clip plus the frame paths, so the agent can look at the frames
and do the part no embedding can: the contradiction check (wrong place, era,
flag, logo, foreign-language text).

Scoring
-------
CLIP ViT-B/32 cosine similarity via ``lib.clip_embedder`` (the same model and
score scale as ``corpus_builder`` / ``clip_search``). Per frame::

    combined = 0.7 * sim(frame, description) + 0.3 * sim(frame, narration)

The description is weighted higher because it is written as a visual brief;
narration is abstract prose and CLIP scores it lower and noisier, so it acts
as a tie-breaker. When only one text is present it gets the full weight.
``clip_score`` is the max of ``combined`` over the sampled frames (one good
frame is enough: the edit can trim to it).

Verdict, first match wins:

- any ``reject``-severity heuristic flag (black, too short, missing file,
  unreadable)                                        -> ``reject``
- ``clip_score`` unknown (CLIP unavailable)          -> ``review``
- ``clip_score < reject_below`` (default 0.18)       -> ``reject``
- ``clip_score < threshold`` (default 0.22, the corpus pipeline's
  acceptable-match floor)                            -> ``review``
- any ``review``-severity flag (frozen, letterbox, pillarbox, low resolution,
  needs_slowdown, low_text_relevance)                -> ``review``
- otherwise                                          -> ``accept``

``accept`` never replaces looking at the frames; it only means the clip is
worth looking at first.

Stills get the same CLIP scale and thresholds as clips. Length checks
(``too_short``, ``needs_slowdown``) and the motion check (``frozen``) apply
to video only: a still has no length, and the edit animates it.

Degraded mode
-------------
CLIP needs ``torch`` and ``transformers`` (optional, heavy). Without them,
or if the model fails to load, the tool still runs every heuristic and still
returns frames: ``status: "degraded"``, ``clip_score: null`` and no clip can
be ``accept`` (best case ``review``). ``get_status()`` stays AVAILABLE because
the heuristics and frame extraction need only ffmpeg, Pillow and numpy;
``get_info()["operation_statuses"]`` reports whether ``clip_scoring`` is
available.

Metadata check
--------------
When a candidate carries source metadata (``title``, ``source_tags``,
``source_description`` as returned by the stock search; ``description`` is
the slot brief, not metadata), ``text_relevance`` compares its content words
with the slot narration + description. No shared word adds a
``review``-severity ``low_text_relevance`` flag. It runs with and without
CLIP: in degraded mode it is the only relevance signal, and CLIP alone is
fooled by look-alikes (a Skydance studio-logo clip, a starfield behind the
logo, scored 0.256 against "Voyager drifting through deep space" and would
have been accepted). It never rejects, because titles are often terse or
generic; it only sends the clip to a human look.
"""

from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolStability,
    ToolStatus,
    ToolTier,
)

# --- Scoring defaults (CLIP ViT-B/32 cosine scale) ---
DEFAULT_THRESHOLD = 0.22  # same floor as documentary-montage asset-director
DEFAULT_REJECT_BELOW = 0.18
DEFAULT_DESCRIPTION_WEIGHT = 0.7
DEFAULT_FRAMES_PER_CLIP = 3
DEFAULT_MIN_SHORT_SIDE = 720

# --- Heuristic constants (luma on a 0-255 scale) ---
SKIP_LEAD_SECONDS = 0.5
BLACK_LUMA_P99 = 24.0  # a frame whose 99th-percentile luma is below this is black
BAR_LUMA_P95 = 24.0  # a row/column this dark counts as part of a matte bar
BAR_MIN_FRACTION = 0.06  # each bar must cover at least this share of the frame
FROZEN_MEAN_DIFF = 0.5  # max mean abs diff between sampled frames
NEAR_STATIC_MEAN_DIFF = 2.0
DURATION_TOLERANCE = 0.05
# edit-director may slow a clip down to 0.75x to fill its slot.
MIN_PLAYBACK_SPEED = 0.75
MOTION_THUMB = (64, 36)
MATTE_THUMB_WIDTH = 160

VERDICT_ORDER = {"accept": 0, "review": 1, "reject": 2}

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})

# --- Text relevance (degraded-mode metadata check) ---
METADATA_FIELDS = ("title", "source_tags", "source_description")
MIN_TOKEN_LENGTH = 3
MIN_STEM_LENGTH = 4
STEM_SUFFIXES = ("ing", "es", "ed", "s")
STOPWORDS = frozenset("""
    the and for from with into onto toward towards over under its his her their this
    that these those was were are been has had have not than then there here which who
    whom what when where while also more most very just only about after before between
    during our you your they them will would can could video clip footage stock free
    image photo
""".split())

AGENT_CHECK = (
    "Open the returned frames and reject any clip that contradicts its narration "
    "line even if it scored well: wrong place (skyline, flag, signage of another "
    "country), wrong era (vehicles, clothing, technology), readable foreign-language "
    "text, brand logos or watermarks, or the wrong subject entirely. For "
    "must_be_authentic slots, confirm the footage plausibly shows the real event, "
    "place or person; CLIP cannot verify authenticity."
)


# ----------------------------------------------------------------------
# CLIP hooks (module-level so tests can replace them)
# ----------------------------------------------------------------------


def _clip_available() -> bool:
    """True when the optional CLIP deps are importable. Does not import torch."""
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


def _embed_images(paths: Sequence[str]) -> np.ndarray:
    from lib.clip_embedder import embed_images

    return embed_images(list(paths))


def _embed_texts(texts: Sequence[str]) -> np.ndarray:
    from lib.clip_embedder import embed_texts

    return embed_texts(list(texts))


def _clip_model_id() -> str:
    from lib.clip_embedder import model_info

    return model_info()["model_id"]


# ----------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------


def sample_timestamps(duration: float, count: int, skip: float = SKIP_LEAD_SECONDS) -> list[float]:
    """Evenly spaced interior timestamps after the first ``skip`` seconds.

    Frames sit at the centres of ``count`` equal segments, so none lands on
    the final frame (which ffmpeg often cannot seek to). Clips shorter than
    the lead-in are sampled from the start.
    """
    if duration <= 0 or count <= 0:
        return []
    start = skip if duration > skip else 0.0
    span = duration - start
    return [round(start + span * (i + 0.5) / count, 3) for i in range(count)]


def _flag(code: str, severity: str, detail: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "detail": detail}


def decide_verdict(
    clip_score: Optional[float],
    flags: Sequence[dict],
    threshold: float,
    reject_below: float,
) -> tuple[str, list[str]]:
    """Return ``(verdict, reasons)`` from the CLIP score and heuristic flags."""
    hard = [f for f in flags if f["severity"] == "reject"]
    if hard:
        return "reject", [f["detail"] for f in hard]
    soft = [f["detail"] for f in flags if f["severity"] == "review"]
    if clip_score is None:
        return "review", ["no CLIP score; judge the frames visually", *soft]
    if clip_score < reject_below:
        return "reject", [f"CLIP score {clip_score:.3f} below reject floor {reject_below}"]
    if clip_score < threshold:
        return "review", [f"CLIP score {clip_score:.3f} below accept threshold {threshold}", *soft]
    if soft:
        return "review", soft
    return "accept", [f"CLIP score {clip_score:.3f} at or above {threshold}"]


def _bar_fraction(lines: np.ndarray) -> float:
    """Smaller of the leading/trailing dark-line runs, as a share of all lines."""
    dark = np.percentile(lines, 95, axis=1) < BAR_LUMA_P95
    total = len(dark)
    if total == 0 or dark.all():
        return 0.0
    lead = int(np.argmin(dark))
    trail = int(np.argmin(dark[::-1]))
    return min(lead, trail) / total


def analyze_frames(frame_paths: Sequence[str]) -> tuple[list[dict], dict[str, Any]]:
    """Black / frozen / near-static / letterbox / pillarbox checks on frames."""
    from PIL import Image

    gray = []
    for p in frame_paths:
        with Image.open(p) as img:
            gray.append(img.convert("L"))
    if not gray:
        return [_flag("no_frames", "reject", "no frames could be extracted")], {}

    p99 = [float(np.percentile(np.asarray(g), 99)) for g in gray]
    black_idx = [i for i, v in enumerate(p99) if v < BLACK_LUMA_P99]
    metrics: dict[str, Any] = {"black_frames": len(black_idx)}
    if len(black_idx) == len(gray):
        return [_flag("black", "reject", "every sampled frame is black")], metrics

    flags: list[dict] = []
    if black_idx:
        flags.append(_flag("partly_black", "info",
                           f"{len(black_idx)} of {len(gray)} sampled frames are black"))

    thumbs = [np.asarray(g.resize(MOTION_THUMB), dtype=np.float32) for g in gray]
    if len(thumbs) > 1:
        motion = max(float(np.abs(a - b).mean()) for a, b in zip(thumbs, thumbs[1:]))
        metrics["motion"] = round(motion, 3)
        if motion < FROZEN_MEAN_DIFF:
            flags.append(_flag("frozen", "review", "sampled frames are identical (still image?)"))
        elif motion < NEAR_STATIC_MEAN_DIFF:
            flags.append(_flag("near_static", "info", "very little movement between frames"))

    lit = [g for i, g in enumerate(gray) if i not in black_idx]
    mattes = []
    for g in lit:
        h = max(1, round(g.height * MATTE_THUMB_WIDTH / g.width))
        arr = np.asarray(g.resize((MATTE_THUMB_WIDTH, h)), dtype=np.float32)
        mattes.append((_bar_fraction(arr), _bar_fraction(arr.T)))
    rows = min(m[0] for m in mattes)
    cols = min(m[1] for m in mattes)
    metrics["matte"] = {"rows": round(rows, 3), "columns": round(cols, 3)}
    if rows >= BAR_MIN_FRACTION:
        flags.append(_flag("letterbox", "review", f"black bars top and bottom ({rows:.0%} each)"))
    if cols >= BAR_MIN_FRACTION:
        flags.append(_flag("pillarbox", "review", f"black bars left and right ({cols:.0%} each)"))
    return flags, metrics


def _content_words(text: str) -> set[str]:
    """Lowercase content-word stems: no stopwords, digits or very short tokens."""
    words = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if len(token) < MIN_TOKEN_LENGTH or token.isdigit() or token in STOPWORDS:
            continue
        for suffix in STEM_SUFFIXES:
            if token.endswith(suffix) and len(token) - len(suffix) >= MIN_STEM_LENGTH:
                token = token[: -len(suffix)]
                break
        words.add(token)
    return words


def text_relevance(metadata: str, slot_text: str) -> Optional[dict[str, Any]]:
    """Share of the metadata's content words that also appear in the slot text.

    Returns ``{"score", "matched"}`` (score in [0, 1]), or None when either
    side has no content words to compare.
    """
    meta, slot = _content_words(metadata), _content_words(slot_text)
    if not meta or not slot:
        return None
    matched = sorted(meta & slot)
    return {"score": round(len(matched) / len(meta), 4), "matched": matched}


def _metadata_text(cand: dict) -> str:
    parts = []
    for key in METADATA_FIELDS:
        value = cand.get(key)
        if isinstance(value, (list, tuple)):
            parts.extend(str(v) for v in value)
        elif value:
            parts.append(str(value))
    return " ".join(parts)


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _sort_key(entry: dict) -> tuple:
    score = entry["clip_score"]
    return (VERDICT_ORDER[entry["verdict"]], -(score if score is not None else -1.0))


def rank_by_slot(results: list[dict]) -> tuple[list[dict], dict[str, Optional[str]]]:
    """Group by slot (first-seen order), best first; best non-reject per slot."""
    slots: dict[str, list[dict]] = {}
    for entry in results:
        slots.setdefault(entry["slot_id"], []).append(entry)
    ranked: list[dict] = []
    best: dict[str, Optional[str]] = {}
    for slot_id, entries in slots.items():
        ordered = [{**e, "rank": i + 1} for i, e in enumerate(sorted(entries, key=_sort_key))]
        ranked.extend(ordered)
        top = ordered[0]
        best[slot_id] = top["clip_path"] if top["verdict"] != "reject" else None
    return ranked, best


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "clip"


# ----------------------------------------------------------------------
# Tool
# ----------------------------------------------------------------------


def _length_flags(clip_seconds: float, slot_seconds: Any) -> list[dict]:
    """Too short even at MIN_PLAYBACK_SPEED -> reject; fits only when slowed -> review."""
    if slot_seconds is None:
        return []
    slot = float(slot_seconds)
    if clip_seconds + DURATION_TOLERANCE >= slot:
        return []
    if clip_seconds / MIN_PLAYBACK_SPEED + DURATION_TOLERANCE >= slot:
        speed = max(MIN_PLAYBACK_SPEED, round(clip_seconds / slot, 2))
        return [_flag("needs_slowdown", "review",
                      f"clip is {clip_seconds:.2f}s for a {slot:.2f}s slot; use speed {speed:g} or split the slot")]
    return [_flag("too_short", "reject",
                  f"clip is {clip_seconds:.2f}s, slot needs {slot:.2f}s even at {MIN_PLAYBACK_SPEED:g}x speed")]


class FootageMatch(BaseTool):
    name = "footage_match"
    version = "0.1.0"
    tier = ToolTier.ANALYZE
    capability = "analysis"
    provider = "openmontage"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["cmd:ffmpeg", "cmd:ffprobe", "python:numpy", "python:PIL"]
    install_instructions = (
        "Install FFmpeg: https://ffmpeg.org/download.html\n"
        "Optional, for CLIP scoring (CPU wheel is enough):\n"
        "  pip install -r requirements-clip.txt "
        "--extra-index-url https://download.pytorch.org/whl/cpu\n"
        "(without them the tool runs heuristics plus a metadata text check)."
    )
    agent_skills = ["ffmpeg"]

    capabilities = [
        "footage_narration_match",
        "footage_quality_screen",
        "candidate_ranking",
    ]
    supports = {
        "clip_scoring": "optional (torch + transformers)",
        "heuristics": True,
        "rank_mode": True,
    }
    best_for = [
        "checking stock-footage candidates against a shot-list slot before picking",
        "scoring still images (archival photos, maps) against their narration line",
        "ranking several candidates for one slot",
        "catching black, frozen, letterboxed, low-res or too-short clips",
    ]
    not_good_for = [
        "deciding authenticity or spotting contradictions alone (view the frames)",
        "searching for footage (use direct_clip_search or clip_search)",
    ]

    input_schema = {
        "type": "object",
        "required": ["candidates"],
        "properties": {
            "candidates": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["clip_path", "slot_id"],
                    "properties": {
                        "clip_path": {
                            "type": "string",
                            "description": "Video clip or still image (jpg/png/webp/...).",
                        },
                        "slot_id": {"type": "string"},
                        "narration": {"type": "string"},
                        "description": {"type": "string"},
                        "must_be_authentic": {"type": "boolean"},
                        "duration_seconds": {
                            "type": "number",
                            "description": "Slot length; a shorter clip is rejected "
                                           "(video only; stills have no length).",
                        },
                        "title": {
                            "type": "string",
                            "description": "Source title, for the degraded-mode text check.",
                        },
                        "source_tags": {
                            "type": ["string", "array"],
                            "items": {"type": "string"},
                            "description": "Source tags (direct_clip_search source_tags).",
                        },
                        "source_description": {
                            "type": "string",
                            "description": "Source page description (not the slot brief).",
                        },
                    },
                },
            },
            "frames_per_clip": {"type": "integer", "minimum": 1, "default": 3},
            "threshold": {
                "type": "number",
                "default": DEFAULT_THRESHOLD,
                "description": "CLIP score at or above which a clean clip is accepted.",
            },
            "reject_below": {
                "type": "number",
                "default": DEFAULT_REJECT_BELOW,
                "description": "CLIP score below which a clip is rejected.",
            },
            "description_weight": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": DEFAULT_DESCRIPTION_WEIGHT,
                "description": "Weight of the description score; narration gets the rest.",
            },
            "min_short_side": {
                "type": "integer",
                "default": DEFAULT_MIN_SHORT_SIDE,
                "description": "Flag clips whose shorter side is below this many pixels.",
            },
            "rank": {
                "type": "boolean",
                "default": False,
                "description": "Sort results per slot, best first, and add best_by_slot.",
            },
            "output_dir": {
                "type": "string",
                "description": "Where sampled frames are written "
                               "(default: <first clip dir>/footage_match_frames).",
            },
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=1024, vram_mb=0, disk_mb=100)
    side_effects = ["writes sampled frame images under output_dir (videos only)"]
    user_visible_verification = [
        "Open each result's frames and check for contradictions with the narration",
    ]

    # get_status() is the inherited dependency check on purpose: CLIP is not a
    # declared dependency, so a missing torch/transformers leaves the tool
    # AVAILABLE (heuristics + frames). operation_statuses() reports CLIP.

    def operation_statuses(self) -> dict[str, str]:
        base = "available" if self.get_status() == ToolStatus.AVAILABLE else "unavailable"
        clip = "available" if base == "available" and _clip_available() else "unavailable"
        return {"heuristics": base, "clip_scoring": clip}

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        info["operation_statuses"] = self.operation_statuses()
        return info

    # ------------------------------------------------------------------

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        start = time.time()
        candidates = inputs.get("candidates") or []
        error = _validate(candidates)
        if error:
            return ToolResult(success=False, error=error)

        settings = {
            "threshold": float(inputs.get("threshold", DEFAULT_THRESHOLD)),
            "reject_below": float(inputs.get("reject_below", DEFAULT_REJECT_BELOW)),
            "description_weight": float(
                inputs.get("description_weight", DEFAULT_DESCRIPTION_WEIGHT)),
            "frames_per_clip": int(inputs.get("frames_per_clip", DEFAULT_FRAMES_PER_CLIP)),
            "min_short_side": int(inputs.get("min_short_side", DEFAULT_MIN_SHORT_SIDE)),
        }
        output_dir = Path(inputs.get("output_dir")
                          or Path(candidates[0]["clip_path"]).parent / "footage_match_frames")
        clip = {"enabled": _clip_available(), "error": None}
        if not clip["enabled"]:
            clip["error"] = "CLIP deps (torch, transformers) not installed"

        results = []
        for index, cand in enumerate(candidates):
            frame_dir = output_dir / _safe_name(cand["slot_id"]) / (
                f"{index:02d}_{_safe_name(Path(cand['clip_path']).stem)}")
            results.append(self._evaluate(cand, frame_dir, settings, clip))

        data: dict[str, Any] = {
            "status": "ok" if clip["enabled"] else "degraded",
            "mode": "clip+heuristics" if clip["enabled"] else "heuristics_only",
            "clip_available": bool(clip["enabled"]),
            "clip_error": clip["error"],
            "model": _clip_model_id() if clip["enabled"] else None,
            "threshold": settings["threshold"],
            "reject_below": settings["reject_below"],
            "weights": {"description": settings["description_weight"],
                        "narration": round(1.0 - settings["description_weight"], 6)},
            "output_dir": str(output_dir),
            "agent_check": AGENT_CHECK,
        }
        if inputs.get("rank"):
            results, data["best_by_slot"] = rank_by_slot(results)
        data["results"] = results
        data["summary"] = {v: sum(1 for r in results if r["verdict"] == v) for v in VERDICT_ORDER}
        return ToolResult(
            success=True,
            data=data,
            artifacts=[str(output_dir)],
            duration_seconds=round(time.time() - start, 2),
        )

    def _evaluate(self, cand: dict, frame_dir: Path, settings: dict, clip: dict) -> dict:
        path = Path(cand["clip_path"])
        entry: dict[str, Any] = {
            "slot_id": cand["slot_id"],
            "clip_path": str(path),
            "media_type": "image" if _is_image(path) else "video",
            "must_be_authentic": bool(cand.get("must_be_authentic", False)),
            "clip_score": None,
            "description_score": None,
            "narration_score": None,
            "best_frame_index": None,
            "frames": [],
            "flags": [],
            "probe": None,
            "metrics": {},
            "text_relevance": None,
        }
        screen = self._screen_image if entry["media_type"] == "image" else self._screen
        flags, frames = screen(path, cand, frame_dir, settings, entry)
        entry["frames"] = frames
        if clip["enabled"] and frames:
            self._score(entry, cand, settings, clip)
        flags += self._text_check(entry, cand)
        verdict, reasons = decide_verdict(
            entry["clip_score"], flags, settings["threshold"], settings["reject_below"])
        if entry["must_be_authentic"]:
            reasons.append("must_be_authentic: confirm the frames show the real subject")
        entry.update(flags=flags, verdict=verdict, reasons=reasons)
        return entry

    def _screen(self, path: Path, cand: dict, frame_dir: Path, settings: dict,
                entry: dict) -> tuple[list[dict], list[dict]]:
        """Probe, sample frames and run heuristics. Mutates ``entry`` probe/metrics."""
        if not path.is_file():
            return [_flag("missing_file", "reject", f"file not found: {path}")], []
        try:
            probe = self._probe(path)
        except Exception as exc:  # unreadable or not a video
            return [_flag("unreadable", "reject", f"ffprobe failed: {exc}")], []
        entry["probe"] = probe

        flags = self._resolution_flags(probe["width"], probe["height"], settings)
        flags += _length_flags(probe["duration"], cand.get("duration_seconds"))

        frames = self._sample(path, frame_dir, probe["duration"], settings["frames_per_clip"])
        frame_flags, metrics = analyze_frames([f["path"] for f in frames])
        entry["metrics"] = metrics
        return flags + frame_flags, frames

    def _screen_image(self, path: Path, cand: dict, frame_dir: Path, settings: dict,
                      entry: dict) -> tuple[list[dict], list[dict]]:
        """A still is its own single frame: no sampling, no length or motion checks."""
        from PIL import Image

        if not path.is_file():
            return [_flag("missing_file", "reject", f"file not found: {path}")], []
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                width, height = img.size
        except Exception as exc:  # PIL raises many types for corrupt files
            return [_flag("unreadable", "reject", f"image could not be read: {exc}")], []
        entry["probe"] = {"width": width, "height": height, "duration": None}

        flags = self._resolution_flags(width, height, settings)
        frames = [{"path": str(path), "timestamp_seconds": None, "index": 0}]
        frame_flags, metrics = analyze_frames([str(path)])
        entry["metrics"] = metrics
        return flags + frame_flags, frames

    @staticmethod
    def _resolution_flags(width: int, height: int, settings: dict) -> list[dict]:
        if min(width, height) >= settings["min_short_side"]:
            return []
        return [_flag("low_resolution", "review",
                      f"{width}x{height} is below {settings['min_short_side']}px on the short side")]

    @staticmethod
    def _text_check(entry: dict, cand: dict) -> list[dict]:
        """Record metadata/slot word overlap; flag metadata that shares no word."""
        slot_text = " ".join((cand.get(k) or "") for k in ("narration", "description"))
        relevance = text_relevance(_metadata_text(cand), slot_text)
        entry["text_relevance"] = relevance
        if relevance is None or relevance["score"] > 0:
            return []
        return [_flag("low_text_relevance", "review",
                      "source metadata (title/tags) shares no words with the narration "
                      "or description; check the frames show the right subject")]

    def _probe(self, path: Path) -> dict[str, Any]:
        out = self.run_command([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "json", str(path),
        ]).stdout
        data = json.loads(out)
        stream = (data.get("streams") or [None])[0]
        if not stream:
            raise ValueError("no video stream")
        return {
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "duration": float(data.get("format", {}).get("duration", 0.0)),
        }

    def _sample(self, path: Path, frame_dir: Path, duration: float, count: int) -> list[dict]:
        from tools.analysis.frame_sampler import FrameSampler

        result = FrameSampler().execute({
            "input_path": str(path),
            "strategy": "timestamps",
            "timestamps": sample_timestamps(duration, count),
            "output_dir": str(frame_dir),
            "format": "jpg",
        })
        if not result.success:
            return []
        return [{"path": f["path"], "timestamp_seconds": f["timestamp_seconds"],
                 "index": f["index"]} for f in result.data["frames"]]

    def _score(self, entry: dict, cand: dict, settings: dict, clip: dict) -> None:
        """Fill CLIP scores on ``entry``; on failure disable CLIP for the run."""
        texts = {k: (cand.get(k) or "").strip() for k in ("description", "narration")}
        present = [k for k in ("description", "narration") if texts[k]]
        if not present:
            return
        try:
            frame_vecs = _embed_images([f["path"] for f in entry["frames"]])
            text_vecs = _embed_texts([texts[k] for k in present])
        except Exception as exc:
            clip.update(enabled=False, error=f"{type(exc).__name__}: {exc}")
            return
        sims = {k: frame_vecs @ text_vecs[i] for i, k in enumerate(present)}
        weight = settings["description_weight"] if len(present) == 2 else 1.0
        combined = sims[present[0]] * weight
        if len(present) == 2:
            combined = combined + sims["narration"] * (1.0 - weight)
        best = int(np.argmax(combined))
        entry["frames"] = [
            {**f,
             "description_score": _round(sims.get("description"), i),
             "narration_score": _round(sims.get("narration"), i),
             "combined_score": round(float(combined[i]), 4)}
            for i, f in enumerate(entry["frames"])
        ]
        entry.update(
            clip_score=round(float(combined[best]), 4),
            best_frame_index=best,
            description_score=_round(sims.get("description"), best),
            narration_score=_round(sims.get("narration"), best),
        )


def _round(values: Optional[np.ndarray], index: int) -> Optional[float]:
    return None if values is None else round(float(values[index]), 4)


def _validate(candidates: Any) -> Optional[str]:
    if not isinstance(candidates, list) or not candidates:
        return "candidates must be a non-empty list"
    for i, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            return f"candidates[{i}] must be an object"
        for key in ("clip_path", "slot_id"):
            if not str(cand.get(key) or "").strip():
                return f"candidates[{i}] is missing {key!r}"
    return None
