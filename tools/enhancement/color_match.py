"""Clip colour analysis and bounded correction for mixed-source footage.

Stock clips from different libraries disagree on exposure, saturation and
white balance, so a montage of them flickers between looks. This module
measures a clip from a handful of sampled frames and derives a gentle
correction toward a target profile (or a reference clip's measured profile).

Every correction is partial (``strength``) and clamped to narrow bounds, so a
badly exposed or heavily tinted clip is nudged toward the others rather than
forced to match: the result should read as the same footage, slightly more
consistent, never as obviously processed.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Rec.709 luma weights.
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)

# Correction bounds. Gamma ~ +/-0.4 stop in the midtones; saturation +/-20%;
# per-channel white balance gain +/-6%.
EXPOSURE_GAMMA_BOUNDS = (1 / 1.35, 1.35)
SATURATION_BOUNDS = (0.82, 1.2)
WHITE_BALANCE_BOUNDS = (0.94, 1.06)
DEFAULT_STRENGTH = 0.6

# Analysis parameters.
SAMPLE_FRAMES = 8
SAMPLE_WIDTH = 160
DARK_PIXEL = 0.04            # ignore near-black pixels for saturation
NEUTRAL_LUMA = (0.08, 0.92)  # gray-world uses midtone pixels only
NEUTRAL_MAX_SAT = 0.6        # ...that are not strongly coloured
MIN_NEUTRAL_FRACTION = 0.05
MONOCHROME_SAT = 0.03        # below this, leave saturation alone
DEADBAND = 0.005             # factors this close to 1 are treated as 1
ANALYSIS_TIMEOUT = 300


@dataclass(frozen=True)
class ClipStats:
    """Mean luma and saturation (0..1) and gray-world channel cast (~1.0)."""

    luma: float
    saturation: float
    cast: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "luma": round(self.luma, 4),
            "saturation": round(self.saturation, 4),
            "cast": [round(c, 4) for c in self.cast],
        }


# A neutral, mid-exposure, moderately saturated look typical of graded stock.
DEFAULT_TARGET = ClipStats(luma=0.45, saturation=0.32)


@dataclass(frozen=True)
class Correction:
    gamma: float
    saturation: float
    channel_gains: tuple[float, float, float]

    def to_filter(self) -> str:
        r, g, b = self.channel_gains
        return (
            f"colorchannelmixer=rr={r:.4f}:gg={g:.4f}:bb={b:.4f},"
            f"eq=gamma={self.gamma:.4f}:saturation={self.saturation:.4f}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gamma": round(self.gamma, 4),
            "saturation": round(self.saturation, 4),
            "channel_gains": [round(g, 4) for g in self.channel_gains],
        }


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    return max(bounds[0], min(bounds[1], value))


def _settle(value: float) -> float:
    return 1.0 if abs(value - 1.0) < DEADBAND else value


def _exposure_gamma(luma: float, target: float, strength: float) -> float:
    """eq gamma that moves mean luma part of the way to the target.

    eq applies out = in ** (1 / gamma); the exponent that maps the measured
    mean onto the target is ln(target) / ln(measured).
    """
    if not (0.01 < luma < 0.99) or not (0.01 < target < 0.99):
        return 1.0
    full = math.log(luma) / math.log(target)
    return _settle(_clamp(full ** strength, EXPOSURE_GAMMA_BOUNDS))


def _saturation_gain(sat: float, target: float, strength: float) -> float:
    if sat < MONOCHROME_SAT or target <= 0:
        return 1.0  # black-and-white footage stays black-and-white
    return _settle(_clamp((target / sat) ** strength, SATURATION_BOUNDS))


def _white_balance(
    cast: tuple[float, float, float],
    target: tuple[float, float, float],
    strength: float,
) -> tuple[float, float, float]:
    raw = [(t / c) ** strength if c > 0 else 1.0 for c, t in zip(cast, target)]
    # Keep this clip's mean luma unchanged so WB does not shift exposure:
    # weight each gain by the channel's share of the clip's luma.
    weights = [w * c for w, c in zip(LUMA_WEIGHTS, cast)]
    norm = (sum(w * g for w, g in zip(weights, raw)) / (sum(weights) or 1.0)) or 1.0
    gains = [_settle(_clamp(g / norm, WHITE_BALANCE_BOUNDS)) for g in raw]
    return (gains[0], gains[1], gains[2])


def correction_for(
    stats: ClipStats,
    target: ClipStats,
    strength: float,
    exposed_saturation: float | None = None,
) -> Correction:
    """Bounded correction moving ``stats`` toward ``target`` by ``strength``.

    ``exposed_saturation`` is the clip's saturation as predicted after the
    white-balance and exposure steps. Lifting shadows lowers HSV saturation
    (and darkening raises it), so the saturation step is measured from there
    rather than from the untouched clip.
    """
    strength = max(0.0, min(1.0, strength))
    base_sat = stats.saturation if exposed_saturation is None else exposed_saturation
    return Correction(
        gamma=_exposure_gamma(stats.luma, target.luma, strength),
        saturation=_saturation_gain(base_sat, target.saturation, strength),
        channel_gains=_white_balance(stats.cast, target.cast, strength),
    )


def simulate_exposure(
    rgb: np.ndarray, gains: tuple[float, float, float], gamma: float
) -> np.ndarray:
    """Approximate the colorchannelmixer + eq(gamma) chain on sampled pixels.

    eq applies gamma to the luma plane and leaves chroma alone, so the
    pixels go RGB -> Y/Cb/Cr (Rec.709), Y -> Y ** (1 / gamma), and back.
    """
    balanced = np.clip(rgb * np.asarray(gains), 0.0, 1.0)
    kr, kg, kb = LUMA_WEIGHTS
    y = balanced @ np.asarray(LUMA_WEIGHTS)
    cb = (balanced[:, 2] - y) / (2 * (1 - kb))
    cr = (balanced[:, 0] - y) / (2 * (1 - kr))
    y = np.power(np.clip(y, 0.0, 1.0), 1.0 / gamma)
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    return np.clip(np.stack([r, g, b], axis=1), 0.0, 1.0)


def plan_correction(
    rgb: np.ndarray, target: ClipStats, strength: float
) -> tuple[ClipStats, Correction]:
    """Measure sampled pixels and derive the bounded correction for them."""
    stats = stats_from_pixels(rgb)
    first = correction_for(stats, target, strength)
    exposed = stats_from_pixels(simulate_exposure(rgb, first.channel_gains, first.gamma))
    return stats, correction_for(stats, target, strength, exposed.saturation)


def stats_from_pixels(rgb: np.ndarray) -> ClipStats:
    """Compute ClipStats from an (N, 3) float RGB array in 0..1."""
    luma = rgb @ np.asarray(LUMA_WEIGHTS)
    mx = rgb.max(axis=1)
    mn = rgb.min(axis=1)
    lit = mx > DARK_PIXEL
    sat = np.zeros_like(mx)
    sat[lit] = (mx[lit] - mn[lit]) / mx[lit]

    neutral = (luma > NEUTRAL_LUMA[0]) & (luma < NEUTRAL_LUMA[1]) & (sat < NEUTRAL_MAX_SAT)
    if neutral.mean() < MIN_NEUTRAL_FRACTION:
        neutral = (luma > NEUTRAL_LUMA[0]) & (luma < NEUTRAL_LUMA[1])
    pool = rgb[neutral] if neutral.any() else rgb
    means = pool.mean(axis=0)
    avg = float(means.mean()) or 1.0
    cast = tuple(float(m / avg) for m in means)

    return ClipStats(
        luma=float(luma.mean()),
        saturation=float(sat[lit].mean()) if lit.any() else 0.0,
        cast=(cast[0], cast[1], cast[2]),
    )


def _probe_duration(path: Path) -> float | None:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path),
        ],
        capture_output=True, text=True, timeout=ANALYSIS_TIMEOUT,
    )
    try:
        duration = float(proc.stdout.strip().split("\n")[0])
    except ValueError:
        return None
    return duration if math.isfinite(duration) and duration > 0 else None


def sample_pixels(path: Path, samples: int = SAMPLE_FRAMES) -> np.ndarray:
    """RGB pixels (N, 3, 0..1) from ``samples`` frames spread across the clip."""
    duration = _probe_duration(path)
    rate = f"{samples}/{duration:.4f}" if duration else "1"
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vf", f"fps={rate},scale={SAMPLE_WIDTH}:-2,format=rgb24",
            "-frames:v", str(samples), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True, timeout=ANALYSIS_TIMEOUT,
    )
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", "replace").strip()[-300:]
        raise ValueError(f"Could not sample frames from {path}: {detail or 'no frames'}")
    pixels = np.frombuffer(proc.stdout, dtype=np.uint8)
    pixels = pixels[: len(pixels) - len(pixels) % 3].reshape(-1, 3)
    return pixels.astype(np.float64) / 255.0


def analyse_clip(path: Path, samples: int = SAMPLE_FRAMES) -> ClipStats:
    """Measure a clip from ``samples`` frames spread across its duration."""
    return stats_from_pixels(sample_pixels(path, samples))


def resolve_target(
    reference: ClipStats | None, overrides: dict[str, Any] | None
) -> ClipStats:
    """Target = reference clip stats (or the default), with explicit overrides."""
    base = reference or DEFAULT_TARGET
    overrides = overrides or {}
    luma = float(overrides.get("luma", base.luma))
    saturation = float(overrides.get("saturation", base.saturation))
    if not (0.0 < luma < 1.0) or not (0.0 <= saturation <= 1.0):
        raise ValueError("target.luma must be in (0, 1) and target.saturation in [0, 1]")
    return ClipStats(luma=luma, saturation=saturation, cast=base.cast)
