"""color_grade operation="match": gentle per-clip normalization for mixed stock.

Stock clips from different sources disagree on exposure, saturation and
white balance. ``match`` measures a clip (sampled frames) and nudges it toward
a target profile or a reference clip, with every correction clamped so the
result never looks processed. These tests generate dark / bright / tinted
clips with ffmpeg and check that the stats move toward the target and that
the applied corrections stay inside the published bounds.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from tools.enhancement.color_grade import ColorGrade
from tools.enhancement.color_match import (
    DEFAULT_TARGET,
    EXPOSURE_GAMMA_BOUNDS,
    SATURATION_BOUNDS,
    WHITE_BALANCE_BOUNDS,
    ClipStats,
    analyse_clip,
    correction_for,
)

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)


def _clip(path: Path, vf: str | None = None) -> Path:
    """Moving test pattern, desaturated toward natural-footage levels
    (raw testsrc2 is almost fully saturated, unlike real stock)."""
    chain = "hue=s=0.35" + (f",{vf}" if vf else "")
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "testsrc2=size=320x180:rate=24:duration=2",
        "-vf", chain,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)
    return path


def _match(src: Path, out: Path, **extra):
    return ColorGrade().execute({
        "operation": "match",
        "input_path": str(src),
        "output_path": str(out),
        **extra,
    })


def _within(value: float, bounds: tuple[float, float]) -> bool:
    low, high = bounds
    return low - 1e-6 <= value <= high + 1e-6


# --- pure correction maths -------------------------------------------------


def _stats(luma: float, sat: float, cast=(1.0, 1.0, 1.0)) -> ClipStats:
    return ClipStats(luma=luma, saturation=sat, cast=cast)


def test_on_target_clip_gets_identity_correction():
    target = _stats(DEFAULT_TARGET.luma, DEFAULT_TARGET.saturation)
    c = correction_for(target, target, strength=1.0)
    assert c.gamma == pytest.approx(1.0)
    assert c.saturation == pytest.approx(1.0)
    assert c.channel_gains == pytest.approx((1.0, 1.0, 1.0))


def test_zero_strength_is_identity():
    c = correction_for(_stats(0.1, 0.8, (1.3, 1.0, 0.7)), DEFAULT_TARGET, strength=0.0)
    assert c.gamma == pytest.approx(1.0)
    assert c.saturation == pytest.approx(1.0)
    assert c.channel_gains == pytest.approx((1.0, 1.0, 1.0))


def test_extreme_clip_corrections_are_clamped():
    c = correction_for(_stats(0.03, 0.95, (1.6, 1.0, 0.5)), DEFAULT_TARGET, strength=1.0)
    assert c.gamma == pytest.approx(EXPOSURE_GAMMA_BOUNDS[1])
    assert c.saturation == pytest.approx(SATURATION_BOUNDS[0])
    assert all(_within(g, WHITE_BALANCE_BOUNDS) for g in c.channel_gains)
    # Red cast is pulled down, blue pushed up.
    assert c.channel_gains[0] < 1.0 < c.channel_gains[2]


def test_monochrome_footage_is_not_resaturated():
    c = correction_for(_stats(0.45, 0.005), DEFAULT_TARGET, strength=1.0)
    assert c.saturation == pytest.approx(1.0)


# --- rendered clips --------------------------------------------------------


@needs_ffmpeg
def test_dark_clip_is_lifted_toward_target(tmp_path):
    src = _clip(tmp_path / "dark.mp4", "colorlevels=romax=0.4:gomax=0.4:bomax=0.4")
    result = _match(src, tmp_path / "out.mp4")

    assert result.success, result.error
    data = result.data
    before, after, target = data["before"], data["after"], data["target"]
    assert after["luma"] > before["luma"]
    assert abs(after["luma"] - target["luma"]) < abs(before["luma"] - target["luma"])
    assert _within(data["correction"]["gamma"], EXPOSURE_GAMMA_BOUNDS)
    assert Path(data["output"]).exists()
    assert data["output"] != str(src)


@needs_ffmpeg
def test_bright_clip_is_lowered_toward_target(tmp_path):
    src = _clip(tmp_path / "bright.mp4", "colorlevels=romin=0.45:gomin=0.45:bomin=0.45")
    result = _match(src, tmp_path / "out.mp4")

    assert result.success, result.error
    before, after, target = result.data["before"], result.data["after"], result.data["target"]
    assert after["luma"] < before["luma"]
    assert abs(after["luma"] - target["luma"]) < abs(before["luma"] - target["luma"])
    # Gentle: a bright clip is pulled toward the target, never flipped past it.
    assert after["luma"] > target["luma"] - 0.05


@needs_ffmpeg
def test_tinted_clip_white_balance_moves_toward_neutral_and_stays_bounded(tmp_path):
    src = _clip(tmp_path / "tinted.mp4", "colorchannelmixer=rr=0.82:gg=0.92:bb=1.0")
    # Hold saturation at its measured level so only white balance acts.
    before = analyse_clip(src)
    result = _match(src, tmp_path / "out.mp4", target={"saturation": before.saturation})

    assert result.success, result.error
    before_cast = result.data["before"]["cast"]
    after_cast = result.data["after"]["cast"]

    def spread(cast):
        return max(cast) - min(cast)

    assert spread(after_cast) < spread(before_cast)
    # The starved red channel comes up, the dominant green comes down.
    assert after_cast[0] > before_cast[0]
    assert after_cast[1] < before_cast[1]
    gains = result.data["correction"]["channel_gains"]
    assert all(_within(g, WHITE_BALANCE_BOUNDS) for g in gains)
    # Each channel moved by no more than the white-balance bound allows
    # (plus codec / sampling slack): nudged, not repainted.
    for b, a in zip(before_cast, after_cast):
        assert abs(a / b - 1.0) <= (WHITE_BALANCE_BOUNDS[1] - 1.0) + 0.03
    assert result.data["after"]["luma"] == pytest.approx(result.data["before"]["luma"], abs=0.03)


@needs_ffmpeg
def test_oversaturated_clip_is_calmed_within_bounds(tmp_path):
    src = _clip(tmp_path / "vivid.mp4", "hue=s=2.6")
    result = _match(src, tmp_path / "out.mp4")

    assert result.success, result.error
    before, after = result.data["before"], result.data["after"]
    assert after["saturation"] < before["saturation"]
    ratio = after["saturation"] / before["saturation"]
    assert ratio >= SATURATION_BOUNDS[0] - 0.05


@needs_ffmpeg
def test_match_toward_reference_clip(tmp_path):
    ref = _clip(tmp_path / "ref.mp4", "colorlevels=romin=0.2:gomin=0.2:bomin=0.2")
    src = _clip(tmp_path / "dark.mp4", "colorlevels=romax=0.5:gomax=0.5:bomax=0.5")
    result = _match(src, tmp_path / "out.mp4", reference_path=str(ref))

    assert result.success, result.error
    data = result.data
    assert data["reference"] == str(ref)
    assert data["after"]["luma"] > data["before"]["luma"]
    assert abs(data["after"]["luma"] - data["target"]["luma"]) < abs(
        data["before"]["luma"] - data["target"]["luma"]
    )


@needs_ffmpeg
def test_strength_zero_leaves_the_picture_alone(tmp_path):
    src = _clip(tmp_path / "dark.mp4", "colorlevels=romax=0.4:gomax=0.4:bomax=0.4")
    result = _match(src, tmp_path / "out.mp4", strength=0)

    assert result.success, result.error
    assert result.data["after"]["luma"] == pytest.approx(result.data["before"]["luma"], abs=0.01)


def test_missing_reference_is_an_error(tmp_path):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"fake")
    result = _match(src, tmp_path / "out.mp4", reference_path=str(tmp_path / "nope.mp4"))
    assert not result.success
    assert "reference" in result.error.lower()


def test_out_of_range_strength_is_an_error(tmp_path):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"fake")
    result = _match(src, tmp_path / "out.mp4", strength=3)
    assert not result.success
    assert "strength" in result.error


def test_schema_and_cache_key_cover_match_inputs():
    props = ColorGrade.input_schema["properties"]
    assert "match" in props["operation"]["enum"]
    for field in ("reference_path", "strength", "target", "operation"):
        assert field in props
        assert field in ColorGrade.idempotency_key_fields
