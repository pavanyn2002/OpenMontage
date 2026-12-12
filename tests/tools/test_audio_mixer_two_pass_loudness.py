"""Two-pass EBU R128 loudness targeting for audio_mixer full_mix.

When a caller asks for a platform loudness (``loudness_preset`` or an
explicit ``loudnorm_target``), full_mix measures the premix first and then
applies loudnorm with the measured values, so the delivered file lands on
the target instead of wherever single-pass dynamic loudnorm drifts to.
The output is re-measured independently here with ffmpeg's loudnorm
analyser to verify the claim.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.audio.audio_mixer import LOUDNESS_PRESETS, AudioMixer

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)

TOLERANCE_LU = 1.0


def _tone(path: Path, frequency: int, duration: float, gain_db: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            f"sine=frequency={frequency}:duration={duration}",
            "-af", f"volume={gain_db}dB", str(path),
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )


def _noise(path: Path, duration: float, amplitude: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            f"anoisesrc=color=pink:amplitude={amplitude}:duration={duration}:seed=7",
            str(path),
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )


def _measure(path: Path) -> dict:
    """Independent EBU R128 measurement of a finished file."""
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-af", "loudnorm=print_format=json", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    blocks = re.findall(r"\{[^{}]*\}", proc.stderr)
    assert blocks, proc.stderr[-500:]
    return json.loads(blocks[-1])


def _mix(tmp_path: Path, **extra) -> tuple:
    speech = tmp_path / "speech.wav"
    music = tmp_path / "music.wav"
    output = tmp_path / "mix.wav"
    # Deliberately quiet sources so the normaliser has real work to do.
    _tone(speech, 440, 8, -32)
    _noise(music, 8, 0.05)
    result = AudioMixer().execute({
        "operation": "full_mix",
        "tracks": [
            {"path": str(speech), "role": "speech"},
            {"path": str(music), "role": "music", "volume": 0.4},
        ],
        "output_path": str(output),
        **extra,
    })
    return result, output


def test_presets_cover_youtube_and_broadcast():
    assert LOUDNESS_PRESETS["youtube"] == -14.0
    assert LOUDNESS_PRESETS["broadcast"] == -23.0


def test_schema_exposes_loudness_preset_enum():
    prop = AudioMixer().input_schema["properties"]["loudness_preset"]
    assert set(prop["enum"]) == set(LOUDNESS_PRESETS)
    assert "loudness_preset" in AudioMixer.idempotency_key_fields


@pytest.mark.parametrize(
    "inputs, expected",
    [
        ({}, None),
        ({"normalize": True}, None),
        ({"loudness_preset": "youtube"}, -14.0),
        ({"loudness_preset": "broadcast"}, -23.0),
        ({"loudnorm_target": -20}, -20.0),
        # An explicit numeric target is more specific than a named preset.
        ({"loudness_preset": "broadcast", "loudnorm_target": -18}, -18.0),
        # normalize=false switches all loudness processing off.
        ({"loudness_preset": "youtube", "normalize": False}, None),
        ({"loudnorm_target": 99}, 0.0),
    ],
)
def test_precise_target_resolution(inputs, expected):
    assert AudioMixer._precise_loudness_target(inputs) == expected


def test_unknown_preset_is_rejected(tmp_path):
    speech = tmp_path / "speech.wav"
    speech.write_bytes(b"")
    result = AudioMixer().execute({
        "operation": "full_mix",
        "tracks": [{"path": str(speech), "role": "speech"}],
        "loudness_preset": "cinema-ish",
        "output_path": str(tmp_path / "out.wav"),
    })
    assert not result.success
    assert "loudness_preset" in result.error


def test_default_full_mix_stays_single_pass(tmp_path):
    """No preset and no explicit target: unchanged one-call behaviour."""
    speech = tmp_path / "speech.wav"
    speech.write_bytes(b"")
    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with patch.object(AudioMixer, "run_command", side_effect=fake_run):
        result = AudioMixer().execute({
            "operation": "full_mix",
            "tracks": [{"path": str(speech), "role": "speech"}],
            "output_path": str(tmp_path / "out.wav"),
        })

    assert result.success, result.error
    assert len(calls) == 1
    graph = calls[0][calls[0].index("-filter_complex") + 1]
    assert "loudnorm=I=-16" in graph
    assert "measured_I" not in graph
    assert "measured_integrated_lufs" not in result.data


@needs_ffmpeg
@pytest.mark.parametrize(
    "extra, target",
    [
        ({"loudness_preset": "youtube"}, -14.0),
        ({"loudness_preset": "broadcast"}, -23.0),
        ({"loudnorm_target": -18}, -18.0),
    ],
)
def test_two_pass_output_hits_target(tmp_path, extra, target):
    result, output = _mix(tmp_path, **extra)

    assert result.success, result.error
    measured = _measure(output)
    assert float(measured["input_i"]) == pytest.approx(target, abs=TOLERANCE_LU)
    # True-peak ceiling is -1 dBTP; allow measurement slack.
    assert float(measured["input_tp"]) <= -1.0 + 0.5

    data = result.data
    assert data["loudness_mode"] == "two_pass"
    assert data["normalization_type"] == "linear"
    assert data["loudness_on_target"] is True
    assert data["loudness_target_lufs"] == target
    assert data["true_peak_limit_dbtp"] == -1.0
    assert data["measured_integrated_lufs"] == pytest.approx(
        float(measured["input_i"]), abs=0.2
    )
    assert data["measured_true_peak_dbtp"] <= -0.5
    # The premix was far quieter than any target, proving a real correction.
    assert data["premix_integrated_lufs"] < target - 5


@needs_ffmpeg
def test_peaky_mix_is_limited_instead_of_missing_target(tmp_path):
    """Music-like crest factor: one linear gain to -14 would push true peaks
    past -1 dBTP (where loudnorm drops to its imprecise dynamic mode). The
    mix must still hit the target with peaks held under the ceiling."""
    speech = tmp_path / "speech.wav"
    hits = tmp_path / "bed.wav"
    output = tmp_path / "mix.wav"
    _tone(speech, 440, 8, -35)
    _noise(hits, 8, 0.5)
    result = AudioMixer().execute({
        "operation": "full_mix",
        "tracks": [
            {"path": str(speech), "role": "speech"},
            {"path": str(hits), "role": "sfx"},
        ],
        "loudness_preset": "youtube",
        "output_path": str(output),
    })

    assert result.success, result.error
    assert result.data["normalization_type"] == "gain_limited"
    measured = _measure(output)
    assert float(measured["input_i"]) == pytest.approx(-14.0, abs=TOLERANCE_LU)
    assert float(measured["input_tp"]) <= -1.0 + 0.5
    assert result.data["loudness_on_target"] is True


@needs_ffmpeg
def test_two_pass_respects_target_duration(tmp_path):
    result, output = _mix(tmp_path, loudness_preset="youtube", target_duration=5)
    assert result.success, result.error
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(output),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    assert float(probe.stdout.strip()) == pytest.approx(5.0, abs=0.15)
    assert result.data["measured_integrated_lufs"] == pytest.approx(-14.0, abs=TOLERANCE_LU)
