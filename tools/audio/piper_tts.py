"""Piper local text-to-speech provider tool."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from lib.pronunciation import apply_pronunciations, validate_pronunciations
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


# Console-script name pip installs next to the interpreter (venv Scripts/ or bin/).
_PIPER_SCRIPT_NAME = "piper.exe" if os.name == "nt" else "piper"


def _interpreter_dir_piper() -> str | None:
    """The `piper` script installed alongside the running interpreter, if any."""
    candidate = Path(sys.executable).parent / _PIPER_SCRIPT_NAME
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def _piper_module_available() -> bool:
    """True when this interpreter can run `python -m piper`.

    Checks for the package's `__main__.py` without importing it: an
    importable `piper` package with no CLI entry point cannot generate audio.
    """
    try:
        spec = importlib.util.find_spec("piper")
    except (ImportError, ValueError):
        return False
    locations = (spec.submodule_search_locations or []) if spec else []
    return any((Path(location) / "__main__.py").is_file() for location in locations)


class PiperTTS(BaseTool):
    name = "piper_tts"
    version = "0.1.0"
    tier = ToolTier.VOICE
    capability = "tts"
    provider = "piper"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["cmd:piper"]
    install_instructions = (
        "Install Piper TTS:\n"
        "  pip install piper-tts\n"
        "Or download from https://github.com/rhasspy/piper/releases\n"
        "Then download a voice model:\n"
        "  python -m piper.download_voices --download-dir ~/.piper/models en_US-lessac-medium"
    )
    agent_skills = ["text-to-speech"]

    capabilities = [
        "text_to_speech",
        "offline_generation",
    ]
    supports = {
        "voice_cloning": False,
        "multilingual": False,
        "offline": True,
        "native_audio": True,
    }
    best_for = [
        "offline narration fallback",
        "privacy-sensitive local-only workflows",
    ]
    not_good_for = [
        "best-in-class expressive voice quality",
        "voice clone matching",
    ]

    input_schema = {
        "type": "object",
        "required": ["text"],
        "properties": {
            "text": {"type": "string"},
            "model": {
                "type": "string",
                "default": "en_US-lessac-medium",
            },
            "speaker_id": {
                "type": "integer",
                "default": 0,
            },
            "length_scale": {
                "type": "number",
                "default": 1.0,
            },
            "sentence_silence": {
                "type": "number",
                "default": 0.3,
            },
            "output_path": {"type": "string"},
            "pronunciations": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": (
                    "Word -> respelling applied whole-word to the text piper hears only, "
                    'e.g. {"Bach": "Bahk", "Waldheim": "Vald-hime", "DNA": "D N A"}. '
                    "Capitalised keys match case-sensitively; lowercase keys match any case."
                ),
            },
            "spell_acronyms": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Letter-spell all-caps tokens of 2-4 letters (DNA -> D N A), except "
                    "NASA, NATO, UNESCO and similar words and Roman numerals."
                ),
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2, ram_mb=512, vram_mb=0, disk_mb=200, network_required=False
    )
    retry_policy = RetryPolicy(max_retries=1, retryable_errors=[])
    idempotency_key_fields = [
        "text", "model", "speaker_id", "length_scale", "pronunciations", "spell_acronyms",
    ]
    side_effects = ["writes audio file to output_path"]
    user_visible_verification = ["Listen to generated audio for intelligibility"]

    def vouches_for_model(self, model: str) -> bool:
        """True when `piper --model <model>` (as _generate invokes it) finds a voice.

        Mirrors piper's own lookup: an existing file path (absolute or relative),
        else `<name>.onnx` in the cwd or the configured home voice directory.
        False means "can't confirm", not "unsupported":
        provider_routing then applies its generic free-form-model policy.
        """
        return Path(model).is_file() or any(
            (directory / f"{model}.onnx").is_file()
            for directory in (Path.cwd(), self._voice_data_dir())
        )

    @staticmethod
    def _voice_data_dir() -> Path:
        return Path.home() / ".piper" / "models"

    @staticmethod
    def _piper_command() -> list[str] | None:
        """How to launch piper, or None when it is not installed.

        `pip install piper-tts` puts the `piper` script next to the venv's
        interpreter, which is on PATH only when the venv is activated. Agents
        often run `.venv/bin/python` directly, so look there first, then on
        PATH, then fall back to `python -m piper` for an importable package.
        """
        exe = _interpreter_dir_piper() or shutil.which("piper")
        if exe:
            return [exe]
        if _piper_module_available():
            return [sys.executable, "-m", "piper"]
        return None

    def get_status(self) -> ToolStatus:
        if self._piper_command():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        if self.get_status() != ToolStatus.AVAILABLE:
            return ToolResult(success=False, error="Piper TTS not available. " + self.install_instructions)

        try:
            validate_pronunciations(inputs.get("pronunciations"))
        except ValueError as exc:
            return ToolResult(success=False, error=str(exc))

        start = time.time()
        try:
            result = self._generate(inputs)
        except Exception as exc:
            return ToolResult(success=False, error=f"Local TTS generation failed: {exc}")

        result.duration_seconds = round(time.time() - start, 2)
        return result

    def _generate(self, inputs: dict[str, Any]) -> ToolResult:
        output_path = Path(inputs.get("output_path", "tts_output.wav"))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Respell for the engine only; the script text stays the original.
        spoken_text = apply_pronunciations(
            inputs["text"],
            inputs.get("pronunciations"),
            spell_acronyms=bool(inputs.get("spell_acronyms", False)),
        )

        proc = subprocess.run(
            [
                *(self._piper_command() or ["piper"]),
                "--model", inputs.get("model", "en_US-lessac-medium"),
                "--data-dir", str(self._voice_data_dir()),
                "--speaker", str(inputs.get("speaker_id", 0)),
                "--length-scale", str(inputs.get("length_scale", 1.0)),
                "--sentence-silence", str(inputs.get("sentence_silence", 0.3)),
                "--output_file", str(output_path),
            ],
            input=spoken_text,
            capture_output=True,
            text=True,
            # Both sides UTF-8: the Windows default (cp1252) turns accented text
            # into input piper can't decode, which yields an empty WAV.
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=300,
        )

        if proc.returncode != 0:
            return ToolResult(success=False, error=f"Piper failed (exit {proc.returncode}): {proc.stderr}")
        if not output_path.exists():
            return ToolResult(success=False, error=f"Piper output file missing: {output_path}")

        data: dict[str, Any] = {
            "provider": self.provider,
            "model": inputs.get("model", "en_US-lessac-medium"),
            "speaker_id": inputs.get("speaker_id", 0),
            "text_length": len(inputs["text"]),
            "output": str(output_path),
            "format": "wav",
        }
        if spoken_text != inputs["text"]:
            data["spoken_text"] = spoken_text
        return ToolResult(
            success=True,
            data=data,
            artifacts=[str(output_path)],
            model=inputs.get("model", "en_US-lessac-medium"),
        )
