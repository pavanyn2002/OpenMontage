"""OpenAI TTS model selection and the 2027-01-06 speech-model shutdown (#984).

OpenAI shuts down tts-1, tts-1-hd and gpt-4o-mini-tts on 2027-01-06. Its
named replacement (gpt-realtime-2.1-mini) is not served on /v1/audio/speech,
so the default stays but is overridable via OPENAI_TTS_MODEL and the tool
warns while a deprecated model is in use.
"""

from __future__ import annotations

import sys
import types

import pytest

import tools.analysis.audio_probe as audio_probe
from tools.audio.openai_tts import OpenAITTS


@pytest.fixture
def speech_api(monkeypatch):
    calls: list[dict] = []
    state = {"error": None}

    class _Streaming:
        def __init__(self, kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            if state["error"]:
                raise state["error"]
            calls.append(self.kwargs)
            return types.SimpleNamespace(stream_to_file=lambda path: path.write_bytes(b"mp3"))

        def __exit__(self, *exc):
            return False

    class _OpenAI:
        def __init__(self, *args, **kwargs):
            create = lambda **kw: _Streaming(kw)  # noqa: E731
            streaming = types.SimpleNamespace(create=create)
            speech = types.SimpleNamespace(with_streaming_response=streaming)
            self.audio = types.SimpleNamespace(speech=speech)

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = _OpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(audio_probe, "probe_duration", lambda path: 1.0)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_TTS_MODEL", raising=False)
    return calls, state


def _speak(tmp_path, **inputs):
    return OpenAITTS().execute({"text": "hello", "output_path": str(tmp_path / "o.mp3"), **inputs})


def test_env_var_overrides_the_default_model(speech_api, tmp_path, monkeypatch):
    calls, _ = speech_api
    monkeypatch.setenv("OPENAI_TTS_MODEL", "my-speech-model")

    result = _speak(tmp_path)

    assert result.success, result.error
    assert calls[0]["model"] == "my-speech-model"
    assert result.data["model"] == "my-speech-model"
    assert "warnings" not in result.data


def test_explicit_model_beats_the_env_var(speech_api, tmp_path, monkeypatch):
    calls, _ = speech_api
    monkeypatch.setenv("OPENAI_TTS_MODEL", "my-speech-model")

    assert _speak(tmp_path, model="tts-1-hd").success
    assert calls[0]["model"] == "tts-1-hd"


@pytest.mark.parametrize("model", [None, "tts-1", "tts-1-hd", "gpt-4o-mini-tts-2025-12-15"])
def test_deprecated_models_carry_a_shutdown_warning(speech_api, tmp_path, model):
    calls, _ = speech_api

    result = _speak(tmp_path, **({"model": model} if model else {}))

    assert result.success, result.error
    assert calls[0]["model"] == (model or "gpt-4o-mini-tts")
    (warning,) = result.data["warnings"]
    assert "2027-01-06" in warning
    assert "OPENAI_TTS_MODEL" in warning


def test_api_failure_on_a_deprecated_model_explains_the_shutdown(speech_api, tmp_path):
    _, state = speech_api
    state["error"] = RuntimeError("404 model_not_found")

    result = _speak(tmp_path)

    assert not result.success
    assert "404 model_not_found" in result.error
    assert "2027-01-06" in result.error


def test_instructions_are_rejected_only_for_the_tts_1_family(speech_api, tmp_path, monkeypatch):
    calls, _ = speech_api

    rejected = _speak(tmp_path, model="tts-1", instructions="calm")
    assert not rejected.success
    assert "instructions" in rejected.error

    assert _speak(tmp_path, instructions="calm").success
    assert calls[-1]["instructions"] == "calm"

    monkeypatch.setenv("OPENAI_TTS_MODEL", "my-speech-model")
    assert _speak(tmp_path, instructions="calm").success
    assert calls[-1] == {**calls[-1], "model": "my-speech-model", "instructions": "calm"}
