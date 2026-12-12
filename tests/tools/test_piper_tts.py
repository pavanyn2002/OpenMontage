"""Piper on Windows: UTF-8 stdin and explicit-model routing through selectors."""

import subprocess
from pathlib import Path

import pytest

from tools.audio.piper_tts import PiperTTS
from tools.provider_routing import filter_explicit_route


@pytest.fixture
def voices(monkeypatch, tmp_path):
    """A voice in the cwd (piper's default data dir) and one stored elsewhere."""
    work, elsewhere = tmp_path / "work", tmp_path / "voices"
    work.mkdir()
    elsewhere.mkdir()
    (work / "es_ES-davefx-medium.onnx").write_bytes(b"")
    (elsewhere / "es_ES-sharvard-medium.onnx").write_bytes(b"")
    monkeypatch.chdir(work)
    return work, elsewhere


def test_installed_voice_name_routes_to_piper(voices):
    piper = PiperTTS()

    assert filter_explicit_route({"model": "es_ES-davefx-medium"}, [piper]) == [piper]
    # Unconfirmed names fall through to the generic policy (rejected when untargeted).
    assert filter_explicit_route({"model": "not-installed"}, [piper]) == []


@pytest.mark.parametrize(
    "model",
    [
        "es_ES-davefx-medium.onnx",  # relative path, cwd
        str(Path("..") / "voices" / "es_ES-sharvard-medium.onnx"),  # relative path, elsewhere
        "ABS_CWD",
        "ABS_ELSEWHERE",
    ],
)
def test_onnx_paths_route_to_piper(voices, model):
    work, elsewhere = voices
    model = {
        "ABS_CWD": str(work / "es_ES-davefx-medium.onnx"),
        "ABS_ELSEWHERE": str(elsewhere / "es_ES-sharvard-medium.onnx"),
    }.get(model, model)
    piper = PiperTTS()

    assert filter_explicit_route({"preferred_tool": "piper_tts", "model": model}, [piper]) == [piper]
    assert filter_explicit_route({"model": model}, [piper]) == [piper]


def test_text_is_sent_as_utf8(monkeypatch, tmp_path):
    calls = {}

    def fake_run(cmd, **kwargs):
        calls.update(kwargs)
        (tmp_path / "out.wav").write_bytes(b"RIFF")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = PiperTTS()._generate({"text": "Ananké, día", "output_path": str(tmp_path / "out.wav")})

    assert result.success
    assert calls["input"] == "Ananké, día"
    assert calls["encoding"] == "utf-8"
    assert calls["env"]["PYTHONIOENCODING"] == "utf-8"


# ---------------------------------------------------------------------- #
#  Executable discovery without an activated virtualenv (#888)
# ---------------------------------------------------------------------- #

import sys

import tools.audio.piper_tts as piper_module
from tools.base_tool import ToolStatus


class _Discovery(dict):
    """Where `piper` exists; setting "venv" installs a script next to the interpreter."""

    def __init__(self, venv_bin: Path) -> None:
        super().__init__(path=None, module=False)
        self.venv_bin = venv_bin

    def __setitem__(self, key, value):
        if key == "venv":
            script = Path(value)
            script.write_bytes(b"")
            script.chmod(0o755)
            return
        super().__setitem__(key, value)


@pytest.fixture
def discovery(monkeypatch, tmp_path):
    """`piper` exists only where the test puts it; PATH lookup is faked."""
    venv_bin = tmp_path / "venv" / "Scripts"
    venv_bin.mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(venv_bin / "python.exe"))
    state = _Discovery(venv_bin)
    monkeypatch.setattr(
        piper_module.shutil, "which", lambda cmd: state["path"] if cmd == "piper" else None
    )
    monkeypatch.setattr(piper_module, "_piper_module_available", lambda: state["module"])
    return state, venv_bin


def test_piper_next_to_interpreter_is_found_without_path(discovery):
    state, venv_bin = discovery
    state["venv"] = str(venv_bin / piper_module._PIPER_SCRIPT_NAME)

    piper = PiperTTS()
    assert piper.get_status() == ToolStatus.AVAILABLE
    assert piper._piper_command() == [str(venv_bin / piper_module._PIPER_SCRIPT_NAME)]


def test_interpreter_dir_wins_over_path(discovery):
    state, venv_bin = discovery
    state["venv"] = str(venv_bin / piper_module._PIPER_SCRIPT_NAME)
    state["path"] = "/usr/local/bin/piper"

    assert PiperTTS()._piper_command() == [str(venv_bin / piper_module._PIPER_SCRIPT_NAME)]


def test_piper_on_path_still_works(discovery):
    state, _ = discovery
    state["path"] = "/usr/local/bin/piper"

    assert PiperTTS()._piper_command() == ["/usr/local/bin/piper"]


def test_importable_module_runs_through_the_interpreter(discovery):
    state, _ = discovery
    state["module"] = True

    piper = PiperTTS()
    assert piper.get_status() == ToolStatus.AVAILABLE
    assert piper._piper_command() == [sys.executable, "-m", "piper"]


def test_unavailable_when_piper_is_nowhere(discovery):
    assert PiperTTS().get_status() == ToolStatus.UNAVAILABLE


def test_generate_invokes_the_resolved_command(discovery, monkeypatch, tmp_path):
    state, venv_bin = discovery
    state["venv"] = str(venv_bin / piper_module._PIPER_SCRIPT_NAME)
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        (tmp_path / "out.wav").write_bytes(b"RIFF")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = PiperTTS()._generate({"text": "hi", "output_path": str(tmp_path / "out.wav")})

    assert result.success, result.error
    assert seen["cmd"][0] == str(venv_bin / piper_module._PIPER_SCRIPT_NAME)
    assert seen["cmd"][1:3] == ["--model", "en_US-lessac-medium"]


def test_module_check_requires_a_runnable_main(monkeypatch, tmp_path):
    import importlib.machinery

    package = tmp_path / "piper"
    package.mkdir()
    spec = importlib.machinery.ModuleSpec("piper", None, is_package=True)
    spec.submodule_search_locations = [str(package)]
    monkeypatch.setattr(piper_module.importlib.util, "find_spec", lambda name: spec)

    assert piper_module._piper_module_available() is False
    (package / "__main__.py").write_text("", encoding="utf-8")
    assert piper_module._piper_module_available() is True


# ---------------------------------------------------------------------- #
#  Pronunciation lexicon: respell what piper hears, keep the script text
# ---------------------------------------------------------------------- #


def _capture_stdin(monkeypatch, tmp_path):
    calls = {}

    def fake_run(cmd, **kwargs):
        calls.update(kwargs)
        (tmp_path / "out.wav").write_bytes(b"RIFF")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_pronunciations_change_only_the_text_piper_hears(monkeypatch, tmp_path):
    calls = _capture_stdin(monkeypatch, tmp_path)
    text = "Bach and Kurt Waldheim studied DNA."

    result = PiperTTS()._generate({
        "text": text,
        "pronunciations": {"DNA": "D N A", "Bach": "Bahk", "Waldheim": "Vald-hime"},
        "output_path": str(tmp_path / "out.wav"),
    })

    assert result.success
    assert calls["input"] == "Bahk and Kurt Vald-hime studied D N A."
    assert result.data["text_length"] == len(text)
    assert result.data["spoken_text"] == "Bahk and Kurt Vald-hime studied D N A."


def test_spell_acronyms_is_off_by_default(monkeypatch, tmp_path):
    calls = _capture_stdin(monkeypatch, tmp_path)

    result = PiperTTS()._generate({"text": "DNA at NASA.", "output_path": str(tmp_path / "out.wav")})

    assert calls["input"] == "DNA at NASA."
    assert "spoken_text" not in result.data


def test_spell_acronyms_opt_in(monkeypatch, tmp_path):
    calls = _capture_stdin(monkeypatch, tmp_path)

    PiperTTS()._generate({
        "text": "DNA at NASA.", "spell_acronyms": True, "output_path": str(tmp_path / "out.wav"),
    })

    assert calls["input"] == "D N A at NASA."


def test_invalid_pronunciations_fail_without_running_piper(monkeypatch, tmp_path):
    def fail_run(*_args, **_kwargs):
        raise AssertionError("piper must not run")

    monkeypatch.setattr(subprocess, "run", fail_run)
    monkeypatch.setattr(PiperTTS, "get_status", lambda self: ToolStatus.AVAILABLE)

    result = PiperTTS().execute({
        "text": "DNA", "pronunciations": {"DNA": 3}, "output_path": str(tmp_path / "out.wav"),
    })

    assert not result.success
    assert "pronunciations" in result.error


def test_lexicon_is_part_of_the_cache_key():
    tool = PiperTTS()
    base = {"text": "Bach", "model": "en_US-ryan-high"}

    assert "pronunciations" in tool.idempotency_key_fields
    assert "spell_acronyms" in tool.idempotency_key_fields
    plain = tool.idempotency_key(base)
    assert tool.idempotency_key({**base, "pronunciations": {"Bach": "Bahk"}}) != plain
    assert tool.idempotency_key({**base, "spell_acronyms": True}) != plain
