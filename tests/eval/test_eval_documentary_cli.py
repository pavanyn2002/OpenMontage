"""Tests for scripts/eval_documentary.py (scorecard CLI)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_documentary.py"


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("eval_documentary", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "demo"
    project.mkdir()
    checkpoint = {
        "stage": "fact_check",
        "timestamp": "2026-01-01T00:00:00Z",
        "artifacts": {
            "fact_check_report": {
                "claims": [
                    {"id": "1", "verdict": "supported"},
                    {"id": "2", "verdict": "removed"},
                ]
            }
        },
    }
    (project / "checkpoint_fact_check.json").write_text(json.dumps(checkpoint), encoding="utf-8")
    return project


def test_prints_scorecard_and_writes_json(cli, tmp_path: Path, capsys) -> None:
    out = tmp_path / "score.json"

    code = cli.main([str(_project(tmp_path)), "--json", str(out)])

    printed = capsys.readouterr().out
    assert code == 0
    assert "fact_check_pass_rate" in printed
    assert "0.50" in printed
    assert "overall" in printed.lower()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["metrics"]["fact_check_pass_rate"] == 0.5


def test_compare_prints_deltas(cli, tmp_path: Path, capsys) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"overall": 6.0, "metrics": {"cost_usd": 2.0}}), encoding="utf-8")
    b.write_text(json.dumps({"overall": 7.5, "metrics": {"cost_usd": 1.5}}), encoding="utf-8")

    code = cli.main(["--compare", str(a), str(b)])

    printed = capsys.readouterr().out
    assert code == 0
    assert "+1.50" in printed
    assert "-0.50" in printed


def test_missing_project_returns_error(cli, tmp_path: Path, capsys) -> None:
    code = cli.main([str(tmp_path / "missing")])

    assert code == 2
    assert "not a directory" in capsys.readouterr().err


def test_requires_project_or_compare(cli) -> None:
    with pytest.raises(SystemExit):
        cli.main([])
