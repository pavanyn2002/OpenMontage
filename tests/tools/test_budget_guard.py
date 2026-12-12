"""Budget guard: every paid tool call is metered against the project budget.

Regression coverage for issue #723 — CostTracker existed but no production
code ever constructed it, so ``budget.mode: cap`` in config.yaml was inert.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import lib.budget_guard as budget_guard
import lib.events as events
from lib.config_model import BudgetConfig, BudgetMode
from tools.base_tool import BaseTool, ToolResult, ToolRuntime
from tools.provider_pricing import PriceQuoteRequired


class _PaidTool(BaseTool):
    name = "fake_paid_video"
    runtime = ToolRuntime.API

    def __init__(self, estimate: float = 0.40, actual: float | None = 0.40) -> None:
        self.estimate = estimate
        self.actual = actual
        self.calls = 0

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return self.estimate

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        self.calls += 1
        return ToolResult(success=True, cost_usd=self.actual)


class _QuoteOnlyTool(_PaidTool):
    name = "fake_quote_only"

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        raise PriceQuoteRequired("price depends on a live quote")


class _ExplodingTool(_PaidTool):
    name = "fake_exploding"

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        self.calls += 1
        raise RuntimeError("provider went away")


class _LocalTool(BaseTool):
    name = "fake_local_ffmpeg"
    runtime = ToolRuntime.LOCAL

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        return ToolResult(success=True, cost_usd=0.0)


class _Selector(BaseTool):
    """Routes to a provider tool, like video_selector does."""

    name = "fake_selector"
    runtime = ToolRuntime.HYBRID

    def __init__(self, provider: _PaidTool) -> None:
        self.provider = provider

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return self.provider.estimate_cost(inputs)

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        return self.provider.execute(inputs)


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    projects_root = tmp_path / "projects"
    project_dir = projects_root / "demo"
    project_dir.mkdir(parents=True)
    monkeypatch.setattr(events, "PROJECTS_DIR", projects_root)
    monkeypatch.delenv("OPENMONTAGE_BUDGET_USD", raising=False)
    monkeypatch.delenv("OPENMONTAGE_BUDGET_MODE", raising=False)
    return project_dir


def _use_budget(monkeypatch, mode: BudgetMode, total_usd: float) -> None:
    config = BudgetConfig(mode=mode, total_usd=total_usd, reserve_pct=0.0)
    monkeypatch.setattr(budget_guard, "load_budget_config", lambda: config)


def _inputs(project: Path) -> dict[str, Any]:
    return {"prompt": "x", "output_path": str(project / "assets" / "clip.mp4")}


def _log(project: Path) -> dict[str, Any]:
    return json.loads((project / "cost_log.json").read_text())


def test_cap_mode_blocks_call_that_would_exceed_budget(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=0.30)
    tool = _PaidTool(estimate=0.40)

    result = tool.execute(_inputs(project))

    assert not result.success
    assert "budget" in result.error.lower()
    assert tool.calls == 0


def test_paid_call_under_budget_runs_and_is_recorded(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)
    tool = _PaidTool(estimate=0.40, actual=0.35)

    result = tool.execute(_inputs(project))

    assert result.success
    assert tool.calls == 1
    log = _log(project)
    assert log["budget_spent_usd"] == pytest.approx(0.35)
    assert [e["status"] for e in log["entries"]] == ["completed"]


def test_spend_accumulates_across_calls_until_cap(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=1.0)
    tool = _PaidTool(estimate=0.40, actual=0.40)

    first = tool.execute(_inputs(project))
    second = tool.execute(_inputs(project))
    third = tool.execute(_inputs(project))

    assert first.success and second.success
    assert not third.success
    assert tool.calls == 2
    assert _log(project)["budget_spent_usd"] == pytest.approx(0.80)


def test_warn_mode_runs_but_flags_overrun(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.WARN, total_usd=0.10)
    tool = _PaidTool(estimate=0.40)

    result = tool.execute(_inputs(project))

    assert result.success
    entry = _log(project)["entries"][0]
    assert entry["budget_warning"] is True


def test_selector_and_provider_are_metered_once(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)
    selector = _Selector(_PaidTool(estimate=0.40, actual=0.40))

    result = selector.execute(_inputs(project))

    assert result.success
    entries = _log(project)["entries"]
    assert len(entries) == 1
    assert entries[0]["tool"] == "fake_selector"


def test_free_local_tool_writes_no_cost_log(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)

    result = _LocalTool().execute(_inputs(project))

    assert result.success
    assert not (project / "cost_log.json").exists()


def test_call_outside_any_project_is_not_metered(project, tmp_path, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=0.01)
    tool = _PaidTool(estimate=0.40)

    result = tool.execute({"output_path": str(tmp_path / "elsewhere" / "clip.mp4")})

    assert result.success
    assert tool.calls == 1


def test_failed_call_releases_its_reservation(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=1.0)
    tool = _ExplodingTool(estimate=0.40)

    with pytest.raises(RuntimeError):
        tool.execute(_inputs(project))

    log = _log(project)
    assert log["budget_reserved_usd"] == 0.0
    assert log["entries"][0]["status"] == "refunded"


def test_unpriced_call_is_blocked_once_budget_is_exhausted(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=0.40)
    _PaidTool(estimate=0.40, actual=0.40).execute(_inputs(project))
    quote_only = _QuoteOnlyTool(actual=0.20)

    result = quote_only.execute(_inputs(project))

    assert not result.success
    assert quote_only.calls == 0


def test_unpriced_call_records_actual_spend(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)
    quote_only = _QuoteOnlyTool(actual=0.20)

    result = quote_only.execute(_inputs(project))

    assert result.success
    assert _log(project)["budget_spent_usd"] == pytest.approx(0.20)


class _CachedProvider(_PaidTool):
    name = "fake_cached_provider"

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        self.calls += 1
        return ToolResult(success=True, cost_usd=0.0, from_cache=True)


class _LocalWrapper(BaseTool):
    """A local tool that calls a paid tool internally."""

    name = "fake_local_wrapper"
    runtime = ToolRuntime.LOCAL

    def __init__(self, inner: BaseTool) -> None:
        self.inner = inner

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        return self.inner.execute(inputs)


def test_cache_hit_under_a_selector_is_free(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)
    selector = _Selector(_CachedProvider(estimate=0.40))

    result = selector.execute(_inputs(project))

    assert result.success
    assert _log(project)["budget_spent_usd"] == 0.0


def test_rank_and_status_operations_are_not_metered(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=0.01)
    tool = _PaidTool(estimate=0.40)

    rank = tool.execute({**_inputs(project), "operation": "rank"})
    query = tool.execute({**_inputs(project), "task_action": "query"})

    assert rank.success and query.success
    assert not (project / "cost_log.json").exists()


def test_paid_tool_called_inside_a_local_tool_is_metered(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=0.30)
    inner = _PaidTool(estimate=0.40)

    result = _LocalWrapper(inner).execute(_inputs(project))

    assert not result.success
    assert inner.calls == 0


def test_env_override_is_not_saved_into_the_project(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)
    monkeypatch.setenv("OPENMONTAGE_BUDGET_USD", "1.00")

    _PaidTool(estimate=0.40).execute(_inputs(project))

    assert _log(project)["budget_total_usd"] == 5.0


def test_corrupt_cost_log_in_warn_mode_still_runs_the_tool(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.WARN, total_usd=5.0)
    (project / "cost_log.json").write_text("{ truncated")
    tool = _PaidTool(estimate=0.40)

    result = tool.execute(_inputs(project))

    assert result.success
    assert tool.calls == 1


def test_corrupt_cost_log_in_cap_mode_refuses_with_a_clear_error(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)
    (project / "cost_log.json").write_text("{ truncated")
    tool = _PaidTool(estimate=0.40)

    result = tool.execute(_inputs(project))

    assert not result.success
    assert "cost_log.json" in result.error
    assert tool.calls == 0


def test_ledger_failure_after_a_paid_call_keeps_the_result(project, monkeypatch):
    from tools.cost_tracker import CostTracker

    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)

    def broken_reconcile(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(CostTracker, "reconcile", broken_reconcile)
    tool = _PaidTool(estimate=0.40)

    result = tool.execute(_inputs(project))

    assert result.success
    assert "disk full" in result.data["budget_ledger_error"]


def test_stale_reservation_is_released(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=0.50)
    stale = {
        "version": "1.0",
        "budget_total_usd": 0.50,
        "entries": [{
            "id": "stale1", "tool": "fake_paid_video", "operation": "x",
            "status": "reserved", "estimated_usd": 0.40, "reserved_usd": 0.40,
            "actual_usd": 0.0, "timestamp": "2020-01-01T00:00:00+00:00",
        }],
    }
    (project / "cost_log.json").write_text(json.dumps(stale))
    tool = _PaidTool(estimate=0.40)

    result = tool.execute(_inputs(project))

    assert result.success
    statuses = [e["status"] for e in _log(project)["entries"]]
    assert statuses == ["refunded", "completed"]


def test_lock_survives_a_transient_windows_permission_error(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)
    real_open = budget_guard.os.open
    failures = {"left": 2}

    def flaky_open(path, flags, *args):
        if str(path).endswith(budget_guard.LOCK_FILENAME) and failures["left"]:
            failures["left"] -= 1
            raise PermissionError("pending delete")
        return real_open(path, flags, *args)

    monkeypatch.setattr(budget_guard.os, "open", flaky_open)
    monkeypatch.setattr(budget_guard, "LOCK_POLL_SECONDS", 0.0)

    result = _PaidTool(estimate=0.40).execute(_inputs(project))

    assert result.success


def test_cost_log_matches_its_artifact_schema(project, monkeypatch):
    import jsonschema

    from schemas.artifacts import load_schema

    _use_budget(monkeypatch, BudgetMode.WARN, total_usd=0.50)
    _PaidTool(estimate=0.40).execute(_inputs(project))
    _PaidTool(estimate=0.40).execute(_inputs(project))  # over budget: warning entry
    _QuoteOnlyTool(actual=0.10).execute(_inputs(project))  # unpriced entry

    jsonschema.validate(_log(project), load_schema("cost_log"))


def test_invalid_env_override_refuses_instead_of_spending(project, monkeypatch):
    _use_budget(monkeypatch, BudgetMode.CAP, total_usd=5.0)
    monkeypatch.setenv("OPENMONTAGE_BUDGET_USD", "five dollars")
    tool = _PaidTool(estimate=0.40)

    result = tool.execute(_inputs(project))

    assert not result.success
    assert "OPENMONTAGE_BUDGET_USD" in result.error
    assert tool.calls == 0


def test_env_overrides_budget_for_a_run(project, monkeypatch):
    monkeypatch.setattr(
        budget_guard,
        "load_budget_config",
        lambda: BudgetConfig(mode=BudgetMode.WARN, total_usd=100.0, reserve_pct=0.0),
    )
    monkeypatch.setenv("OPENMONTAGE_BUDGET_MODE", "cap")
    monkeypatch.setenv("OPENMONTAGE_BUDGET_USD", "0.30")
    tool = _PaidTool(estimate=0.40)

    result = tool.execute(_inputs(project))

    assert not result.success
    assert tool.calls == 0
