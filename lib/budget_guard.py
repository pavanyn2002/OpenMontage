"""Budget guard: meter every paid tool call against its project's budget.

``BaseTool.__init_subclass__`` wraps each concrete ``execute()`` with
:func:`budget_execute`. A call is metered when the tool can spend money (API or
hybrid runtime) and the call can be attributed to a project under
``projects/``. Metered calls go through the project's ``cost_log.json``:

    estimate -> reserve -> run -> reconcile (or refund if the call raises)

``budget.mode`` decides what an overrun does:

- ``observe``: record only.
- ``warn``: record and flag the entry with ``budget_warning``.
- ``cap``: refuse the call before any money is spent.

A project's total is the ``budget.total_usd`` it was created with (stored in
its cost log). ``OPENMONTAGE_BUDGET_USD`` and ``OPENMONTAGE_BUDGET_MODE``
override total and mode for the current process only; the override is never
written into the log.

Approval prompts (single-action threshold, first use of a paid tool) stay with
the agent's checkpoint protocol; the guard only enforces money.

Only the outermost metered call is metered: a selector delegating to a provider
is one purchase. Status, rank, and dry-run calls spend nothing and are not
metered; cache hits are free. Calls whose price needs a live quote run unpriced,
are recorded at their reported cost, and are refused in cap mode once the
budget is used up.

The ledger never loses a result: if the cost log cannot be updated after a
paid call, the tool's result is returned with ``budget_ledger_error`` set. A
cost log that cannot be read refuses paid calls in cap mode (fail closed) and
runs them unmetered otherwise.
"""

from __future__ import annotations

import functools
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from lib.config_model import BudgetConfig, BudgetMode, OpenMontageConfig

ENV_BUDGET_USD = "OPENMONTAGE_BUDGET_USD"
ENV_BUDGET_MODE = "OPENMONTAGE_BUDGET_MODE"
COST_LOG_FILENAME = "cost_log.json"
LOCK_FILENAME = ".cost_log.lock"
LOCK_TIMEOUT_SECONDS = 30.0
LOCK_POLL_SECONDS = 0.05
RESERVATION_MAX_AGE_SECONDS = 6 * 60 * 60
METERED_RUNTIMES = frozenset({"api", "hybrid"})
# Input values that mark a call as non-spending (provider ranking, job status).
NON_SPENDING_ACTIONS = frozenset({"rank", "query", "status", "cancel", "list"})
_ACTION_KEYS = ("operation", "task_action", "action")

_METERING = threading.local()
_THREAD_LOCK = threading.Lock()


class BudgetConfigError(ValueError):
    """Raised when a budget override cannot be parsed."""


class LedgerError(RuntimeError):
    """Raised when the project's cost log cannot be read or written."""


def load_budget_config() -> BudgetConfig:
    """Budget section of config.yaml (defaults when the file is absent)."""
    return OpenMontageConfig.load().budget


def budget_execute(fn: Callable) -> Callable:
    """Wrap a tool's execute() so paid calls are metered against the budget."""
    if getattr(fn, "_budget_metered", False):
        return fn

    @functools.wraps(fn)
    def wrapper(self, inputs: Any, *args: Any, **kwargs: Any):
        if getattr(_METERING, "active", False):
            return fn(self, inputs, *args, **kwargs)
        project_dir = _metered_project(self, inputs)
        if project_dir is None:
            return fn(self, inputs, *args, **kwargs)
        _METERING.active = True
        try:
            return _run_metered(self, fn, project_dir, inputs, args, kwargs)
        finally:
            _METERING.active = False

    wrapper._budget_metered = True  # type: ignore[attr-defined]
    return wrapper


def _metered_project(tool: Any, inputs: Any) -> Optional[Path]:
    """Project dir to meter this call against, or None to run unmetered."""
    if not isinstance(inputs, dict) or inputs.get("dry_run"):
        return None
    if any(str(inputs.get(key, "")).lower() in NON_SPENDING_ACTIONS for key in _ACTION_KEYS):
        return None
    runtime = getattr(getattr(tool, "runtime", None), "value", None)
    if runtime not in METERED_RUNTIMES:
        return None
    from lib.events import infer_project_dir

    project_dir = infer_project_dir(inputs)
    if project_dir is None or not Path(project_dir).is_dir():
        return None
    return Path(project_dir)


@dataclass(frozen=True)
class _MeteredCall:
    """One metered execute() call and the budget it runs under."""

    tool: Any
    fn: Callable
    project_dir: Path
    inputs: dict
    args: tuple
    kwargs: dict
    mode: BudgetMode
    total_override: Optional[float]

    def run(self) -> Any:
        return self.fn(self.tool, self.inputs, *self.args, **self.kwargs)

    def tracker(self):
        """Fresh tracker over the project's cost log (callers hold the lock)."""
        return _open_tracker(self.project_dir, self.mode, self.total_override)

    @property
    def log_path(self) -> Path:
        return self.project_dir / COST_LOG_FILENAME


def _run_metered(tool, fn, project_dir: Path, inputs: dict, args, kwargs):
    try:
        mode, total_override = _budget_overrides()
    except BudgetConfigError as exc:
        return _refusal(str(exc))

    call = _MeteredCall(tool, fn, project_dir, inputs, args, kwargs, mode, total_override)
    estimate = _estimate(tool, inputs)
    try:
        if estimate is None:
            return _run_unpriced(call, needs_quote=True)
        if estimate <= 0:
            return _run_unpriced(call, needs_quote=False)
        return _run_priced(call, estimate)
    except LedgerError as exc:
        # Raised only before any money is spent (pre-call ledger access).
        if mode == BudgetMode.CAP:
            return _refusal(f"Cannot enforce the budget cap: {exc}.")
        return call.run()


def _run_priced(call: _MeteredCall, estimate: float):
    from tools.cost_tracker import BudgetExceededError

    with _ledger(call, "reserve budget in"):
        tracker = call.tracker()
        entry_id = tracker.estimate(call.tool.name, _operation(call.inputs), estimate)
        try:
            tracker.reserve(entry_id)
        except BudgetExceededError as exc:
            tracker.annotate(entry_id, f"blocked by budget cap: {exc}")
            return _refusal(f"Budget cap reached for {call.tool.name}: {exc}.")

    try:
        result = call.run()
    except BaseException:
        _settle(call, lambda t: t.refund(entry_id))
        raise

    succeeded = bool(getattr(result, "success", False))
    actual = _actual_cost(result, estimate)
    _settle(call, lambda t: t.reconcile(entry_id, actual, success=succeeded), result)
    return result


def _run_unpriced(call: _MeteredCall, *, needs_quote: bool):
    if needs_quote and call.mode == BudgetMode.CAP:
        with _ledger(call, "check the budget in"):
            tracker = call.tracker()
            if tracker.usable_budget_usd <= 0:
                return _refusal(
                    f"Budget cap reached: {call.tool.name} has no price estimate and "
                    f"the project budget of ${tracker.effective_budget_usd:.2f} is used up."
                )

    result = call.run()
    actual = _reported_cost(result)
    if actual > 0:
        name, operation = call.tool.name, _operation(call.inputs)
        _settle(call, lambda t: t.record_actual(name, operation, actual), result)
    return result


@contextmanager
def _ledger(call: _MeteredCall, action: str) -> Iterator[None]:
    """Lock the project's cost log; turn read/write failures into LedgerError."""
    try:
        with _project_lock(call.project_dir):
            yield
    except (OSError, ValueError, KeyError, TimeoutError) as exc:
        raise LedgerError(f"could not {action} {call.log_path} ({exc})") from exc


def _settle(call: _MeteredCall, update: Callable[[Any], Any], result: Any = None) -> None:
    """Apply a post-call ledger update. Never raises: the call already happened."""
    try:
        with _project_lock(call.project_dir):
            update(call.tracker())
    except Exception as exc:  # the money is spent; keep the result
        data = getattr(result, "data", None)
        if isinstance(data, dict):
            data["budget_ledger_error"] = (
                f"Spend for {call.tool.name} was not recorded in {call.log_path}: {exc}"
            )


def _budget_overrides() -> tuple[BudgetMode, Optional[float]]:
    """Effective mode and total override: env wins over config.yaml."""
    config = load_budget_config()
    mode = config.mode
    raw_mode = os.environ.get(ENV_BUDGET_MODE, "").strip().lower()
    if raw_mode:
        try:
            mode = BudgetMode(raw_mode)
        except ValueError as exc:
            raise BudgetConfigError(
                f"{ENV_BUDGET_MODE}={raw_mode!r} is not one of observe, warn, cap."
            ) from exc

    raw_total = os.environ.get(ENV_BUDGET_USD, "").strip()
    if not raw_total:
        return mode, None
    try:
        total = float(raw_total)
    except ValueError as exc:
        raise BudgetConfigError(f"{ENV_BUDGET_USD}={raw_total!r} is not a number.") from exc
    if total < 0:
        raise BudgetConfigError(f"{ENV_BUDGET_USD} must not be negative.")
    return mode, total


def _open_tracker(project_dir: Path, mode: BudgetMode, total_override: Optional[float]):
    """Fresh tracker over the project's cost log (callers hold the lock)."""
    from tools.cost_tracker import CostTracker

    config = load_budget_config()
    tracker = CostTracker(
        budget_total_usd=config.total_usd,
        reserve_pct=config.reserve_pct,
        single_action_approval_usd=float("inf"),
        require_approval_for_new_paid_tool=False,
        mode=mode,
        cost_log_path=project_dir / COST_LOG_FILENAME,
    )
    tracker.budget_override_usd = total_override
    tracker.expire_reservations(RESERVATION_MAX_AGE_SECONDS)
    return tracker


def _estimate(tool: Any, inputs: dict) -> Optional[float]:
    """Tool's estimate in USD, or None when it needs a live quote or fails."""
    try:
        value = tool.estimate_cost(inputs)
    except Exception:
        return None
    if not isinstance(value, (int, float)):
        return None
    return float(value)


def _reported_cost(result: Any) -> float:
    if getattr(result, "from_cache", False):
        return 0.0
    cost = getattr(result, "cost_usd", None)
    return float(cost) if isinstance(cost, (int, float)) and cost > 0 else 0.0


def _actual_cost(result: Any, estimate: float) -> float:
    """Reported cost; a fresh successful paid call that reports $0 cost its estimate."""
    if getattr(result, "from_cache", False):
        return 0.0
    reported = _reported_cost(result)
    if reported > 0:
        return reported
    return estimate if getattr(result, "success", False) else 0.0


def _operation(inputs: dict) -> str:
    for key in ("operation", "scene_id", "output_path"):
        value = inputs.get(key)
        if value:
            return str(value)
    return "execute"


def _refusal(message: str):
    from tools.base_tool import ToolResult

    hint = (
        f" To continue, set {ENV_BUDGET_USD} for this run, or raise budget_total_usd "
        "in the project's cost_log.json (config.yaml budget.total_usd only applies "
        "to new projects)."
    )
    return ToolResult(success=False, error=message + hint, cost_usd=0.0)


@contextmanager
def _project_lock(project_dir: Path) -> Iterator[None]:
    """Serialize cost-log updates across threads and processes."""
    lock_path = project_dir / LOCK_FILENAME
    with _THREAD_LOCK:
        _acquire_file_lock(lock_path)
        try:
            yield
        finally:
            _release_file_lock(lock_path)


def _acquire_file_lock(lock_path: Path) -> None:
    """Create the lock file exclusively; take over a lock older than the timeout.

    PermissionError is retried like FileExistsError: on Windows a lock file
    that another process just deleted can sit in "delete pending" while an
    antivirus or indexer still holds a handle.
    """
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return
        except (FileExistsError, PermissionError):
            if time.monotonic() >= deadline:
                # A crashed process left the lock behind; take it over.
                _release_file_lock(lock_path)
                deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
                continue
            time.sleep(LOCK_POLL_SECONDS)


def _release_file_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except (FileNotFoundError, PermissionError):
        pass
