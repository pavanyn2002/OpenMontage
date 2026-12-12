"""Blocking, mechanically checkable stage gates.

A gate is a pure function ``gate(artifacts, context=None) -> list[str]`` that
returns human-readable violations (empty list = pass). ``artifacts`` is the
same dict ``write_checkpoint`` receives for the stage; ``context`` carries
inputs from earlier stages and is built per pipeline by a context builder from
the prior stages' artifacts. A gate skips any check whose context input is
absent rather than failing it.

``lib.checkpoint.write_checkpoint`` calls :func:`enforce_stage_gate` for every
``status="completed"`` write and refuses to persist the checkpoint when the
gate reports violations.

To gate another pipeline, add its ``{stage: gate}`` map to ``STAGE_GATES`` and,
if its gates need prior-stage inputs, a builder to ``CONTEXT_BUILDERS``.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from lib.checkpoint import CheckpointValidationError
from lib.gates import researched_documentary

GateFn = Callable[[Mapping[str, Any], Optional[Mapping[str, Any]]], list[str]]
ContextBuilder = Callable[[Mapping[str, Any]], dict[str, Any]]

STAGE_GATES: dict[str, dict[str, GateFn]] = {
    "researched-documentary": researched_documentary.GATES,
}

CONTEXT_BUILDERS: dict[str, ContextBuilder] = {
    "researched-documentary": researched_documentary.build_context,
}


class GateViolationError(CheckpointValidationError):
    """A completed checkpoint failed its stage's blocking quality gate."""

    def __init__(self, pipeline_type: str, stage: str, violations: list[str]) -> None:
        self.pipeline_type = pipeline_type
        self.stage = stage
        self.violations = list(violations)
        listing = "\n".join(f"  - {v}" for v in self.violations)
        super().__init__(
            f"QUALITY GATE VIOLATION: {pipeline_type!r} stage {stage!r} cannot be "
            f"completed ({len(self.violations)} problem(s)); the checkpoint was not "
            f"written. Fix the artifacts and write the checkpoint again:\n{listing}"
        )


def get_stage_gate(pipeline_type: Optional[str], stage: str) -> Optional[GateFn]:
    """Return the registered gate for a pipeline stage, or None."""
    return STAGE_GATES.get(pipeline_type or "", {}).get(stage)


def run_stage_gate(
    pipeline_type: Optional[str],
    stage: str,
    artifacts: Mapping[str, Any],
    context: Optional[Mapping[str, Any]] = None,
) -> list[str]:
    """Run a stage's gate; unregistered pipelines/stages have no violations."""
    gate = get_stage_gate(pipeline_type, stage)
    if gate is None:
        return []
    return gate(artifacts, context)


def build_gate_context(
    pipeline_type: Optional[str], prior_artifacts: Mapping[str, Any]
) -> dict[str, Any]:
    """Derive a gate context from earlier stages' artifacts (name -> data)."""
    builder = CONTEXT_BUILDERS.get(pipeline_type or "")
    return builder(prior_artifacts) if builder else {}


def enforce_stage_gate(
    pipeline_type: Optional[str],
    stage: str,
    artifacts: Mapping[str, Any],
    prior_artifacts: Optional[Mapping[str, Any]] = None,
) -> None:
    """Raise :class:`GateViolationError` when the stage's gate fails."""
    if get_stage_gate(pipeline_type, stage) is None:
        return
    context = build_gate_context(pipeline_type, prior_artifacts or {})
    violations = run_stage_gate(pipeline_type, stage, artifacts, context)
    if violations:
        raise GateViolationError(str(pipeline_type), stage, violations)


__all__ = [
    "CONTEXT_BUILDERS",
    "STAGE_GATES",
    "GateFn",
    "GateViolationError",
    "build_gate_context",
    "enforce_stage_gate",
    "get_stage_gate",
    "run_stage_gate",
]
