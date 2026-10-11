"""Decision completion boundary for delayed operational solutions.

The caller owns event scheduling and method execution. This value records the
information available when computation began; completion checks the current
physical snapshot and delegates plan validation to the problem binding.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from ware_ops_algos.algorithms.algorithm_interfaces import AlgorithmSolution

from .operational import OperationalState, PlanRevision


class LatencyMode(str, Enum):
    INSTANTANEOUS = "instantaneous"
    FIXED = "fixed"
    MEASURED = "measured"


@dataclass(frozen=True)
class DecisionLatency:
    mode: LatencyMode = LatencyMode.INSTANTANEOUS
    fixed_seconds: float = 0.0

    def duration(self, runtime: float) -> float:
        if runtime < 0 or self.fixed_seconds < 0:
            raise ValueError("Decision times must be nonnegative")
        if self.mode is LatencyMode.FIXED:
            return self.fixed_seconds
        if self.mode is LatencyMode.MEASURED:
            return runtime
        return 0.0


class RevisionBinding(Protocol):
    def propose(self, solution: AlgorithmSolution) -> PlanRevision: ...

    def validate(self, state: OperationalState,
                 revision: PlanRevision) -> OperationalState: ...


@dataclass(frozen=True)
class DecisionAttempt:
    requested_at: float
    ready_at: float
    state_version: int
    plan_version: int
    revision: PlanRevision
    method_name: str
    computation_seconds: float


def decision_attempt(snapshot: OperationalState, solution: AlgorithmSolution,
                     binding: RevisionBinding,
                     latency: DecisionLatency | None = None) -> DecisionAttempt:
    """Capture an already computed method result for later completion."""

    latency = latency or DecisionLatency()
    return DecisionAttempt(
        requested_at=snapshot.time,
        ready_at=snapshot.time + latency.duration(solution.execution_time),
        state_version=snapshot.version,
        plan_version=snapshot.plan_version,
        revision=binding.propose(solution),
        method_name=solution.algo_name,
        computation_seconds=solution.execution_time,
    )


def complete_decision(current: OperationalState, attempt: DecisionAttempt,
                      binding: RevisionBinding) -> OperationalState:
    """Adopt only after readiness and revalidation against current facts.

    A physical state change invalidates the computed input, even when the plan
    version is unchanged. The binding checks the complete resulting plan and
    its commitments. Rejected attempts leave ``current`` untouched.
    """

    if current.time < attempt.ready_at:
        raise ValueError("Decision result is not ready")
    if (current.version != attempt.state_version
            or current.plan_version != attempt.plan_version):
        raise ValueError("Decision result is stale after state or plan change")
    return binding.validate(current, attempt.revision)
