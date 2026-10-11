"""Conservative residual scheduling for the unchanged SPT algorithm."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ware_ops_algos.algorithms.algorithm_interfaces import (
    Job,
    ScheduledJob,
    SchedulingSolution,
)
from ware_ops_algos.domain_models.datacards import DataCard, datacard_for_decision
from ware_ops_algos.operational.model import (
    Commitments,
    DecisionKey,
    OperationalState,
    PlanRevision,
    adopt_revision,
)


@dataclass(frozen=True)
class PreparedSchedule:
    """SPT-compatible residual input and the old schedule it must preserve."""

    method_input: tuple[Job, ...]
    preserved: tuple[ScheduledJob, ...]
    safe_start: float
    data_card: DataCard
    required_capabilities: dict[str, object]
    base_plan_version: int
    commitments: Commitments


@dataclass(frozen=True)
class PreparedNativeSchedule:
    """Full input for a scheduler that handles fixed calendars directly."""

    method_input: tuple[Job, ...]
    previous: tuple[ScheduledJob, ...]
    data_card: DataCard
    required_capabilities: dict[str, object]
    base_plan_version: int
    commitments: Commitments


class ResidualSPTBinding:
    """Freeze full jobs, then schedule the remainder beyond all reservations.

    This intentionally trades available gaps for a simple sound reduction.
    Picker-only fixed decisions and value commitments require a richer
    transformation, so preparation rejects them instead of silently ignoring
    them. The SPT algorithm itself receives ordinary ``list[Job]`` input.
    """

    problem_class = "scheduling"

    def __init__(self, base_card: DataCard):
        self.base_card = base_card

    def prepare(self, state: OperationalState, jobs: list[Job],
                commitments: Commitments) -> PreparedSchedule:
        if len({job.job_id for job in jobs}) != len(jobs):
            raise ValueError("Residual jobs must have unique stable IDs")
        supported_kinds = {"job_start", "job_picker"}
        if any(kind in supported_kinds for kind, _ in
               commitments.committed_values | commitments.forbidden_new_values):
            raise ValueError("Value commitments need a richer scheduling binding")

        previous = state.plan.scheduled_jobs
        fixed_ids = {key.subject for key in commitments.fixed
                     if key.kind == "job_start"}
        for key in commitments.fixed:
            if key.kind not in supported_kinds:
                continue
            if key.subject not in previous:
                raise ValueError(f"Fixed job {key.subject} has no adopted schedule")
            if key.kind == "job_picker" and key.subject not in fixed_ids:
                raise ValueError("Picker-only freeze cannot be reduced to ordinary SPT")
        for job_id in fixed_ids:
            scheduled = previous[job_id]
            if (commitments.fixed[DecisionKey("job_start", job_id)] != scheduled.start_time
                    or commitments.fixed.get(DecisionKey("job_picker", job_id))
                    != scheduled.picker_id):
                raise ValueError(f"Fixed job {job_id} disagrees with adopted schedule")

        requested_ids = {job.job_id for job in jobs}
        preserved = tuple(scheduled for job_id, scheduled in previous.items()
                          if job_id in fixed_ids or job_id not in requested_ids)
        busy_until = max(state.execution.resource_busy_until.values(), default=state.time)
        safe_start = max(
            state.time,
            busy_until,
            (max((scheduled.end_time for scheduled in preserved), default=state.time)),
            commitments.forbidden_new_before.get("job_start", state.time),
        )
        residual = tuple(replace(job, release_time=max(job.release_time, safe_start))
                         for job in jobs if job.job_id not in fixed_ids)
        card = datacard_for_decision(self.base_card, state, commitments)
        features = dict(card.operational["features"])
        features["has_frozen_schedule"] = False
        features["residual_safe_start"] = safe_start
        card = replace(card, problem_class=self.problem_class,
                       operational={"type": "residual", "features": features})
        return PreparedSchedule(residual, preserved, safe_start, card, {},
                                state.plan_version, commitments)

    def propose(self, prepared: PreparedSchedule,
                solution: SchedulingSolution) -> PlanRevision:
        expected_ids = {job.job_id for job in prepared.method_input}
        by_id = {scheduled.job.job_id: scheduled for scheduled in solution.jobs}
        if len(by_id) != len(solution.jobs) or set(by_id) != expected_ids:
            raise ValueError("Residual solution must schedule each revisable job once")
        updates = {}
        for job_id, scheduled in by_id.items():
            updates[DecisionKey("job_start", job_id)] = scheduled.start_time
            updates[DecisionKey("job_picker", job_id)] = scheduled.picker_id
        return PlanRevision(prepared.base_plan_version, updates,
                            scheduled_jobs=by_id)

    def validate(self, state: OperationalState, revision: PlanRevision,
                 commitments: Commitments) -> OperationalState:
        return adopt_revision(state, revision, commitments)

    def complete(self, state: OperationalState, prepared: PreparedSchedule,
                 solution: SchedulingSolution) -> OperationalState:
        return self.validate(state, self.propose(prepared, solution),
                             prepared.commitments)


class NativeScheduleBinding:
    """Interpret complete solutions from a natively constrained scheduler."""

    problem_class = "scheduling"

    def __init__(self, base_card: DataCard):
        self.base_card = base_card

    def prepare(self, state: OperationalState, jobs: list[Job],
                commitments: Commitments) -> PreparedNativeSchedule:
        if len({job.job_id for job in jobs}) != len(jobs):
            raise ValueError("Native scheduling jobs must have unique stable IDs")
        card = replace(datacard_for_decision(self.base_card, state, commitments),
                       problem_class=self.problem_class)
        required = ({"frozen_schedule": True, "commitment_handling": "native"}
                    if commitments.fixed else {})
        return PreparedNativeSchedule(
            tuple(jobs), tuple(state.plan.scheduled_jobs.values()), card,
            required, state.plan_version, commitments,
        )

    def propose(self, prepared: PreparedNativeSchedule,
                solution: SchedulingSolution) -> PlanRevision:
        expected_ids = {job.job_id for job in prepared.method_input}
        by_id = {entry.job.job_id: entry for entry in solution.jobs}
        if len(by_id) != len(solution.jobs) or set(by_id) != expected_ids:
            raise ValueError("Native solution must schedule every requested job once")
        updates = {}
        for job_id, scheduled in by_id.items():
            updates[DecisionKey("job_start", job_id)] = scheduled.start_time
            updates[DecisionKey("job_picker", job_id)] = scheduled.picker_id
        return PlanRevision(prepared.base_plan_version, updates,
                            scheduled_jobs=by_id)

    def complete(self, state: OperationalState, prepared: PreparedNativeSchedule,
                 solution: SchedulingSolution) -> OperationalState:
        return adopt_revision(state, self.propose(prepared, solution),
                              prepared.commitments)
