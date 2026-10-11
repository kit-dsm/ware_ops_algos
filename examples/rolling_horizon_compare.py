"""Compare unchanged SPT on a residual problem with native scheduling.

Run with ``python examples/rolling_horizon_compare.py`` from this repository.
All six jobs are real Job/ScheduledJob objects; jobs 1-4 are frozen at t=5.
"""

from __future__ import annotations

import json

from ware_ops_algos.algorithms.algorithm_interfaces import Job, ScheduledJob
from ware_ops_algos.algorithms.scheduling.constrained import (
    ConstrainedEnumerativeScheduling,
)
from ware_ops_algos.algorithms.scheduling.scheduling import SPTScheduling
from ware_ops_algos.bindings.scheduling import NativeScheduleBinding, ResidualSPTBinding
from ware_ops_algos.domain_models.datacards import DataCard
from ware_ops_algos.domain_models.resources.models import (
    Resource,
    Resources,
    ResourceType,
)
from ware_ops_algos.operational.model import (
    DecisionKey,
    ExecutionState,
    OperationalPlan,
    OperationalState,
    WorkState,
    freeze_schedule,
)


def main() -> None:
    jobs = [Job(i, duration, release, due, 1)
            for i, duration, release, due in [
                (1, 8, 0, 15), (2, 5, 0, 10), (3, 6, 0, 30),
                (4, 7, 0, 25), (5, 4, 10, 18), (6, 4, 6, 14),
            ]]
    old = [ScheduledJob(jobs[i - 1], picker, start,
                        start + jobs[i - 1].processing_time)
           for i, picker, start in [(1, 1, 0), (2, 2, 0), (3, 1, 8),
                                    (4, 2, 5), (5, 1, 14)]]
    resources = Resources(ResourceType.HUMAN, [
        Resource(id=1, tour_setup_time=0), Resource(id=2, tour_setup_time=0),
    ])
    decisions = {}
    for scheduled in old:
        job_id = scheduled.job.job_id
        decisions[DecisionKey("job_start", job_id)] = scheduled.start_time
        decisions[DecisionKey("job_picker", job_id)] = scheduled.picker_id
    state = OperationalState(
        time=5, version=1, plan_version=2, work=WorkState({}),
        execution=ExecutionState(resource_busy_until={1: 14, 2: 12}),
        plan=OperationalPlan(decisions=decisions,
                             scheduled_jobs={job.job.job_id: job for job in old}),
    )
    empty = {"type": "any", "features": {}}
    card = DataCard("rolling-horizon", "scheduling", "TotalTardiness",
                    empty, empty, empty, {"type": "human", "features": {}},
                    empty, empty)
    commitments = freeze_schedule(old, now=5, lock_start_within=7,
                                  forbid_new_start_within=7,
                                  lock_picker_within=7)

    residual_binding = ResidualSPTBinding(card)
    residual_problem = residual_binding.prepare(state, jobs, commitments)
    residual_solution = SPTScheduling(resources).solve(list(residual_problem.method_input))
    residual_plan = residual_binding.complete(state, residual_problem, residual_solution)

    native_binding = NativeScheduleBinding(card)
    native_problem = native_binding.prepare(state, jobs, commitments)
    native_solution = ConstrainedEnumerativeScheduling(
        resources, list(native_problem.previous), commitments,
    ).solve(list(native_problem.method_input))
    native_plan = native_binding.complete(state, native_problem, native_solution)

    def describe(plan):
        return {
            "total_tardiness": sum(job.tardiness for job in plan.plan.scheduled_jobs.values()),
            "jobs": [{"id": job.job.job_id, "picker": job.picker_id,
                      "start": job.start_time, "end": job.end_time}
                     for job in sorted(plan.plan.scheduled_jobs.values(),
                                       key=lambda job: job.job.job_id)],
        }

    print(json.dumps({
        "frozen_ids": [job.job.job_id for job in residual_problem.preserved],
        "residual_input_ids": [job.job_id for job in residual_problem.method_input],
        "safe_start": residual_problem.safe_start,
        "residual_spt": {**describe(residual_plan),
                         "runtime_seconds": residual_solution.execution_time},
        "native_exact": {**describe(native_plan),
                         "runtime_seconds": native_solution.execution_time,
                         "feasible_candidates": native_solution.provenance["feasible_candidates"]},
    }, indent=2))


if __name__ == "__main__":
    main()
