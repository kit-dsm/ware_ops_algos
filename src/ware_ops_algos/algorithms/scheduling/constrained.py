"""Exact small-instance scheduling with fixed jobs and resource calendars."""

from __future__ import annotations

from math import inf

from ware_ops_algos.algorithms.algorithm_interfaces import (
    Algorithm, Job, ScheduledJob, SchedulingSolution,
)
from ware_ops_algos.domain_models import Resources
from ware_ops_algos.domain_models.operational import Commitments, DecisionKey


def _slot(release: float, duration: float, busy: list[tuple[float, float]]) -> float:
    start = release
    for occupied_start, occupied_end in sorted(busy):
        if start + duration <= occupied_start:
            break
        if start < occupied_end:
            start = occupied_end
    return start


class ConstrainedEnumerativeScheduling(Algorithm[list[Job], SchedulingSolution]):
    """Enumerate active schedules for small jobs; minimize total tardiness.

    Processing times are the existing Job.processing_time values. Fixed jobs
    occupy the real resource calendar before any new job is placed. Every
    permutation and picker choice for the remaining jobs is considered, with
    the earliest feasible insertion for that choice.
    """

    algo_name = "ConstrainedEnumerativeScheduling"

    def __init__(self, resources: Resources,
                 previous: list[ScheduledJob] = (),
                 commitments: Commitments = Commitments()):
        super().__init__()
        self.resources = resources
        self.previous = {entry.job.job_id: entry for entry in previous}
        self.commitments = commitments
        if not resources.resources:
            raise ValueError("Scheduling needs at least one picker")

    def _run(self, jobs: list[Job]) -> SchedulingSolution:
        if len({job.job_id for job in jobs}) != len(jobs):
            raise ValueError("Job IDs must be stable and unique")
        picker_ids = [picker.id for picker in self.resources.resources]
        busy: dict[int | str, list[tuple[float, float]]] = {picker_id: [] for picker_id in picker_ids}
        old = {}
        for scheduled in self.previous.values():
            job_id = scheduled.job.job_id
            old[DecisionKey("job_start", job_id)] = scheduled.start_time
            old[DecisionKey("job_picker", job_id)] = scheduled.picker_id

        fixed = []
        remaining = []
        for job in jobs:
            start_key = DecisionKey("job_start", job.job_id)
            picker_key = DecisionKey("job_picker", job.job_id)
            if start_key in self.commitments.fixed:
                start = self.commitments.fixed[start_key]
                picker_id = self.commitments.fixed.get(picker_key)
                if picker_id is None:
                    raise ValueError(f"Fixed start for job {job.job_id} needs a fixed picker")
                if picker_id not in busy or start < job.release_time:
                    raise ValueError(f"Infeasible fixed job {job.job_id}")
                end = start + job.processing_time
                if _slot(start, job.processing_time, busy[picker_id]) != start:
                    raise ValueError(f"Fixed jobs overlap on picker {picker_id}")
                busy[picker_id].append((start, end))
                fixed.append(ScheduledJob(job, picker_id, start, end))
            else:
                remaining.append(job)

        best: list[ScheduledJob] | None = None
        best_objective = (inf, inf)
        candidates = 0

        def visit(unscheduled: list[Job], placed: list[ScheduledJob],
                  total_tardiness: float):
            nonlocal best, best_objective, candidates
            if total_tardiness > best_objective[0]:
                return
            if not unscheduled:
                complete = fixed + placed
                new = {DecisionKey("job_start", entry.job.job_id): entry.start_time
                       for entry in complete}
                new.update({DecisionKey("job_picker", entry.job.job_id): entry.picker_id
                            for entry in complete})
                try:
                    self.commitments.validate(old, new)
                except ValueError:
                    return
                candidates += 1
                objective = (total_tardiness + sum(j.tardiness for j in fixed),
                             max((j.end_time for j in complete), default=0))
                if objective < best_objective:
                    best_objective = objective
                    best = list(complete)
                    self._record_objective(objective[0])
                return

            for index, job in enumerate(unscheduled):
                start_key = DecisionKey("job_start", job.job_id)
                picker_key = DecisionKey("job_picker", job.job_id)
                required_picker = self.commitments.fixed.get(picker_key)
                choices = [required_picker] if required_picker is not None else picker_ids
                for picker_id in choices:
                    if picker_id not in busy:
                        continue
                    cutoff = self.commitments.forbidden_new_before.get("job_start")
                    releases = [max(job.release_time, cutoff or job.release_time)]
                    old_start = old.get(start_key)
                    if (cutoff is not None and old_start is not None
                            and job.release_time <= old_start < cutoff):
                        releases.append(old_start)
                    for release in sorted(set(releases)):
                        start = _slot(release, job.processing_time, busy[picker_id])
                        if cutoff is not None and start < cutoff and start != old_start:
                            continue
                        end = start + job.processing_time
                        assignment = ScheduledJob(job, picker_id, start, end)
                        busy[picker_id].append((start, end))
                        visit(unscheduled[:index] + unscheduled[index + 1:],
                              placed + [assignment], total_tardiness + assignment.tardiness)
                        busy[picker_id].pop()

        visit(remaining, [], 0.0)
        if best is None:
            raise ValueError("No schedule satisfies the commitments")
        result = SchedulingSolution(jobs=sorted(best, key=lambda j: (j.start_time, j.job.job_id)))
        result.provenance = {"feasible_candidates": candidates,
                             "total_tardiness": best_objective[0],
                             "makespan": best_objective[1]}
        return result
