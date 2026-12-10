from dataclasses import replace
from abc import abstractmethod
from typing import Callable

from ware_ops_algos.algorithms import Algorithm
from ware_ops_algos.algorithms.algorithm_interfaces import (
    Route,
    SchedulingSolution,
    Job,
    ScheduledJob,
)
from ware_ops_algos.domain_models import Resource, Resources


def _picked_units(route: Route) -> int:
    """Units picked on a route: the batch's pick quantities, else one per visited pick."""
    if route.batch is not None:
        return sum(position.in_store for position in route.batch.pick_positions)
    return len(route.item_sequence)


def _processing_time(route: Route, picker: Resource) -> float:
    """Travel and pick time of ``picker`` on ``route``, without the tour setup."""
    if picker.speed is None or picker.speed <= 0:
        raise ValueError(f"Resource {picker.id} needs a positive 'speed'.")
    if picker.time_per_pick is None:
        raise ValueError(f"Resource {picker.id} needs 'time_per_pick'.")
    return route.distance / picker.speed + picker.time_per_pick * _picked_units(route)


def build_jobs(
    routes: list[Route],
    resources: Resources,
    release_time: float | None = None,
) -> list[Job]:
    """Jobs carry the first picker's processing time, which priority rules
    such as SPT compare; the assignment recomputes it for the picker chosen."""
    ref_picker = resources.resources[0]
    return [
        Job(
            job_id=i,
            route=route,
            processing_time=_processing_time(route, ref_picker),
            release_time=route.arrival_time if release_time is None else release_time,
            due_date=route.earliest_due_date,
            n_picks=len(route.item_sequence)
        )
        for i, route in enumerate(routes)
    ]


def earliest_completion_assignment(
    ordered_jobs: list[Job],
    resources: Resources,
) -> list[ScheduledJob]:
    """Give each job, in the given order, to the picker that would finish it first.

    A job's duration depends on the picker (speed, time per pick, tour setup),
    so heterogeneous pickers are compared by completion time. Ties go to the
    picker free first, then the lower index; with identical pickers this is
    earliest-free list scheduling. A scheduled job spans setup and processing.
    """
    available = [0.0] * len(resources.resources)
    scheduled: list[ScheduledJob] = []
    for job in ordered_jobs:
        best = None
        for index, picker in enumerate(resources.resources):
            start = max(job.release_time, available[index])
            processing = _processing_time(job.route, picker)
            end = start + (picker.tour_setup_time or 0.0) + processing
            key = (end, available[index], index)
            if best is None or key < best[0]:
                best = (key, index, picker, start, processing)
        (end, _, _), index, picker, start, processing = best
        scheduled.append(ScheduledJob(
            job=replace(job, processing_time=processing),
            picker_id=picker.id,
            start_time=start,
            end_time=end,
        ))
        available[index] = end
    return scheduled


class Scheduler(Algorithm[list[Job], SchedulingSolution]):
    def __init__(self, resources: Resources, **kwargs):
        super().__init__(**kwargs)
        if not resources.resources:
            raise ValueError("Scheduler requires at least one resource.")
        self.resources = resources

    def _run(self, input_data: list[Job]) -> SchedulingSolution:
        scheduled = self._schedule(input_data)
        return SchedulingSolution(jobs=scheduled, algo_name=self.algo_name)

    @abstractmethod
    def _schedule(self, jobs: list[Job]) -> list[ScheduledJob]:
        ...


class PriorityScheduler(Scheduler):
    def _schedule(self, jobs: list[Job]) -> list[ScheduledJob]:
        ordered = sorted(jobs, key=self._priority)
        return earliest_completion_assignment(ordered, self.resources)

    @abstractmethod
    def _priority(self, job: Job) -> float:
        ...


class SPTScheduling(PriorityScheduler):
    algo_name = "SPTScheduler"
    def _priority(self, job: Job) -> float:
        return job.processing_time


class LPTScheduling(PriorityScheduler):
    algo_name = "LPTScheduler"
    def _priority(self, job: Job) -> float:
        return -job.processing_time


class EDDScheduling(PriorityScheduler):
    algo_name = "EDDScheduler"
    def _priority(self, job: Job) -> float:
        return job.due_date


class ERDScheduling(PriorityScheduler):
    algo_name = "ERDScheduler"
    def _priority(self, job: Job) -> float:
        return job.release_time


class FIFOScheduling(PriorityScheduler):
    algo_name = "FIFOScheduler"
    def _priority(self, job: Job) -> float:
        return job.job_id


class MSScheduling(PriorityScheduler):
    """Minimum Slack: due_date - processing_time. Urgency weighted by workload."""
    algo_name = "MSScheduler"
    def _priority(self, job: Job) -> float:
        return job.due_date - job.processing_time


class MDDScheduling(PriorityScheduler):
    """Modified Due Date: behaves like EDD when slack exists, SPT-ish when late."""
    algo_name = "MDDScheduler"
    def _priority(self, job: Job) -> float:
        return max(job.due_date, job.release_time + job.processing_time)


class EDDThenSPTScheduling(PriorityScheduler):
    """EDD with SPT tie-break."""
    algo_name = "EDDThenSPTScheduler"
    def _priority(self, job: Job) -> tuple[float, float]:
        return (job.due_date, job.processing_time)