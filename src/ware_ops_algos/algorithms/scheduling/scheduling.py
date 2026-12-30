import heapq
from abc import abstractmethod

from ware_ops_algos.algorithms import Algorithm
from ware_ops_algos.algorithms.algorithm_interfaces import (
    Route,
    SchedulingSolution,
    Job,
    ScheduledJob,
)
from ware_ops_algos.domain_models import Resources


def build_jobs(routes: list[Route], *, release_time: float | None = None) -> list[Job]:
    """Create one job for each tour.

    Args:
        routes: The tours, with their batches.
        release_time: Earliest time at which the jobs can begin. By default, this is the arrival of the last
            order of each tour.
    """
    return [
        Job(
            job_id=i,
            route=route,
            release_time=route.arrival_time if release_time is None else release_time,
            due_date=route.earliest_due_date,
        )
        for i, route in enumerate(routes)
    ]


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
    """The picker who is free first takes the remaining job with the lowest priority value.

    The priorities are calculated with the times of this picker.
    """

    def _schedule(self, jobs: list[Job]) -> list[ScheduledJob]:
        resources = self.resources.resources
        times = [[resource.tour_time(job.route) for job in jobs] for resource in resources]
        # The jobs in the order of their priority, for each picker
        orders = [iter(sorted(range(len(jobs)), key=lambda j: self._priority(jobs[j], own[j])))
                  for own in times]
        free = [(0.0, i) for i in range(len(resources))]
        done, scheduled = set(), []
        for _ in jobs:
            available, i = heapq.heappop(free)
            j = next(j for j in orders[i] if j not in done)
            done.add(j)
            start = max(jobs[j].release_time, available) + resources[i].tour_setup_time
            end = start + times[i][j]
            scheduled.append(ScheduledJob(
                job=jobs[j],
                resource_id=resources[i].resource_id,
                start_time=start,
                end_time=end,
                processing_time=times[i][j],
            ))
            heapq.heappush(free, (end, i))
        return scheduled

    @abstractmethod
    def _priority(self, job: Job, processing_time: float) -> float:
        ...


class SPTScheduling(PriorityScheduler):
    algo_name = "SPTScheduler"
    def _priority(self, job: Job, processing_time: float) -> float:
        return processing_time


class LPTScheduling(PriorityScheduler):
    algo_name = "LPTScheduler"
    def _priority(self, job: Job, processing_time: float) -> float:
        return -processing_time


class EDDScheduling(PriorityScheduler):
    algo_name = "EDDScheduler"
    def _priority(self, job: Job, processing_time: float) -> float:
        return job.due_date


class ERDScheduling(PriorityScheduler):
    algo_name = "ERDScheduler"
    def _priority(self, job: Job, processing_time: float) -> float:
        return job.release_time


class FIFOScheduling(PriorityScheduler):
    algo_name = "FIFOScheduler"
    def _priority(self, job: Job, processing_time: float) -> float:
        return job.job_id


class MSScheduling(PriorityScheduler):
    """Minimum Slack: due_date - processing_time. Urgency weighted by workload."""
    algo_name = "MSScheduler"
    def _priority(self, job: Job, processing_time: float) -> float:
        return job.due_date - processing_time


class MDDScheduling(PriorityScheduler):
    """Modified Due Date: behaves like EDD when slack exists, SPT-ish when late."""
    algo_name = "MDDScheduler"
    def _priority(self, job: Job, processing_time: float) -> float:
        return max(job.due_date, job.release_time + processing_time)


class EDDThenSPTScheduling(PriorityScheduler):
    """EDD with SPT tie-break."""
    algo_name = "EDDThenSPTScheduler"
    def _priority(self, job: Job, processing_time: float) -> tuple[float, float]:
        return (job.due_date, processing_time)
