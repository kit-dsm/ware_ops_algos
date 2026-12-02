import heapq
from abc import abstractmethod
from dataclasses import replace

from ware_ops_algos.algorithms import Algorithm
from ware_ops_algos.algorithms.algorithm_interfaces import (
    Route,
    SchedulingSolution,
    Job,
    ScheduledJob,
)
from ware_ops_algos.domain_models import Resource, Resources


def _processing_time(route: Route, picker: Resource) -> float:
    if picker.speed is None or picker.speed <= 0:
        raise ValueError(f"Resource {picker.id} needs a positive 'speed'.")
    if picker.time_per_pick is None:
        raise ValueError(f"Resource {picker.id} needs 'time_per_pick'.")
    # setup = picker.tour_setup_time
    units = (sum(position.in_store for position in route.batch.pick_positions)
             if route.batch is not None else len(route.item_sequence))
    return (route.distance / picker.speed) + picker.time_per_pick * units #+ setup

def build_jobs(
    routes: list[Route],
    resources: Resources,
    release_time: float | None = None,
) -> list[Job]:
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


def earliest_free_assignment(
    ordered_jobs: list[Job],
    resources: Resources,
    available_from: dict[int, float] | None = None,
) -> list[ScheduledJob]:
    heap: list[tuple[float, int, Resource]] = [
        ((available_from or {}).get(r.id, 0.0), i, r)
        for i, r in enumerate(resources.resources)
    ]
    heapq.heapify(heap)

    scheduled: list[ScheduledJob] = []
    for job in ordered_jobs:
        avail, ridx, picker = heapq.heappop(heap)
        start = max(job.release_time, avail)
        actual_job = replace(job, processing_time=_processing_time(job.route, picker))
        end = start + picker.tour_setup_time + actual_job.processing_time
        scheduled.append(ScheduledJob(
            job=actual_job,
            picker_id=picker.id,
            start_time=start,
            end_time=end,
        ))
        heapq.heappush(heap, (end, ridx, picker))
    return scheduled


def assign_ordered_jobs(
    ordered_jobs: list[Job],
    resources: Resources,
    available_from: dict[int, float] | None = None,
    picker_selection: str = "earliest_free",
    objective_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[ScheduledJob]:
    """Assign a fixed job order with a configurable picker decision rule.

    ``global_objective`` uses the marginal increase in total picker time,
    makespan, and per-order tardiness. It is a greedy dispatch rule, not a
    joint search over job sequences.
    """
    if picker_selection not in {"earliest_free", "earliest_completion",
                                "global_objective"}:
        raise ValueError(f"Unknown picker selection: {picker_selection}")
    if len(objective_weights) != 3 or any(weight < 0 for weight in objective_weights):
        raise ValueError("objective weights must contain three nonnegative values")
    if picker_selection == "earliest_free":
        return earliest_free_assignment(ordered_jobs, resources, available_from)

    available = {picker.id: (available_from or {}).get(picker.id, 0.0)
                 for picker in resources.resources}
    makespan = max(available.values(), default=0.0)
    scheduled = []
    for job in ordered_jobs:
        candidates = []
        for index, picker in enumerate(resources.resources):
            start = max(job.release_time, available[picker.id])
            actual_job = replace(job, processing_time=_processing_time(job.route, picker))
            duration = picker.tour_setup_time + actual_job.processing_time
            end = start + duration
            if picker_selection == "earliest_completion":
                score = (end, index)
            else:
                orders = job.route.batch.orders if job.route and job.route.batch else ()
                tardiness = (sum(max(0.0, end - order.due_date) for order in orders)
                             if orders else max(0.0, end - job.due_date))
                marginal = (objective_weights[0] * duration
                            + objective_weights[1] * max(0.0, end - makespan)
                            + objective_weights[2] * tardiness)
                score = (marginal, end, index)
            candidates.append((score, picker, actual_job, start, end))
        _, picker, actual_job, start, end = min(candidates, key=lambda x: x[0])
        scheduled.append(ScheduledJob(job=actual_job, picker_id=picker.id,
                                      start_time=start, end_time=end))
        available[picker.id] = end
        makespan = max(makespan, end)
    return scheduled


class Scheduler(Algorithm[list[Job], SchedulingSolution]):
    def __init__(self, resources: Resources,
                 available_from: dict[int, float] | None = None, **kwargs):
        super().__init__(**kwargs)
        if not resources.resources:
            raise ValueError("Scheduler requires at least one resource.")
        self.resources = resources
        self.available_from = available_from or {}

    def _run(self, input_data: list[Job]) -> SchedulingSolution:
        scheduled = self._schedule(input_data)
        return SchedulingSolution(jobs=scheduled, algo_name=self.algo_name)

    @abstractmethod
    def _schedule(self, jobs: list[Job]) -> list[ScheduledJob]:
        ...


class PriorityScheduler(Scheduler):
    def __init__(self, resources: Resources,
                 available_from: dict[int, float] | None = None,
                 picker_selection: str = "earliest_free",
                 objective_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
                 **kwargs):
        super().__init__(resources, available_from=available_from, **kwargs)
        self.picker_selection = picker_selection
        self.objective_weights = objective_weights

    def _schedule(self, jobs: list[Job]) -> list[ScheduledJob]:
        ordered = sorted(jobs, key=self._priority)
        return assign_ordered_jobs(ordered, self.resources,
                                   self.available_from, self.picker_selection,
                                   self.objective_weights)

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


class SAVScheduling(Scheduler):
    """Henn's batch selection by sum of single-order services saved."""

    algo_name = "SAVScheduler"

    def __init__(self, resources: Resources, router,
                 available_from: dict[int, float] | None = None):
        super().__init__(resources, available_from=available_from)
        if len(resources.resources) != 1:
            raise ValueError("SAV selection is defined here for one picker")
        self.router = router

    def _schedule(self, jobs: list[Job]) -> list[ScheduledJob]:
        picker = self.resources.resources[0]
        services = {}
        for job in jobs:
            for order in job.route.batch.orders:
                if order.order_id in services:
                    continue
                self.router.reset_parameters()
                route = self.router.solve(order.pick_positions).route
                services[order.order_id] = (
                    picker.tour_setup_time + route.distance / picker.speed
                    + sum(pick.in_store for pick in order.pick_positions)
                    * picker.time_per_pick)

        def priority(job: Job):
            saved = (sum(services[order.order_id]
                         for order in job.route.batch.orders)
                     - job.processing_time - picker.tour_setup_time)
            return (-saved, job.job_id)

        return earliest_free_assignment(sorted(jobs, key=priority),
                                        self.resources, self.available_from)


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
