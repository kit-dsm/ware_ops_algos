"""Waiting base and all warehouse waiting algorithms."""

from __future__ import annotations

from abc import ABC
from dataclasses import replace

from ware_ops_algos.algorithms.algorithm_interfaces import Algorithm, WaitingInput, WaitingSolution
from ware_ops_algos.algorithms.routing.routing import Routing
from ware_ops_algos.domain_models import ExponentialSingleLineUniformLocationOrderStream


class Waiting(Algorithm[WaitingInput, WaitingSolution], ABC):
    """Decide when a scheduled candidate may start."""


class NoWaiting(Waiting):
    algo_name = "NoWaiting"

    def _run(self, data: WaitingInput) -> WaitingSolution:
        return WaitingSolution(jobs=data.candidates)


class OrderCountWaiting(Waiting):
    """Release the first FCFS batch once ``min_orders`` are present (wait-k)."""

    algo_name = "OrderCountWaiting"

    def __init__(self, min_orders: int):
        super().__init__()
        if min_orders < 1:
            raise ValueError("wait-0 requires an initial empty tour, not OrderCountWaiting")
        self.min_orders = min_orders

    def _run(self, data: WaitingInput) -> WaitingSolution:
        if not data.candidates:
            return WaitingSolution(action="wait")
        first = data.candidates[0]
        count = len(first.job.route.batch.orders)
        if data.input_closed or count >= self.min_orders:
            return WaitingSolution(jobs=data.candidates)
        return WaitingSolution(jobs=data.candidates, action="wait")


class HennWaiting(Waiting):
    """Henn's release threshold, applied to the first scheduled batch."""

    algo_name = "HennWaiting"

    def __init__(self, router: Routing):
        super().__init__()
        self.router = router

    def _single_order_service_times(self, job, picker) -> dict[int, float]:
        services = {}
        for order in job.job.route.batch.orders:
            self.router.reset_parameters()
            route = self.router.solve(order.pick_positions).route
            services[order.order_id] = (
                picker.tour_setup_time + route.distance / picker.speed
                + sum(pick.in_store for pick in order.pick_positions)
                * picker.time_per_pick
            )
        return services

    def _run(self, data: WaitingInput) -> WaitingSolution:
        if not data.candidates:
            return WaitingSolution(jobs=())
        job = min(data.candidates, key=lambda item:
                  (item.start_time, item.picker_id))
        if data.input_closed or len(data.candidates) > 1:
            return WaitingSolution(jobs=data.candidates)
        services = self._single_order_service_times(job, data.picker)
        orders = job.job.route.batch.orders
        critical = max(orders, key=lambda o: services[o.order_id])
        batch_service = job.job.processing_time + data.picker.tour_setup_time
        threshold = 2 * critical.order_date + services[critical.order_id] - batch_service
        if data.current_time < threshold:
            delay = max(0.0, threshold - job.start_time)
            delayed = tuple(replace(candidate,
                                    start_time=candidate.start_time + delay,
                                    end_time=candidate.end_time + delay)
                            if candidate.picker_id == job.picker_id else candidate
                            for candidate in data.candidates)
            return WaitingSolution(jobs=delayed, action="wait",
                                   reconsider_at=threshold)
        return WaitingSolution(jobs=data.candidates)
