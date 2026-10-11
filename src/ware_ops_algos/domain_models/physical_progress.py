"""Minimal observed tour progress needed to test decisions without CASIM.

CASIM's mutable TourPlanningState tracks route cursors, edge travel, picks and
cart bins. This module projects those facts onto the existing operational
snapshot. It is deliberately not an event loop or a second tour manager.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from ware_ops_algos.algorithms.algorithm_interfaces import RoutingOrigin

from .operational import (
    OperationalState,
    TourPlan,
    WorkState,
)


@dataclass(frozen=True)
class EdgeProgress:
    source: tuple[float, float]
    destination: tuple[float, float]
    started_at: float
    ends_at: float
    distance: float

    def origin_at(self, time: float) -> RoutingOrigin:
        if self.ends_at <= self.started_at or self.distance < 0:
            raise ValueError("Invalid edge traversal")
        if not self.started_at <= time <= self.ends_at:
            raise ValueError("Observation is outside edge traversal")
        fraction = (time - self.started_at) / (self.ends_at - self.started_at)
        position = tuple(a + fraction * (b - a)
                         for a, b in zip(self.source, self.destination))
        if time == self.ends_at:
            return RoutingOrigin(self.destination)
        return RoutingOrigin(position, self.destination,
                             self.distance * (1 - fraction))


@dataclass(frozen=True)
class TourObservation:
    """Observed physical facts for one started tour at a decision instant.

    Quantities are cumulative, as in CASIM's completed/remaining picks.
    ``occupied_bins`` contains newly observed bin occupancy; existing physical
    occupancy is retained. A bin may hold only one stable work obligation.
    """

    tour_id: int
    node: tuple[float, float] | None = None
    edge: EdgeProgress | None = None
    picked_quantities: Mapping[str, int] = field(default_factory=dict)
    occupied_bins: Mapping[int, str] = field(default_factory=dict)

    def origin_at(self, time: float) -> RoutingOrigin:
        if (self.node is None) == (self.edge is None):
            raise ValueError("Exactly one node or edge must locate the picker")
        return self.edge.origin_at(time) if self.edge else RoutingOrigin(self.node)


def observe_tour(state: OperationalState, time: float,
                 observation: TourObservation) -> OperationalState:
    """Return a new snapshot after physical progress; never revise decisions."""

    if time < state.time:
        raise ValueError("Observation predates the current state")
    tour_id = observation.tour_id
    if tour_id not in state.plan.tours:
        raise ValueError(f"Unknown tour {tour_id}")
    origin = observation.origin_at(time)
    previous_tour = state.plan.tours[tour_id]
    work = dict(state.work.obligations)
    for work_id, quantity in observation.picked_quantities.items():
        if work_id not in previous_tour.remaining_work_ids:
            raise ValueError(f"Work {work_id} is not on tour {tour_id}")
        obligation = work[work_id]
        if not obligation.picked_quantity <= quantity <= obligation.required_quantity:
            raise ValueError(f"Physical pick quantity regressed or exceeded {work_id}")
        work[work_id] = replace(obligation, picked_quantity=quantity)

    occupied = dict(state.execution.occupied_bins)
    capacity = state.execution.cart_order_capacities.get(tour_id)
    for bin_id, work_id in observation.occupied_bins.items():
        if bin_id < 0 or (capacity is not None and bin_id >= capacity):
            raise ValueError(f"Invalid physical bin {bin_id}")
        if work_id not in previous_tour.remaining_work_ids:
            raise ValueError(f"Work {work_id} is not on tour {tour_id}")
        key = (tour_id, bin_id)
        if key in occupied and occupied[key] != work_id:
            raise ValueError(f"Occupied bin {bin_id} cannot change work")
        occupied[key] = work_id

    remaining = tuple(work_id for work_id in previous_tour.remaining_work_ids
                      if work[work_id].outstanding_quantity)
    origins = dict(state.execution.active_origins)
    origins[tour_id] = origin
    tours = dict(state.plan.tours)
    tours[tour_id] = TourPlan(previous_tour.route, remaining)
    return replace(
        state, time=time, version=state.version + 1,
        work=WorkState(work),
        execution=replace(state.execution, active_origins=origins,
                          occupied_bins=occupied),
        plan=replace(state.plan, tours=tours),
    )
