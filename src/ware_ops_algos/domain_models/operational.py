"""Immutable decision snapshots and validation of operational plan revisions.

CASIM can project its mutable event state into these values. Algorithms and
problem bindings can use them without importing a simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Mapping

from ware_ops_algos.algorithms.algorithm_interfaces import Route, RoutingOrigin, ScheduledJob
from .base_domain import BaseWarehouseDomain
from .planner_information import PlannerInformation


class Assignment(Enum):
    UNASSIGNED = "unassigned"


_MISSING = object()


@dataclass(frozen=True)
class DecisionKey:
    kind: str
    subject: int | str


@dataclass(frozen=True)
class WorkObligation:
    """One stable pick obligation, including a split part of an order line."""

    work_id: str
    order_id: int
    article_id: int
    required_quantity: int
    picked_quantity: int = 0
    pick_node: tuple[int, int] | None = None

    def __post_init__(self):
        if self.required_quantity <= 0 or not 0 <= self.picked_quantity <= self.required_quantity:
            raise ValueError(f"Invalid quantities for {self.work_id}")

    @property
    def outstanding_quantity(self) -> int:
        return self.required_quantity - self.picked_quantity


@dataclass(frozen=True)
class WorkState:
    obligations: Mapping[str, WorkObligation]

    def __post_init__(self):
        for key, obligation in self.obligations.items():
            if key != obligation.work_id:
                raise ValueError(f"Work key {key!r} differs from obligation ID")


@dataclass(frozen=True)
class ExecutionState:
    active_origins: Mapping[int, RoutingOrigin] = field(default_factory=dict)
    occupied_bins: Mapping[tuple[int, int], str] = field(default_factory=dict)
    cart_order_capacities: Mapping[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class TourPlan:
    route: Route
    remaining_work_ids: tuple[str, ...]


@dataclass(frozen=True)
class OperationalPlan:
    decisions: Mapping[DecisionKey, object] = field(default_factory=dict)
    tours: Mapping[int, TourPlan] = field(default_factory=dict)


@dataclass(frozen=True)
class OperationalState:
    time: float
    version: int
    plan_version: int
    work: WorkState
    execution: ExecutionState
    plan: OperationalPlan
    domain: BaseWarehouseDomain | None = None
    information: PlannerInformation | None = None


@dataclass(frozen=True)
class Commitments:
    fixed: Mapping[DecisionKey, object] = field(default_factory=dict)
    committed_values: frozenset[tuple[str, object]] = frozenset()
    forbidden_new_values: frozenset[tuple[str, object]] = frozenset()
    forbidden_new_before: Mapping[str, float] = field(default_factory=dict)

    def validate(self, old: Mapping[DecisionKey, object],
                 new: Mapping[DecisionKey, object]) -> None:
        keys = set(old) | set(new) | set(self.fixed)
        for key in keys:
            before = old.get(key, _MISSING)
            after = new.get(key, _MISSING)
            if key in self.fixed:
                fixed = self.fixed[key]
                if before is _MISSING or before != fixed or after != fixed:
                    raise ValueError(f"Fixed decision {key} changed or had no old value")
            for kind, value in self.committed_values:
                if key.kind == kind and before == value and after != value:
                    raise ValueError(f"Committed value {value!r} removed from {key}")
            for kind, value in self.forbidden_new_values:
                if key.kind == kind and before != value and after == value:
                    raise ValueError(f"Forbidden new value {value!r} assigned to {key}")
            cutoff = self.forbidden_new_before.get(key.kind)
            if (cutoff is not None and before != after and after is not _MISSING
                    and after is not Assignment.UNASSIGNED and after < cutoff):
                raise ValueError(f"New value {after!r} for {key} is before {cutoff}")


@dataclass(frozen=True)
class PlanRevision:
    base_plan_version: int
    updates: Mapping[DecisionKey, object] = field(default_factory=dict)
    tours: Mapping[int, TourPlan | None] = field(default_factory=dict)
    release_jobs: frozenset[int] = frozenset()
    reconsider_at: float | None = None


def freeze_schedule(previous: list[ScheduledJob], now: float, *,
                    lock_start_within: float,
                    forbid_new_start_within: float,
                    lock_picker_within: float) -> Commitments:
    """Compile a rolling horizon policy against the actual adopted schedule."""

    if min(lock_start_within, forbid_new_start_within, lock_picker_within) < 0:
        raise ValueError("Freeze horizons must be nonnegative")
    fixed = {}
    for entry in previous:
        job_id = entry.job.job_id
        if entry.start_time <= now + lock_start_within:
            fixed[DecisionKey("job_start", job_id)] = entry.start_time
            fixed[DecisionKey("job_picker", job_id)] = entry.picker_id
        elif entry.start_time <= now + lock_picker_within:
            fixed[DecisionKey("job_picker", job_id)] = entry.picker_id
    return Commitments(fixed=fixed,
                       forbidden_new_before={"job_start": now + forbid_new_start_within})


def adopt_revision(state: OperationalState, revision: PlanRevision,
                   commitments: Commitments = Commitments(), *,
                   allowed_keys: frozenset[DecisionKey] | None = None,
                   allowed_tours: frozenset[int] | None = None) -> OperationalState:
    """Validate the complete proposed plan, then return an atomic new snapshot."""

    if revision.base_plan_version != state.plan_version:
        raise ValueError("Stale plan revision")
    if allowed_keys is not None and not revision.updates.keys() <= allowed_keys:
        raise ValueError("Decision outside optimization scope")
    if allowed_tours is not None and not revision.tours.keys() <= allowed_tours:
        raise ValueError("Tour outside optimization scope")

    old = state.plan.decisions
    decisions = dict(old)
    decisions.update(revision.updates)
    commitments.validate(old, decisions)

    tours = dict(state.plan.tours)
    for tour_id, tour in revision.tours.items():
        if tour is None:
            tours.pop(tour_id, None)
        else:
            tours[tour_id] = tour

    work = state.work.obligations
    assigned: dict[str, int] = {}
    for tour_id, tour in tours.items():
        if tour.route.distance < 0:
            raise ValueError(f"Negative route distance for tour {tour_id}")
        if len(set(tour.remaining_work_ids)) != len(tour.remaining_work_ids):
            raise ValueError(f"Duplicate work in tour {tour_id}")
        orders = set()
        for work_id in tour.remaining_work_ids:
            obligation = work.get(work_id)
            if obligation is None or obligation.outstanding_quantity == 0:
                raise ValueError(f"Unknown or completed work {work_id}")
            if work_id in assigned:
                raise ValueError(f"Work {work_id} appears in multiple tours")
            assigned[work_id] = tour_id
            orders.add(obligation.order_id)
        capacity = state.execution.cart_order_capacities.get(tour_id)
        physically_occupied_orders = {
            work[work_id].order_id
            for (occupied_tour, _), work_id in state.execution.occupied_bins.items()
            if occupied_tour == tour_id
        }
        if capacity is not None and len(orders | physically_occupied_orders) > capacity:
            raise ValueError(f"Tour {tour_id} exceeds cart order capacity")
        origin = state.execution.active_origins.get(tour_id)
        if origin is not None and tour.route.routing_origin != origin:
            raise ValueError(f"Tour {tour_id} route does not start at observed origin")
        nodes = (tour.route.node_sequence if tour.route.annotated_route is not None
                 else tour.route.route)
        for work_id in tour.remaining_work_ids:
            node = work[work_id].pick_node
            if node is not None and (nodes is None or node not in nodes):
                raise ValueError(f"Route for tour {tour_id} misses {work_id}")

    picked_orders = {obligation.order_id for obligation in work.values()
                     if obligation.picked_quantity}
    for work_id, obligation in work.items():
        key = DecisionKey("order_tour", work_id)
        old_tour = old.get(key, Assignment.UNASSIGNED)
        new_tour = decisions.get(key, Assignment.UNASSIGNED)
        if obligation.order_id in picked_orders and new_tour != old_tour:
            raise ValueError(f"Partly picked order {obligation.order_id} cannot change tour")
        if obligation.outstanding_quantity == 0:
            continue
        if new_tour is not Assignment.UNASSIGNED and new_tour != assigned.get(work_id):
            raise ValueError(f"Tour decision and route work disagree for {work_id}")
        if new_tour is Assignment.UNASSIGNED and work_id in assigned:
            raise ValueError(f"Routed work {work_id} is unassigned")
    for (tour_id, _bin), work_id in state.execution.occupied_bins.items():
        if work_id not in work:
            raise ValueError(f"Occupied bin references unknown work {work_id}")
        if decisions.get(DecisionKey("order_tour", work_id), _MISSING) != tour_id:
            raise ValueError(f"Occupied work {work_id} cannot leave tour {tour_id}")
        key = DecisionKey("order_bin", work_id)
        if old.get(key, _MISSING) != decisions.get(key, _MISSING):
            raise ValueError(f"Occupied work {work_id} cannot change bin")
        if decisions.get(key, _MISSING) != _bin:
            raise ValueError(f"Occupied work {work_id} must use physical bin {_bin}")

    for tour_id, tour in tours.items():
        bin_orders: dict[int, int] = {}
        for work_id in tour.remaining_work_ids:
            bin_id = decisions.get(DecisionKey("order_bin", work_id), _MISSING)
            if bin_id is _MISSING or bin_id is Assignment.UNASSIGNED:
                continue
            order_id = work[work_id].order_id
            if bin_id in bin_orders and bin_orders[bin_id] != order_id:
                raise ValueError(f"Tour {tour_id} assigns different orders to bin {bin_id}")
            bin_orders[bin_id] = order_id
        capacity = state.execution.cart_order_capacities.get(tour_id)
        if capacity is not None and len(bin_orders) > capacity:
            raise ValueError(f"Tour {tour_id} exceeds physical bin capacity")

    return replace(state, plan_version=state.plan_version + 1,
                   plan=OperationalPlan(decisions=decisions, tours=tours))
