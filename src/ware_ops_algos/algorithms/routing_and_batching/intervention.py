"""Small exact joint assignment and remaining-route optimizer for one active cart."""

from __future__ import annotations

from dataclasses import dataclass, field
from dataclasses import replace
from itertools import combinations, permutations
from math import inf

from ware_ops_algos.algorithms.algorithm_interfaces import (
    Algorithm, AlgorithmSolution, NodeType, PickPosition, Route, RouteNode,
    RoutingOrigin,
)
from ware_ops_algos.domain_models.operational import (
    Commitments, DecisionKey, OperationalState, PlanRevision,
    TourPlan, adopt_revision,
)
from ware_ops_algos.domain_models.datacards import DataCard, datacard_for_decision


@dataclass
class InterventionSolution(AlgorithmSolution):
    revision: PlanRevision | None = None
    objective: float = inf
    candidate_objectives: list[tuple[tuple[str, ...], float]] = field(default_factory=list)


@dataclass(frozen=True)
class InterventionContext:
    data_card: DataCard
    required_capabilities: dict[str, object]


class TourInterventionBinding:
    """Interpret one operational intervention for the existing card mapper."""

    problem_class = "tour_intervention"

    def __init__(self, base_card: DataCard, commitments: Commitments = Commitments()):
        self.base_card = base_card
        self.commitments = commitments

    def context(self, state: OperationalState) -> InterventionContext:
        data_card = replace(datacard_for_decision(self.base_card, state, self.commitments),
                            problem_class=self.problem_class)
        return InterventionContext(data_card, {
            "routing_origin": data_card.operational["features"]["routing_origin"],
            "intervention_scope": "joint",
        })

    def prepare(self, state: OperationalState) -> OperationalState:
        return state

    def propose(self, solution: InterventionSolution) -> PlanRevision:
        if solution.revision is None:
            raise ValueError("Intervention solution has no plan revision")
        return solution.revision

    def validate(self, state: OperationalState, revision: PlanRevision) -> OperationalState:
        return adopt_revision(state, revision, self.commitments)


class EnumerativeTourIntervention(Algorithm[OperationalState, InterventionSolution]):
    """Optimize transfers and route order for a small single-picker situation.

    The distance matrix supplies shortest-path lengths between graph nodes. A
    mid-edge origin first traverses its unfinished edge. The active cart's
    occupied bins and already picked work are fixed by adopt_revision().
    """

    algo_name = "EnumerativeTourIntervention"

    def __init__(self, distance_matrix, depot: tuple[int, int],
                 active_tour_id: int, future_tour_id: int,
                 commitments: Commitments = Commitments(),
                 allow_active_revision: bool = True):
        super().__init__()
        self.distance_matrix = distance_matrix
        self.depot = depot
        self.active_tour_id = active_tour_id
        self.future_tour_id = future_tour_id
        self.commitments = commitments
        self.allow_active_revision = allow_active_revision

    def _distance(self, source, target) -> float:
        if source == target:
            return 0.0
        matrix = self.distance_matrix
        return float(matrix.at[source, target] if hasattr(matrix, "at")
                     else matrix[source][target])

    def _best_route(self, state: OperationalState, work_ids: tuple[str, ...],
                    origin: RoutingOrigin | None) -> Route:
        work = state.work.obligations
        start = origin.edge_destination or origin.position if origin else self.depot
        prefix = origin.distance_to_destination if origin and origin.edge_destination else 0.0
        best = (inf, ())
        for ordered in permutations(work_ids):
            nodes = [work[work_id].pick_node for work_id in ordered]
            if any(node is None for node in nodes):
                raise ValueError("Intervention work requires resolved pick nodes")
            points = [start, *nodes, self.depot]
            distance = prefix + sum(self._distance(a, b)
                                    for a, b in zip(points, points[1:]))
            if distance < best[0]:
                best = (distance, ordered)
        if not work_ids:
            best = (prefix + self._distance(start, self.depot), ())

        ordered = best[1]
        route_nodes = [origin.position] if origin else [self.depot]
        if origin and origin.edge_destination:
            route_nodes.append(origin.edge_destination)
        route_nodes.extend(work[work_id].pick_node for work_id in ordered)
        route_nodes.append(self.depot)
        picks = [PickPosition(work[work_id].order_id,
                              work[work_id].article_id,
                              work[work_id].outstanding_quantity,
                              work[work_id].pick_node,
                              work[work_id].outstanding_quantity)
                 for work_id in ordered]
        return Route(distance=best[0], routing_origin=origin,
                     route=route_nodes, item_sequence=picks,
                     annotated_route=[
                         RouteNode(node, NodeType.PICK if index in range(
                             len(route_nodes) - len(ordered) - 1,
                             len(route_nodes) - 1) else NodeType.ROUTE)
                         for index, node in enumerate(route_nodes)
                     ])

    def _run(self, state: OperationalState) -> InterventionSolution:
        active = self.active_tour_id
        future = self.future_tour_id
        if active == future or active not in state.execution.active_origins:
            raise ValueError("An active tour and distinct future tour are required")
        outstanding = tuple(sorted(work_id for work_id, obligation in
                                   state.work.obligations.items()
                                   if obligation.outstanding_quantity))
        picked_orders = {obligation.order_id for obligation in
                         state.work.obligations.values() if obligation.picked_quantity}
        fixed_active = {
            work_id for work_id in outstanding
            if state.work.obligations[work_id].order_id in picked_orders
            or work_id in state.execution.occupied_bins.values()
        }
        movable = sorted(set(outstanding) - fixed_active)
        capacity = state.execution.cart_order_capacities.get(active)
        if capacity is None:
            raise ValueError("Active cart order capacity is required")
        physical_orders = {
            state.work.obligations[work_id].order_id
            for (tour_id, _), work_id in state.execution.occupied_bins.items()
            if tour_id == active
        }
        previous_active = set(state.plan.tours[active].remaining_work_ids)
        if not fixed_active <= previous_active:
            raise ValueError("Picked work is absent from the adopted active tour")

        candidates = []
        best = (inf, None)
        extra_sets = (list(combinations(movable, size)
                           for size in range(len(movable) + 1))
                      if self.allow_active_revision else [])
        choices = (extra for group in extra_sets for extra in group)
        if not self.allow_active_revision:
            choices = [tuple(sorted(previous_active - fixed_active))]
        for extra in choices:
            active_ids = tuple(sorted(fixed_active | set(extra)))
            if not self.allow_active_revision and set(active_ids) != previous_active:
                continue
            if len(physical_orders | {
                    state.work.obligations[i].order_id for i in active_ids}) > capacity:
                continue
            future_ids = tuple(sorted(set(outstanding) - set(active_ids)))
            future_capacity = state.execution.cart_order_capacities.get(future)
            if (future_capacity is not None and
                    len({state.work.obligations[i].order_id for i in future_ids}) > future_capacity):
                continue
            active_origin = state.execution.active_origins[active]
            active_route = (self._best_route(state, active_ids, active_origin)
                            if self.allow_active_revision
                            else state.plan.tours[active].route)
            future_route = self._best_route(state, future_ids, None)

            updates = {}
            for work_id in outstanding:
                updates[DecisionKey("order_tour", work_id)] = (
                    active if work_id in active_ids else future)
            occupied = {bin_id: work_id for (tour_id, bin_id), work_id
                        in state.execution.occupied_bins.items() if tour_id == active}
            bin_by_order = {state.work.obligations[work_id].order_id: bin_id
                            for bin_id, work_id in occupied.items()}
            free_bins = iter(bin_id for bin_id in range(capacity)
                             if bin_id not in occupied)
            for work_id in active_ids:
                order_id = state.work.obligations[work_id].order_id
                if order_id not in bin_by_order:
                    bin_by_order[order_id] = next(free_bins)
                updates[DecisionKey("order_bin", work_id)] = bin_by_order[order_id]
            future_orders = {}
            for work_id in future_ids:
                order_id = state.work.obligations[work_id].order_id
                if order_id not in future_orders:
                    future_orders[order_id] = len(future_orders)
                updates[DecisionKey("order_bin", work_id)] = future_orders[order_id]
            revision = PlanRevision(
                base_plan_version=state.plan_version, updates=updates,
                tours={active: TourPlan(active_route, active_ids),
                       future: TourPlan(future_route, future_ids)},
            )
            try:
                adopt_revision(state, revision, self.commitments)
            except ValueError:
                continue
            objective = active_route.distance + future_route.distance
            candidates.append((active_ids, objective))
            if objective < best[0]:
                best = (objective, revision)
                self._record_objective(objective)
        if best[1] is None:
            raise ValueError("No feasible tour intervention")
        return InterventionSolution(revision=best[1], objective=best[0],
                                    candidate_objectives=candidates,
                                    provenance={"evaluated_candidates": len(candidates)})
