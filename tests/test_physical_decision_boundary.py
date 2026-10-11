"""CASIM-style movement and picks against the standalone decision boundary."""

from dataclasses import replace

import pytest

from ware_ops_algos.algorithms.algorithm_interfaces import Route, RoutingOrigin
from ware_ops_algos.algorithms.routing_and_batching.intervention import (
    EnumerativeTourIntervention,
    TourInterventionBinding,
)
from ware_ops_algos.domain_models.datacards import DataCard
from ware_ops_algos.domain_models.decision_attempt import (
    DecisionLatency,
    LatencyMode,
    complete_decision,
    decision_attempt,
)
from ware_ops_algos.domain_models.operational import (
    Assignment,
    DecisionKey,
    ExecutionState,
    OperationalPlan,
    OperationalState,
    TourPlan,
    WorkObligation,
    WorkState,
)
from ware_ops_algos.domain_models.physical_progress import (
    EdgeProgress,
    TourObservation,
    observe_tour,
)


def _case():
    points = [(0, 0), (1, 0), (2, 0), (0, 2), (2, 1)]
    distances = {a: {b: abs(a[0] - b[0]) + abs(a[1] - b[1])
                     for b in points} for a in points}
    origin = RoutingOrigin((0.5, 0), (1, 0), 0.5)
    state = OperationalState(
        time=5, version=8, plan_version=3,
        work=WorkState({
            "A": WorkObligation("A", 101, 1, 2, 1, (2, 0)),
            "B": WorkObligation("B", 102, 2, 1, 0, (0, 2)),
            "C": WorkObligation("C", 103, 3, 1, 0, (2, 1)),
        }),
        execution=ExecutionState(
            active_origins={7: origin}, occupied_bins={(7, 0): "A"},
            cart_order_capacities={7: 2, 8: 2},
        ),
        plan=OperationalPlan(
            decisions={
                DecisionKey("order_tour", "A"): 7,
                DecisionKey("order_tour", "B"): 7,
                DecisionKey("order_tour", "C"): Assignment.UNASSIGNED,
                DecisionKey("order_bin", "A"): 0,
                DecisionKey("order_bin", "B"): 1,
            },
            tours={7: TourPlan(Route(7.5, routing_origin=origin,
                                     route=[(0.5, 0), (1, 0), (2, 0), (0, 2), (0, 0)]),
                               ("A", "B"))},
        ),
    )
    empty = {"type": "any", "features": {}}
    card = DataCard("physical-boundary", "OBRP", "Distance",
                    {"type": "conventional", "features": {"distance_matrix": True}},
                    empty, empty, {"type": "human", "features": {}}, empty, empty)
    return state, distances, TourInterventionBinding(card)


def test_edge_projection_matches_casim_position_and_remaining_distance():
    state, _, _ = _case()
    observed = observe_tour(
        state, 6, TourObservation(
            tour_id=7,
            edge=EdgeProgress((0, 0), (2, 0), 5, 9, 2),
        ),
    )
    assert observed.execution.active_origins[7] == RoutingOrigin(
        (0.5, 0), (2, 0), 1.5)
    assert observed.version == 9
    assert state.execution.active_origins[7] == RoutingOrigin((0.5, 0), (1, 0), 0.5)


def test_fixed_latency_rejects_solution_after_pick_and_keeps_work():
    state, distances, binding = _case()
    solution = EnumerativeTourIntervention(distances, (0, 0), 7, 8).solve(state)
    attempt = decision_attempt(state, solution, binding,
                               DecisionLatency(LatencyMode.FIXED, 2))
    assert attempt.ready_at == 7
    with pytest.raises(ValueError, match="not ready"):
        complete_decision(state, attempt, binding)

    current = observe_tour(
        state, 7, TourObservation(tour_id=7, node=(0, 2),
                                  picked_quantities={"B": 1},
                                  occupied_bins={1: "B"}),
    )
    assert current.work.obligations["B"].outstanding_quantity == 0
    assert current.plan.tours[7].remaining_work_ids == ("A",)
    with pytest.raises(ValueError, match="stale"):
        complete_decision(current, attempt, binding)
    assert current.plan.decisions[DecisionKey("order_tour", "B")] == 7
    assert current.plan_version == 3


def test_instantaneous_result_is_validated_and_adopted():
    state, distances, binding = _case()
    solution = EnumerativeTourIntervention(distances, (0, 0), 7, 8).solve(state)
    attempt = decision_attempt(state, solution, binding)
    adopted = complete_decision(state, attempt, binding)
    assert adopted.plan_version == 4
    assert adopted.plan.decisions[DecisionKey("order_tour", "B")] == 8
    assert adopted.work.obligations["A"].picked_quantity == 1


def test_physical_progress_cannot_regress_or_change_occupied_bin():
    state, _, _ = _case()
    with pytest.raises(ValueError, match="regressed"):
        observe_tour(state, 6, TourObservation(7, node=(2, 0),
                                               picked_quantities={"A": 0}))
    with pytest.raises(ValueError, match="cannot change work"):
        observe_tour(state, 6, TourObservation(7, node=(2, 0),
                                               occupied_bins={0: "B"}))


def test_measured_latency_uses_execution_time():
    state, distances, binding = _case()
    solution = EnumerativeTourIntervention(distances, (0, 0), 7, 8).solve(state)
    solution.execution_time = 1.25
    attempt = decision_attempt(state, solution, binding,
                               DecisionLatency(LatencyMode.MEASURED))
    assert attempt.ready_at == 6.25
    assert complete_decision(replace(state, time=6.25), attempt, binding).plan_version == 4


def test_reoptimization_counts_bins_of_fully_picked_orders():
    state, distances, binding = _case()
    current = observe_tour(
        state, 7, TourObservation(tour_id=7, node=(0, 2),
                                  picked_quantities={"B": 1},
                                  occupied_bins={1: "B"}),
    )
    solution = EnumerativeTourIntervention(distances, (0, 0), 7, 8).solve(current)
    assert "C" not in solution.revision.tours[7].remaining_work_ids
    adopted = complete_decision(current, decision_attempt(current, solution, binding),
                                binding)
    assert adopted.plan.decisions[DecisionKey("order_tour", "B")] == 7
    assert adopted.execution.occupied_bins[(7, 1)] == "B"
