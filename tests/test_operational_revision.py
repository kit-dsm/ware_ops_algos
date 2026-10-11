import pytest
from dataclasses import replace

from ware_ops_algos.algorithms.algorithm_interfaces import Route, RouteNode, NodeType, RoutingOrigin
from ware_ops_algos.domain_models.operational import (
    Assignment, Commitments, DecisionKey, ExecutionState, OperationalPlan,
    OperationalState, PlanRevision, TourPlan, WorkObligation, WorkState,
    adopt_revision,
)


ORIGIN = RoutingOrigin((0, 0))
FIRST = DecisionKey("order_tour", "A:1")
SECOND = DecisionKey("order_tour", "A:2")
BIN = DecisionKey("order_bin", "A:1")


def _tour(*ids, origin=ORIGIN):
    return TourPlan(Route(distance=4, routing_origin=origin,
                          annotated_route=[RouteNode((1, 1), NodeType.PICK)]), ids)


def _state():
    return OperationalState(
        time=10, version=4, plan_version=2,
        work=WorkState({
            "A:1": WorkObligation("A:1", 101, 1, 3, 1, (1, 1)),
            "A:2": WorkObligation("A:2", 102, 1, 2, 0, (1, 1)),
        }),
        execution=ExecutionState(active_origins={7: ORIGIN},
                                 occupied_bins={(7, 0): "A:1"},
                                 cart_order_capacities={7: 2}),
        plan=OperationalPlan({FIRST: 7, SECOND: Assignment.UNASSIGNED, BIN: 0},
                             {7: _tour("A:1")}),
    )


def test_unpicked_work_can_be_admitted_without_undoing_partial_pick():
    state = _state()
    revised = adopt_revision(state, PlanRevision(2, {SECOND: 7},
                                                {7: _tour("A:1", "A:2")}))
    assert revised.plan_version == 3
    assert revised.work.obligations["A:1"].picked_quantity == 1
    assert state.plan.decisions[SECOND] is Assignment.UNASSIGNED


def test_split_obligation_stays_with_partly_picked_order():
    state = _state()
    obligations = dict(state.work.obligations)
    obligations["A:3"] = WorkObligation("A:3", 101, 1, 2, 0, (1, 1))
    decisions = dict(state.plan.decisions)
    split_key = DecisionKey("order_tour", "A:3")
    decisions[split_key] = 7
    state = replace(state, work=WorkState(obligations),
                    plan=OperationalPlan(decisions, {7: _tour("A:1", "A:3")}))
    with pytest.raises(ValueError, match="Partly picked order"):
        adopt_revision(state, PlanRevision(2, {split_key: 8},
                                           {7: _tour("A:1"), 8: _tour("A:3")}))


@pytest.mark.parametrize("revision", [
    PlanRevision(1),
    PlanRevision(2, {FIRST: 8}),
    PlanRevision(2, {BIN: 1}),
    PlanRevision(2, {SECOND: 7}, {7: _tour("A:1", "A:2", "A:2")}),
    PlanRevision(2, {SECOND: 7}, {7: _tour("A:1"), 8: _tour("A:2")}),
    PlanRevision(2, {}, {7: _tour("A:1", origin=RoutingOrigin((2, 2)))}),
])
def test_invalid_complete_revisions_are_rejected(revision):
    with pytest.raises(ValueError):
        adopt_revision(_state(), revision)


def test_ek_value_semantics_and_scope():
    state = _state()
    revision = PlanRevision(2, {SECOND: 7}, {7: _tour("A:1", "A:2")})
    assert adopt_revision(state, revision,
                          Commitments(committed_values=frozenset({("order_tour", 7)}))).plan_version == 3
    with pytest.raises(ValueError, match="Forbidden new"):
        adopt_revision(state, revision,
                       Commitments(forbidden_new_values=frozenset({("order_tour", 7)})))
    with pytest.raises(ValueError, match="outside optimization scope"):
        adopt_revision(state, revision, allowed_keys=frozenset({FIRST}))
    with pytest.raises(ValueError, match="Fixed decision"):
        adopt_revision(state, PlanRevision(2), Commitments(fixed={SECOND: 7}))
