from ware_ops_algos.algorithms.algorithm_interfaces import Route, RouteNode, NodeType, RoutingOrigin
from ware_ops_algos.algorithms.routing_and_batching.intervention import (
    EnumerativeTourIntervention, TourInterventionBinding,
)
from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.domain_algo_mapper.domain_algo_mapper import DomainAlgorithmMapper
from ware_ops_algos.domain_models.datacards import DataCard
from ware_ops_algos.domain_models.operational import (
    Assignment, DecisionKey, ExecutionState, OperationalPlan, OperationalState,
    TourPlan, WorkObligation, WorkState, adopt_revision,
)


def _case():
    points = [(0, 0), (1, 0), (2, 0), (0, 2), (2, 1)]
    distances = {a: {b: abs(a[0] - b[0]) + abs(a[1] - b[1])
                     for b in points} for a in points}
    origin = RoutingOrigin((0.5, 0), edge_destination=(1, 0),
                           distance_to_destination=0.5)
    old_route = Route(distance=7.5, routing_origin=origin,
                      route=[(0.5, 0), (1, 0), (2, 0), (0, 2), (0, 0)],
                      annotated_route=[RouteNode(node, NodeType.PICK)
                                       for node in [(2, 0), (0, 2)]])
    state = OperationalState(
        time=5, version=8, plan_version=3,
        work=WorkState({
            "A": WorkObligation("A", 101, 1, 2, 1, (2, 0)),
            "B": WorkObligation("B", 102, 2, 1, 0, (0, 2)),
            "C": WorkObligation("C", 103, 3, 1, 0, (2, 1)),
        }),
        execution=ExecutionState(active_origins={7: origin},
                                 occupied_bins={(7, 0): "A"},
                                 cart_order_capacities={7: 2, 8: 2}),
        plan=OperationalPlan({
            DecisionKey("order_tour", "A"): 7,
            DecisionKey("order_tour", "B"): 7,
            DecisionKey("order_tour", "C"): Assignment.UNASSIGNED,
            DecisionKey("order_bin", "A"): 0,
            DecisionKey("order_bin", "B"): 1,
        }, {7: TourPlan(old_route, ("A", "B"))}),
    )
    return state, distances


def test_joint_intervention_transfers_only_unpicked_order():
    state, distances = _case()
    solution = EnumerativeTourIntervention(distances, (0, 0), 7, 8).solve(state)
    assert solution.provenance["evaluated_candidates"] >= 3
    assert solution.objective == 9.5
    assert solution.revision.tours[7].remaining_work_ids == ("A", "C")
    assert solution.revision.tours[8].remaining_work_ids == ("B",)
    assert solution.revision.tours[7].route.routing_origin == state.execution.active_origins[7]
    revised = adopt_revision(state, solution.revision)
    assert revised.plan.decisions[DecisionKey("order_bin", "A")] == 0
    assert revised.plan.decisions[DecisionKey("order_tour", "B")] == 8


def test_depot_only_regime_keeps_started_tour():
    state, distances = _case()
    solution = EnumerativeTourIntervention(
        distances, (0, 0), 7, 8, allow_active_revision=False).solve(state)
    assert solution.objective == 13.5
    assert solution.revision.tours[7].route is state.plan.tours[7].route


def test_binding_derives_observed_context_and_selects_joint_card():
    state, distances = _case()
    empty = {"type": "any", "features": {}}
    base = DataCard("derived", "OBRP", "Distance",
                    {"type": "conventional", "features": {"distance_matrix": True}},
                    empty, empty, {"type": "human", "features": {}}, empty, empty)
    binding = TourInterventionBinding(base)
    context = binding.context(state)
    assert context.data_card.operational["features"]["routing_origin"] == "mid_edge"
    assert context.data_card.operational["features"]["has_unpicked_assigned_work"]
    cards = load_packaged_algo_cards()
    selected = DomainAlgorithmMapper({}).filter(
        cards, context.data_card, required_capabilities=context.required_capabilities)
    assert [card.algo_name for card in selected] == ["EnumerativeTourIntervention"]
    solution = EnumerativeTourIntervention(distances, (0, 0), 7, 8).solve(
        binding.prepare(state))
    assert binding.validate(state, binding.propose(solution)).plan_version == 4
