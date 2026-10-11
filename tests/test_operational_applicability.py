from ware_ops_algos.algorithms.algorithm_cards import AlgorithmCard, load_packaged_algo_cards
from ware_ops_algos.domain_algo_mapper.domain_algo_mapper import DomainAlgorithmMapper
from ware_ops_algos.domain_models.datacards import DataCard


def _card(problem_type: str = "routing", **capabilities) -> AlgorithmCard:
    return AlgorithmCard("candidate", problem_type, {}, None, {}, capabilities=capabilities)


def _context(problem_class: str, origin: str) -> DataCard:
    empty = {"type": "any", "features": {}}
    return DataCard("case", problem_class, "Distance", empty, empty, empty,
                    empty, empty, empty,
                    operational={"type": "dynamic", "features": {"routing_origin": origin}})


def test_static_and_mid_edge_require_different_capabilities():
    mapper = DomainAlgorithmMapper({})
    depot = _card(routing_origin=["depot"])
    reroutable = _card(routing_origin=["depot", "node", "mid_edge"])
    assert mapper.filter([depot, reroutable], _context("routing", "depot"),
                         required_capabilities={"routing_origin": "depot"}) == [depot, reroutable]
    assert mapper.filter([depot, reroutable], _context("routing", "mid_edge"),
                         required_capabilities={"routing_origin": "mid_edge"}) == [reroutable]
    assert "routing_origin" in mapper.rejection_reasons(
        depot, _context("routing", "mid_edge"), {"routing_origin": "mid_edge"})[0]


def test_frozen_schedule_needs_declared_support():
    mapper = DomainAlgorithmMapper({})
    ordinary = _card("scheduling")
    constrained = _card("scheduling", frozen_schedule=True)
    context = _context("scheduling", "depot")
    assert mapper.filter([ordinary, constrained], context,
                         required_capabilities={"frozen_schedule": True}) == [constrained]
    assert "undeclared" in mapper.rejection_reasons(
        ordinary, context, {"frozen_schedule": True})[0]


def test_old_call_remains_valid():
    mapper = DomainAlgorithmMapper({})
    context = _context("routing", "depot")
    card = _card()
    assert mapper.filter([card], context) == [card]


def test_configured_batching_inherits_its_routing_component_limit():
    cards = {card.algo_name: card for card in load_packaged_algo_cards()}
    assert cards["ClarkAndWrightSShape"].capabilities["routing_origin"] == ["depot"]
    assert cards["ReroutableSShape"].capabilities["routing_origin"] == [
        "depot", "node", "mid_edge"]


def test_lorenz_joint_scope_excludes_restricted_admission():
    cards = {card.algo_name: card for card in load_packaged_algo_cards()}
    context = _context("tour_intervention", "mid_edge")
    context.layout = {"type": "conventional", "features": {"distance_matrix": True}}
    context.resources = {"type": "human", "features": {}}
    context.operational["features"]["has_active_tours"] = True
    mapper = DomainAlgorithmMapper({})
    required = {"routing_origin": "mid_edge", "intervention_scope": "joint"}
    assert mapper.filter([cards["EnumerativeTourIntervention"]], context,
                         required_capabilities=required) == [cards["EnumerativeTourIntervention"]]
    static = _context("tour_intervention", "depot")
    static.layout = context.layout
    static.resources = context.resources
    static.operational = {"type": "static", "features": {"has_active_tours": False,
                                                          "routing_origin": "depot"}}
    assert mapper.filter([cards["EnumerativeTourIntervention"]], static) == []
    assert "problem type" in mapper.rejection_reasons(
        cards["RemainingRouteAdmission"], context, required)[0]


def test_actual_frozen_scheduler_card_is_selected():
    cards = {card.algo_name: card for card in load_packaged_algo_cards()}
    context = _context("scheduling", "depot")
    context.resources = {"type": "human", "features": {}}
    mapper = DomainAlgorithmMapper({})
    selected = mapper.filter([cards["SPTScheduler"],
                              cards["ConstrainedEnumerativeScheduling"]],
                             context, required_capabilities={"frozen_schedule": True})
    assert selected == [cards["ConstrainedEnumerativeScheduling"]]
