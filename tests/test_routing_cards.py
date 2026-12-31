"""The algorithm card of a router and its code agree on the layouts that it can be used for."""

from itertools import pairwise

import networkx as nx
import pytest
from example_warehouse import Warehouse
from layouts import own_layout, two_blocks

import ware_ops_algos.algorithms as algorithms
from ware_ops_algos.algorithms import BatchObject, PickPosition, WarehouseOrder
from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.domain_algo_mapper.domain_algo_mapper import DomainAlgorithmMapper
from ware_ops_algos.domain_models import (
    DimensionType, LayoutData, LayoutNetwork, LayoutParameters, LayoutType, Location, OrderPosition,
    PickCart, Stock, StorageLocations, StorageType,
)

CARDS = {card.implementation["class_name"]: card for card in load_packaged_algo_cards()
         if card.problem_type in ("routing", "batching_routing")}
PARALLEL = {"SShapeRouting", "ReturnRouting", "MidpointRouting", "LargestGapRouting"}
ANY = {"NearestNeighbourhoodRouting", "ExactTSPRoutingDistance", "ExactCombinedBatchingRouting"}
RATLIFF_ROSENTHAL = {"RatliffRosenthalRouting", "RatliffRosenthalScatteredRouting"}


def _two_lanes(n_blocks=1):
    """Two aisles with two lanes each and two storage locations per lane and block."""
    graph, rear = nx.Graph(), 3 * n_blocks
    for x in range(1, 5):
        graph.add_edges_from([((x, y), (x, y + 1)) for y in range(rear)], weight=1)
    for y in range(0, rear + 1, 3):
        graph.add_weighted_edges_from([((x, y), (x + 1, y), 5 if x == 2 else 2) for x in range(1, 4)])
    graph.add_edge("depot", (1, 0), weight=1)
    parameters = LayoutParameters(
        n_aisles=2, n_pick_locations=2, n_blocks=n_blocks, lanes_per_aisle=2, dist_aisle=7, dist_pick_locations=1,
        dist_bottom_to_pick_location=1, dist_top_to_pick_location=1)
    return LayoutData(LayoutType.CONVENTIONAL, LayoutNetwork(graph, "depot", "depot"), parameters)


# Name: layout, nodes of the picks, routers whose card accepts it
LAYOUTS = {
    "one block": (Warehouse(4, 4).layout, [(1, 3), (2, 1), (4, 4)], PARALLEL | ANY | RATLIFF_ROSENTHAL),
    "two blocks": (two_blocks(), [(1, 2), (2, 4), (3, 5)], PARALLEL | ANY),
    "two lanes": (_two_lanes(), [(1, 2), (2, 1), (4, 2)], PARALLEL | ANY | {"UShapeRouting"}),
    "two blocks, two lanes": (_two_lanes(2), [(1, 2), (2, 5), (4, 4)], PARALLEL | ANY | {"UShapeRouting"}),
    "own layout": (own_layout(), ["shelf 1", "shelf 2"], ANY),
}


def _accepts(card, layout):
    features = layout.get_features()
    if "dist_bottom_to_pick_location" in features:  # the cards still have the previous name
        features["dist_aisle_location"] = features["dist_bottom_to_pick_location"]
    return DomainAlgorithmMapper({})._check_domain_requirements(
        "layout", {"type": layout.get_type_value(), "features": features}, card.requirements["layout"])


def _solve(name, layout, nodes):
    router = getattr(algorithms, name)
    if name == "RatliffRosenthalScatteredRouting":
        stock = [Stock(Location(node), i, 1) for i, node in enumerate(nodes)]
        return router(layout, StorageLocations(StorageType.SCATTERED, stock)).solve(
            [OrderPosition(1, i, 1) for i in range(len(nodes))]).route
    order = WarehouseOrder(1, pick_positions=tuple(
        PickPosition(1, i, Location(node), 1) for i, node in enumerate(nodes)))
    full = dict(gen_tour=True, gen_item_sequence=True)
    if name == "ExactCombinedBatchingRouting":
        return router(layout, PickCart([DimensionType.ITEMS], [9]), **full).solve([order]).route
    return router(layout, **full).solve(BatchObject(0, [order])).route


def _is_valid(route, layout, nodes):
    network = layout.layout_network
    if not route.nodes:  # Ratliff/Rosenthal for scattered storage returns only the picks
        return route.distance > 0 and sorted(p.pick_node for p in route.batch.pick_positions) == sorted(nodes)
    length = sum(network.distance_matrix.at[a, b] for a, b in pairwise(route.path))
    return (sorted(route.pick_nodes) == sorted(nodes) and set(nodes) <= set(route.path)
            and (route.path[0], route.path[-1]) == (network.start_node, network.end_node)
            and length == pytest.approx(route.distance))


def test_every_router_with_a_card_is_tested():
    assert set(CARDS) == PARALLEL | ANY | RATLIFF_ROSENTHAL | {"UShapeRouting"}


@pytest.mark.parametrize("router", CARDS)
@pytest.mark.parametrize("name", LAYOUTS)
def test_the_card_and_the_router_agree(router, name):
    layout, nodes, accepted = LAYOUTS[name]
    assert _accepts(CARDS[router], layout) == (router in accepted)
    if router in accepted:
        assert _is_valid(_solve(router, layout, nodes), layout, nodes)
        return
    try:
        route = _solve(router, layout, nodes)
    except (ValueError, RuntimeError) as error:
        assert f"{router} needs" in str(error)
    else:
        assert _is_valid(route, layout, nodes)
