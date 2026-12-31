"""The layout: calculated values, stated values and layouts without parallel aisles."""

from dataclasses import replace
from itertools import pairwise, permutations

import networkx as nx
import pandas as pd
import pytest
from example_warehouse import Warehouse

from ware_ops_algos.algorithms import (
    BatchObject, ExactCombinedBatchingRouting, ExactTSPRoutingDistance, LargestGapRouting, MidpointRouting,
    NearestNeighbourhoodRouting, PickPosition, RatliffRosenthalRouting, RatliffRosenthalScatteredRouting,
    ReturnRouting, SShapeRouting, UShapeRouting, WarehouseOrder, check_solution,
)
from ware_ops_algos.domain_models import (
    Article, Articles, ArticleType, BaseWarehouseDomain, DimensionType, LayoutData, LayoutNetwork,
    LayoutParameters, LayoutType, Location, Order, OrderPosition, OrdersDomain, OrderType, PickCart,
    Resource, Resources, ResourceType, Stock, StorageLocations, StorageType,
)

PARAMETERS = LayoutParameters(
    n_aisles=3, n_pick_locations=4, dist_aisle=5, dist_pick_locations=2, dist_bottom_to_pick_location=1,
    dist_top_to_pick_location=1, min_aisle_position=0, max_aisle_position=5)
DEPOT = dict(start_node=(1, -1), end_node=(3, -1), closest_node_to_start=(1, 0), closest_node_to_end=(3, 0),
             dist_start=7, dist_end=2)
FULL = dict(gen_tour=True, gen_item_sequence=True)


def test_the_network_is_calculated_from_the_parameters():
    network = LayoutNetwork.from_parameters(PARAMETERS, **DEPOT)
    assert {name: getattr(network, name) for name in DEPOT} == DEPOT
    assert network.distance_matrix.at[(1, 1), (2, 2)] == 1 + 5 + 1 + 2
    assert network.node_list == list(network.graph.nodes) == list(network.distance_matrix.index)
    index = {node: i for i, node in enumerate(network.node_list)}
    before = network.predecessor_matrix[index[(1, -1)], index[(1, 1)]]
    assert network.node_list[before] == (1, 0)


@pytest.mark.parametrize(("change", "message"), [
    (dict(n_blocks=2), "2 blocks, but only one block can be created"),
    (dict(dist_aisle=None, dist_pick_locations=None), "do not state dist_aisle, dist_pick_locations"),
    (dict(dist_top_to_pick_location=3), "at the front and at the rear of the aisles differ"),
    (dict(max_aisle_position=4), r"cross aisles are at \(0, 5\), but the parameters state \(0, 4\)"),
])
def test_parameters_that_do_not_describe_one_block_are_an_error(change, message):
    with pytest.raises(ValueError, match=message):
        LayoutNetwork.from_parameters(replace(PARAMETERS, **change), **DEPOT)


def test_a_value_that_is_not_stated_is_none():
    parameters = LayoutParameters(n_aisles=2)
    assert parameters.dist_aisle is parameters.n_pick_locations is parameters.min_aisle_position is None


def test_stated_distances_are_kept():
    graph = nx.Graph()
    graph.add_weighted_edges_from([("start", "a", 1), ("a", "b", 1)])
    nodes = ["b", "a", "start"]  # another order than in the graph
    stated = pd.DataFrame([[0, 4, 7], [4, 0, 3], [7, 3, 0]], index=nodes, columns=nodes)
    network = LayoutNetwork(graph, "start", "start", stated)
    assert network.distance_matrix is stated
    assert (network.closest_node_to_start, network.dist_start, network.dist_end) == ("a", 3, 3)
    assert network.node_list[network.predecessor_matrix[0, 2]] == "a"


def test_start_and_end_are_in_the_graph():
    with pytest.raises(ValueError, match="the end_node depot is not in the graph"):
        LayoutNetwork(nx.path_graph(["a", "b"]), "a", "depot")


def _start_with(edges):
    """Three aisles with one storage location each, and a start with the given edges."""
    graph = nx.Graph()
    for x in (1, 2, 3):
        graph.add_weighted_edges_from([((x, 0), (x, 1), 2), ((x, 1), (x, 2), 2)])
    graph.add_weighted_edges_from([((x, y), (x + 1, y), 4) for x in (1, 2) for y in (0, 2)])
    graph.add_weighted_edges_from(("start", node, length) for node, length in edges)
    return graph


@pytest.mark.parametrize(("edges", "closest", "distance"), [
    ([((2, 0), 5)], (2, 0), 5),
    ([((1, 0), 5), ((2, 0), 3), ((3, 0), 5)], (2, 0), 3),  # connected to every aisle
    ([((1, 0), 2), ((2, 0), 2)], "start", 0),  # on the front cross aisle between two aisles
])
def test_the_tour_enters_the_aisles_at_the_nearest_node_or_at_the_start(edges, closest, distance):
    network = LayoutNetwork(_start_with(edges), "start", "start")
    assert network.closest_node_to_start == network.closest_node_to_end == closest
    assert network.dist_start == network.dist_end == distance


def test_a_start_at_the_corner_of_the_cross_aisle_is_its_own_entry():
    network = LayoutNetwork(_start_with([]), (1, 0), (3, 0))
    assert (network.closest_node_to_start, network.closest_node_to_end) == ((1, 0), (3, 0))


# ---- aisles of different length, a one-way aisle, a dead end and named nodes

def _irregular():
    graph = nx.DiGraph()
    for a, b, length in [
        ("dock", "f1", 2), ("f1", "f2", 4), ("f2", "f3", 4), ("r1", "r2", 6),
        ("f1", "a1", 1), ("a1", "a2", 2), ("a2", "a3", 2), ("a3", "r1", 1),  # a long aisle
        ("f3", "c1", 3), ("c1", "c2", 3),  # a dead end
    ]:
        graph.add_edge(a, b, weight=length)
        graph.add_edge(b, a, weight=length)
    # one way from the rear to the front
    graph.add_weighted_edges_from([("r2", "b2", 1), ("b2", "b1", 1), ("b1", "f2", 1)])
    return LayoutData(LayoutType.UNCONVENTIONAL, LayoutNetwork(graph, "dock", "dock"))


NODES = ["a1", "a3", "b1", "b2", "c2"]


def _order(nodes):
    return WarehouseOrder(1, pick_positions=tuple(
        PickPosition(1, NODES.index(node), Location(node), 1) for node in nodes))


def _domain(layout, nodes):
    cart = PickCart([DimensionType.ITEMS], [9])
    return BaseWarehouseDomain(
        "SPRP", "distance", layout, Articles(ArticleType.STANDARD, [Article(i) for i in range(len(NODES))]),
        OrdersDomain(OrderType.STANDARD, [Order(1, order_positions=[
            OrderPosition(1, NODES.index(node), 1) for node in nodes])]),
        Resources(ResourceType.HUMAN, [Resource(0, pick_cart=cart)]),
        StorageLocations(StorageType.DEDICATED, [Stock(Location(node), i, 1) for i, node in enumerate(NODES)]))


def test_the_direction_of_an_aisle_is_respected():
    network = _irregular().layout_network
    assert network.distance_matrix.at["b2", "f2"] == 2
    assert network.distance_matrix.at["f2", "b2"] == 4 + 1 + 2 + 2 + 1 + 6 + 1  # through the first aisle
    assert (network.closest_node_to_start, network.closest_node_to_end) == ("f1", "f1")


@pytest.mark.parametrize("nodes", [["b1"], ["c2", "b2"], ["a3", "b1", "c2"], NODES])
def test_any_layout_can_be_used_without_parallel_aisles(nodes):
    layout = _irregular()
    network, batch = layout.layout_network, BatchObject(0, [_order(nodes)])
    distance = network.distance_matrix.at
    shortest = min(sum(distance[a, b] for a, b in pairwise(["dock", *tour, "dock"])) for tour in permutations(nodes))
    cart = PickCart([DimensionType.ITEMS], [9])
    routes = [router(**layout.router_arguments(), **FULL).solve(batch).route
              for router in (NearestNeighbourhoodRouting, ExactTSPRoutingDistance)]
    routes += ExactCombinedBatchingRouting(**layout.router_arguments(), pick_cart=cart, **FULL).solve(batch.orders).routes
    for route in routes:
        check_solution(_domain(layout, nodes), [route])
        assert sorted(route.pick_nodes) == sorted(nodes)
        assert all(network.graph.has_edge(a, b) for a, b in pairwise(route.path))
        assert sum(network.graph[a][b]["weight"] for a, b in pairwise(route.path)) == route.distance
    assert routes[0].distance >= shortest
    assert [route.distance for route in routes[1:]] == [shortest, shortest]


@pytest.mark.parametrize("router", [
    SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting, UShapeRouting])
def test_a_router_for_parallel_aisles_names_what_is_missing(router):
    with pytest.raises(ValueError, match=(
            f"{router.__name__} needs parallel aisles, but min_aisle_position, max_aisle_position is missing")):
        router(**_irregular().router_arguments())


def test_ratliff_rosenthal_needs_all_distances_of_the_aisles():
    with pytest.raises(ValueError, match="the layout has no parameters, but Ratliff/Rosenthal needs parallel aisles"):
        _irregular().router_arguments(aisles=True)
    network = LayoutNetwork.from_parameters(PARAMETERS, **DEPOT)
    layout = LayoutData(LayoutType.CONVENTIONAL, network, replace(PARAMETERS, dist_aisle=None))
    arguments = layout.router_arguments(aisles=True)
    storage = StorageLocations(StorageType.SCATTERED, [])
    for create in (RatliffRosenthalRouting, lambda **kwargs: RatliffRosenthalScatteredRouting(storage, **kwargs)):
        with pytest.raises(ValueError, match="needs parallel aisles, but dist_aisle is missing"):
            create(**arguments)


def test_the_same_arguments_fit_every_router():
    layout = Warehouse(4, 4).layout
    for router in (SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting, UShapeRouting,
                   NearestNeighbourhoodRouting, ExactTSPRoutingDistance):
        router(**layout.router_arguments(), **FULL)
    RatliffRosenthalRouting(**layout.router_arguments(aisles=True))
    RatliffRosenthalScatteredRouting(StorageLocations(StorageType.SCATTERED, []),
                                     **layout.router_arguments(aisles=True))
    ExactCombinedBatchingRouting(**layout.router_arguments(), pick_cart=PickCart([DimensionType.ITEMS], [4]))
