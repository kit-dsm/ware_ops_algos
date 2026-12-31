"""The layout: calculated values, stated values and layouts without parallel aisles."""

import random
from dataclasses import replace
from itertools import pairwise, permutations

import networkx as nx
import pandas as pd
import pytest
from example_warehouse import Warehouse, batch_at
from layouts import start_at_any_aisle, two_blocks

from ware_ops_algos.algorithms import (
    BatchObject, ExactCombinedBatchingRouting, ExactTSPRoutingDistance, LargestGapRouting, MidpointRouting,
    NearestNeighbourhoodRouting, PickPosition, RatliffRosenthalRouting, RatliffRosenthalScatteredRouting,
    ReturnRouting, SShapeRouting, UShapeRouting, WarehouseOrder, check_solution,
)
from ware_ops_algos.algorithms.visualization import _positions
from ware_ops_algos.domain_models import (
    Article, Articles, ArticleType, BaseWarehouseDomain, DimensionType, LayoutData, LayoutNetwork,
    LayoutParameters, LayoutType, Location, Order, OrderPosition, OrdersDomain, OrderType, PickCart,
    Resource, Resources, ResourceType, Stock, StorageLocations, StorageType, generate_from_arcs,
    generate_parallel_aisles,
)

PARAMETERS = LayoutParameters(
    n_aisles=3, n_pick_locations=4, dist_aisle=5, dist_pick_locations=2, dist_bottom_to_pick_location=1,
    dist_top_to_pick_location=1)
FULL = dict(gen_tour=True, gen_item_sequence=True)


def _layout(parameters, start=(1, 0), end=(3, 0)):
    """Parallel aisles with a start and an end that are connected to the given nodes."""
    graph = generate_parallel_aisles(parameters)
    graph.add_edge("start", start, weight=7)
    graph.add_edge(end, "end", weight=2)
    return LayoutData(LayoutType.CONVENTIONAL, LayoutNetwork(graph, "start", "end"), parameters)


def test_the_network_is_calculated_from_the_graph():
    network = _layout(PARAMETERS).layout_network
    assert (network.closest_node_to_start, network.closest_node_to_end) == ((1, 0), (3, 0))
    assert (network.dist_start, network.dist_end) == (7, 2)
    assert network.distance_matrix.at[(1, 1), (2, 2)] == 1 + 5 + 1 + 2
    assert network.node_list == list(network.graph.nodes) == list(network.distance_matrix.index)
    index = {node: i for i, node in enumerate(network.node_list)}
    before = network.predecessor_matrix[index["start"], index[(1, 1)]]
    assert network.node_list[before] == (1, 0)


# ---- the graph of parallel aisles

def test_two_blocks_share_one_cross_aisle():
    parameters = replace(PARAMETERS, n_blocks=2, dist_top_to_pick_location=3)
    graph = generate_parallel_aisles(parameters)
    assert parameters.cross_aisles == (0, 10)
    assert parameters.min_aisle_position is parameters.max_aisle_position is None  # not stated
    assert {node for node in graph if node[0] == 2} == {(2, y) for y in range(11)}
    assert [graph.edges[(2, y), (2, y + 1)]["weight"] for y in range(10)] == [1, 2, 2, 2, 3] * 2
    crossings = {a[1] for a, b in graph.edges if a[0] != b[0]}
    assert crossings == {0, 5, 10}
    assert {graph.edges[(1, y), (2, y)]["weight"] for y in crossings} == {5}


def test_one_location_and_one_aisle_need_no_distance_between_them():
    parameters = LayoutParameters(1, 1, dist_bottom_to_pick_location=2, dist_top_to_pick_location=3)
    assert list(generate_parallel_aisles(parameters).edges(data="weight")) == [((1, 1), (1, 0), 2), ((1, 1), (1, 2), 3)]


@pytest.mark.parametrize(("change", "message"), [
    (dict(dist_aisle=None, dist_pick_locations=None), "do not state dist_aisle, dist_pick_locations"),
    (dict(max_aisle_position=4), r"cross aisle at \(0, 5\), but the parameters state \(0, 4\)"),
])
def test_the_graph_needs_all_parameters(change, message):
    with pytest.raises(ValueError, match=message):
        generate_parallel_aisles(replace(PARAMETERS, **change))


def test_a_graph_from_arcs():
    vertices = {"a": (1, 0, "front"), "b": (1, 1, "storage")}
    graph = generate_from_arcs(vertices, [("a", "b", 3)])
    assert dict(graph.nodes(data="type")) == {(1, 0): "front", (1, 1): "storage"}
    assert graph.edges[(1, 1), (1, 0)]["weight"] == 3
    one_way = generate_from_arcs(vertices, [("a", "b", 3)], directed=True)
    assert list(one_way.edges) == [((1, 0), (1, 1))]
    with pytest.raises(ValueError, match=r"arc \(a, c\) uses \['c'\], but there is no such vertex"):
        generate_from_arcs(vertices, [("a", "c", 3)])


def test_a_drawing_uses_the_attribute_pos_or_the_coordinates():
    graph = nx.Graph()
    graph.add_node("depot", pos=(0, 5))
    graph.add_node((1, 2))
    assert _positions(graph) == {"depot": (0, 5), (1, 2): (1, 2)}
    graph.add_node("shelf")
    with pytest.raises(ValueError, match="shelf.*no coordinates"):
        _positions(graph)


# ---- the check of the layout

def test_a_value_that_is_not_stated_is_none():
    parameters = LayoutParameters(n_aisles=2)
    assert parameters.dist_aisle is parameters.n_pick_locations is parameters.max_aisle_position is None
    assert parameters.cross_aisles == (0, None)


def _changed(change):
    parameters = replace(PARAMETERS, n_blocks=2)
    graph = generate_parallel_aisles(parameters)
    graph.add_edge("depot", (1, 0), weight=1)
    change(graph)
    return LayoutData(LayoutType.CONVENTIONAL, LayoutNetwork(graph, "depot", "depot"), parameters)


def _set(a, b, weight):
    return lambda graph: graph.edges[a, b].update(weight=weight)


@pytest.mark.parametrize(("change", "message"), [
    (lambda graph: graph.remove_node((2, 0)), r"aisle 2 has no node \(2, 0\) on the front cross aisle"),
    (lambda graph: graph.remove_node((3, 10)), r"aisle 3 has no node \(3, 10\) on the rear cross aisle"),
    (lambda graph: graph.remove_edge((2, 0), (3, 0)), "aisles 2 and 3 are not connected on the front cross aisle"),
    (lambda graph: graph.remove_edge((1, 10), (2, 10)), "aisles 1 and 2 are not connected on the rear cross aisle"),
    (_set((1, 0), (2, 0), 4), r"dist_aisle=5, but the graph has 4 from \(1, 0\) to \(2, 0\)"),
    (_set((1, 2), (1, 3), 4), "dist_pick_locations=2, but the graph has 4"),
    (_set((2, 5), (2, 6), 4), "dist_bottom_to_pick_location=1, but the graph has 4"),  # second block
    (_set((2, 4), (2, 5), 4), "dist_top_to_pick_location=1, but the graph has 4"),  # first block
    (lambda graph: graph.remove_edge((1, 2), (1, 3)), r"aisle 1 has no edge between \(1, 2\) and \(1, 3\)"),
    (lambda graph: graph.add_edges_from([((4, y), (4, y + 1)) for y in range(10)], weight=1),
     r"state 3 aisles with 1 lane\(s\) each, but the graph has 4"),
    (lambda graph: graph.add_weighted_edges_from([("packing", (1, 0), 1), ("packing", (3, 0), 1)]),
     r"from \(1, 0\) to \(3, 0\) is 10 on the front cross aisle, but the graph has a way of 2 through node 'packing'"),
])
def test_the_error_names_what_is_wrong_with_parallel_aisles(change, message):
    _changed(lambda graph: None)
    with pytest.raises(ValueError, match=message):
        _changed(change)


def test_the_type_of_the_layout_fits_the_parameters():
    network = _layout(PARAMETERS).layout_network
    with pytest.raises(ValueError, match="a conventional layout needs its parameters"):
        LayoutData(LayoutType.CONVENTIONAL, network)
    with pytest.raises(ValueError, match="an unconventional layout has no parameters"):
        LayoutData(LayoutType.UNCONVENTIONAL, network, PARAMETERS)
    with pytest.raises(ValueError, match="do not state n_pick_locations, max_aisle_position"):
        LayoutData(LayoutType.CONVENTIONAL, network, LayoutParameters(3))


def test_distances_that_differ_are_not_stated():
    parameters = replace(PARAMETERS, dist_aisle=None)
    graph = generate_parallel_aisles(PARAMETERS)
    for y in (0, 5):
        graph.edges[(1, y), (2, y)]["weight"] = 8
    LayoutData(LayoutType.CONVENTIONAL, LayoutNetwork(graph, (1, 0), (1, 0)), parameters)


def test_a_conventional_layout_can_have_further_nodes_with_names():
    def add_packing_station(graph):
        graph.add_edge("packing", (3, 0), weight=2)
        graph.add_edge("packing", (2, 3), weight=20)  # also next to a storage location

    layout = _changed(add_packing_station)
    assert layout.layout_network.distance_matrix.at["packing", (1, 0)] == 12
    route = SShapeRouting(**layout.router_arguments(), **FULL).solve(batch_at([(1, 2), (3, 7)])).route
    _check(layout, route, [(1, 2), (3, 7)])


def _two_lanes(lanes_per_aisle=2, dist_aisle=18850):
    """Two aisles with two lanes each: 3850 between the lanes of an aisle, 15000 to the next aisle."""
    graph = nx.Graph()
    for x in range(4):
        graph.add_weighted_edges_from([((x, 0), (x, 1), 2000), ((x, 1), (x, 2), 2000)])
    for y in (0, 2):
        graph.add_weighted_edges_from([((x, y), (x + 1, y), 15000 if x == 1 else 3850) for x in range(3)])
    parameters = LayoutParameters(2, 1, lanes_per_aisle=lanes_per_aisle, dist_aisle=dist_aisle)
    return LayoutData(LayoutType.CONVENTIONAL, LayoutNetwork(graph, (0, 0), (0, 0)), parameters)


def test_an_aisle_can_have_two_lanes():
    layout, nodes = _two_lanes(), [(1, 1), (2, 1)]
    _check(layout, UShapeRouting(**layout.router_arguments(), **FULL).solve(batch_at(nodes)).route, nodes)
    with pytest.raises(ValueError, match=r"state 2 aisles with 1 lane\(s\) each, but the graph has 4"):
        _two_lanes(lanes_per_aisle=1)
    for distance in (3850, 15000):
        with pytest.raises(ValueError, match=f"state dist_aisle={distance}, but the graph has 18850"):
            _two_lanes(dist_aisle=distance)
    with pytest.raises(ValueError, match="do not state the distance between the lanes"):
        generate_parallel_aisles(replace(PARAMETERS, lanes_per_aisle=2))


@pytest.mark.parametrize(("attributes", "message"), [
    ({}, "the edge from a to b has no weight"),
    ({"weight": -1}, "the edge from a to b has the weight -1"),
    ({"weight": float("nan")}, "the edge from a to b has the weight nan"),
    ({"weight": "3"}, "the edge from a to b has the weight '3'"),
])
def test_every_edge_needs_a_length(attributes, message):
    graph = nx.Graph([("a", "b", attributes)])
    with pytest.raises(ValueError, match=message):
        LayoutNetwork(graph, "a", "b")


def test_a_depot_can_lie_on_the_cross_aisle():
    graph = generate_parallel_aisles(PARAMETERS)
    graph.remove_edge((1, 0), (2, 0))
    graph.add_edge((1, 0), (1.5, 0), weight=2.5)
    graph.add_edge((1.5, 0), (2, 0), weight=2.5)
    LayoutData(LayoutType.CONVENTIONAL, LayoutNetwork(graph, (1.5, 0), (1.5, 0)), PARAMETERS)


@pytest.mark.parametrize("name", ["start", "end"])
def test_the_depot_is_not_a_shortcut_between_the_aisles(name):
    graph = generate_parallel_aisles(PARAMETERS)
    for node in ("start", "end"):
        graph.add_edge(node, (1, 0), weight=1)
    graph.add_edge(name, (3, 0), weight=1)
    with pytest.raises(ValueError, match=(
            rf"from \(1, 0\) to \(3, 0\) is 10 on the front cross aisle, but the graph has a way of 2 "
            rf"through the {name}. Use a directed graph with one-way edges")):
        LayoutData(LayoutType.CONVENTIONAL, LayoutNetwork(graph, "start", "end"), PARAMETERS)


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
    layout = replace(_layout(PARAMETERS), graph_data=replace(PARAMETERS, dist_aisle=None))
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


# ---- valid tours for every layout with parallel aisles

HEURISTICS = [SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting, NearestNeighbourhoodRouting]


def _check(layout, route, nodes):
    """The tour leads from the start to the end, contains every pick and is as long as its distance."""
    network = layout.layout_network
    distance = network.distance_matrix.at
    assert (route.path[0], route.path[-1]) == (network.start_node, network.end_node)
    assert sorted(route.pick_nodes) == sorted(nodes)
    assert set(nodes) <= set(route.path)
    assert sum(distance[a, b] for a, b in pairwise(route.path)) == pytest.approx(route.distance)
    stops = [network.start_node, *route.pick_nodes, network.end_node]
    assert route.distance >= sum(distance[a, b] for a, b in pairwise(stops)) - 1e-9


@pytest.mark.parametrize("router", [*HEURISTICS, UShapeRouting])
@pytest.mark.parametrize("n_blocks", [1, 3])
@pytest.mark.parametrize("rear", [False, True])
@pytest.mark.parametrize(("start", "end"), [(1, 1), (2, 2), (4, 4), (1, 4), (3, 1)])
@pytest.mark.parametrize("dist_top", [1, 2.5])
def test_every_heuristic_returns_a_valid_tour(router, n_blocks, rear, start, end, dist_top):
    parameters = LayoutParameters(
        n_aisles=4, n_pick_locations=5, n_blocks=n_blocks, dist_aisle=3, dist_pick_locations=2,
        dist_bottom_to_pick_location=1, dist_top_to_pick_location=dist_top)
    y = parameters.cross_aisles[1] if rear else 0
    layout = _layout(parameters, (start, y), (end, y))
    locations = [(a, b) for a in range(1, 5) for b in range(parameters.cross_aisles[1]) if b % 6]
    rng = random.Random(n_blocks)
    for n_picks in (1, 1, 2, 3, 5, 8, 12):
        nodes = rng.sample(locations, n_picks)
        _check(layout, router(**layout.router_arguments(), **FULL).solve(batch_at(nodes)).route, nodes)


@pytest.mark.parametrize("router", [*HEURISTICS, UShapeRouting])
def test_a_picker_can_start_and_end_at_any_aisle(router):
    layout, nodes = start_at_any_aisle(), [(3, 4), (4, 1), (3, 2)]
    assert layout.layout_network.distance_matrix.at[(1, 0), (4, 0)] == 9
    _check(layout, router(**layout.router_arguments(), **FULL).solve(batch_at(nodes)).route, nodes)


def test_the_exact_tour_starts_and_ends_at_the_best_aisle():
    layout, nodes = start_at_any_aisle(), [(3, 4), (4, 1), (3, 2)]
    route = ExactTSPRoutingDistance(**layout.router_arguments(), **FULL).solve(batch_at(nodes)).route
    _check(layout, route, nodes)
    assert route.distance == 4 + 4 + 3 + 1 + 1  # aisle 3 up and down, then aisle 4


def test_the_example_with_two_blocks_uses_the_shared_cross_aisle():
    assert two_blocks().layout_network.distance_matrix.at[(1, 2), (3, 4)] == 1 + 6 + 1
