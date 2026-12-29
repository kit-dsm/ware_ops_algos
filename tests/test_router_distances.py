"""Router distances against distances computed without the routers."""

import random
from itertools import permutations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from ware_ops_algos.algorithms import (
    LargestGapRouting, MidpointRouting, PickPosition, RatliffRosenthalRouting, ReturnRouting,
)
from ware_ops_algos.domain_models import Resource

START = (1, -1)


class Warehouse:
    """Parallel aisles with a cross aisle at the front (0) and at the rear."""

    def __init__(self, n_aisles, n_locations, dist_aisle=1, dist_pick_locations=1):
        rear = n_locations + 1
        graph = nx.Graph()
        graph.add_edge(START, (1, 0), weight=1)
        for aisle in range(1, n_aisles + 1):
            for y in range(rear):
                graph.add_edge((aisle, y), (aisle, y + 1),
                               weight=1 if y in (0, n_locations) else dist_pick_locations)
            if aisle < n_aisles:
                for y in (0, rear):
                    graph.add_edge((aisle, y), (aisle + 1, y), weight=dist_aisle)
        nodes = list(graph.nodes)
        matrix = pd.DataFrame(nx.floyd_warshall_numpy(graph, nodelist=nodes))
        matrix.index = matrix.columns = pd.MultiIndex.from_tuples(nodes)
        index = {node: i for i, node in enumerate(nodes)}
        predecessors, _ = nx.floyd_warshall_predecessor_and_distance(graph)
        predecessor_matrix = np.full((len(nodes), len(nodes)), -1)
        for source, row in predecessors.items():
            for target, node in row.items():
                predecessor_matrix[index[source], index[target]] = index[node]

        self.locations = [(a, y) for a in range(1, n_aisles + 1) for y in range(1, rear)]
        self.arguments = dict(
            start_node=START, end_node=START, closest_node_to_start=(1, 0),
            min_aisle_position=0, max_aisle_position=rear, distance_matrix=matrix,
            predecessor_matrix=predecessor_matrix, node_list=nodes, node_to_idx=index,
            idx_to_node=dict(enumerate(nodes)), picker=[Resource(id=0)],
        )
        self.aisles = dict(
            n_aisles=n_aisles, n_pick_locations=n_locations, dist_aisle=dist_aisle,
            dist_pick_locations=dist_pick_locations, dist_aisle_location=1, dist_start=1, dist_end=1,
        )
        self._distance = matrix.values, index

    def distance(self, a, b):
        values, index = self._distance
        return values[index[a], index[b]]

    def route(self, router, nodes, **arguments):
        picks = [PickPosition(order_number=1, article_id=i, amount=1, pick_node=node, in_store=1)
                 for i, node in enumerate(nodes)]
        return router(**self.arguments, **arguments).solve(picks).route


def _instance(seed):
    rng = random.Random(seed)
    warehouse = Warehouse(rng.randint(1, 5), rng.randint(2, 9),
                          dist_aisle=rng.choice([1, 2.5, 5]), dist_pick_locations=rng.choice([0.5, 1, 2]))
    return warehouse, rng.sample(warehouse.locations, min(len(warehouse.locations), rng.randint(1, 5)))


@pytest.mark.parametrize("seed", range(60))
def test_ratliff_rosenthal_finds_the_shortest_tour(seed):
    warehouse, nodes = _instance(seed)
    shortest = min(sum(map(warehouse.distance, (START, *order), (*order, START)))
                   for order in permutations(nodes))
    route = warehouse.route(RatliffRosenthalRouting, nodes, **warehouse.aisles)
    assert route.distance == pytest.approx(shortest)


@pytest.mark.parametrize("seed", range(60))
def test_ratliff_rosenthal_tour_is_as_long_as_the_distance(seed):
    warehouse, nodes = _instance(seed)
    route = warehouse.route(RatliffRosenthalRouting, nodes, gen_tour=True, gen_item_sequence=True,
                            **warehouse.aisles)
    assert route.route[0] == route.route[-1] == START
    assert sum(map(warehouse.distance, route.route, route.route[1:])) == pytest.approx(route.distance)
    assert set(nodes) <= set(route.route)
    assert sorted(route.item_sequence) == sorted(nodes)


def test_ratliff_rosenthal_uses_the_distance_between_locations():
    # Aisle 2 is left at the front and at the rear, which skips 4 * 2 between its picks.
    warehouse = Warehouse(3, 5, dist_pick_locations=2)
    route = warehouse.route(RatliffRosenthalRouting, [(1, 2), (2, 1), (2, 5), (3, 3)], **warehouse.aisles)
    assert route.distance == 30


@pytest.mark.parametrize("seed", range(60))
def test_return_routing_enters_and_leaves_every_aisle_at_the_front(seed):
    warehouse, nodes = _instance(seed)
    last = {aisle: max(y for a, y in nodes if a == aisle) for aisle, _ in nodes}
    distance = 2 * warehouse.distance(START, (max(last), 0)) + sum(
        2 * warehouse.distance((aisle, 0), (aisle, y)) for aisle, y in last.items())
    assert warehouse.route(ReturnRouting, nodes).distance == pytest.approx(distance)


def test_return_routing_does_not_walk_back_and_forth_in_the_last_aisle():
    nodes = [(2, 5), (4, 3), (6, 4), (6, 9)]
    route = Warehouse(6, 16).route(ReturnRouting, nodes, gen_item_sequence=True)
    assert route.distance == 46
    assert route.item_sequence == nodes


@pytest.mark.parametrize("seed", range(60))
def test_midpoint_routing_walks_through_two_aisles_only_for_picks_in_the_rear_half(seed):
    warehouse, nodes = _instance(seed)
    aisles = {}
    for aisle, y in nodes:
        aisles.setdefault(aisle, []).append(y)
    rear = warehouse.arguments["max_aisle_position"]
    first, *between, last = sorted(aisles) if len(aisles) > 1 else (*aisles, *aisles)
    distance = 2 * warehouse.distance(START, (last, 0))
    if first == last:
        distance += 2 * warehouse.distance((last, 0), (last, max(aisles[last])))
    elif all(y <= rear / 2 for _, y in nodes):
        between = sorted(aisles)
    else:
        distance += 2 * warehouse.distance((first, 0), (first, rear))
    for aisle in between:
        front = [y for y in aisles[aisle] if y <= rear / 2]
        back = [y for y in aisles[aisle] if y > rear / 2]
        distance += 2 * warehouse.distance((aisle, 0), (aisle, max(front, default=0)))
        distance += 2 * warehouse.distance((aisle, rear), (aisle, min(back, default=rear)))
    assert warehouse.route(MidpointRouting, nodes).distance == pytest.approx(distance)


@pytest.mark.parametrize(("n_locations", "y"), [(4, 2), (5, 3)])
def test_midpoint_routing_picks_up_to_the_middle_from_the_front(n_locations, y):
    # Location 2 of 4 is just before the middle, location 3 of 5 is exactly in the middle.
    # With (2, 1) in the same aisle, picking y from the rear would be longer.
    nodes = [(1, 1), (2, 1), (2, y), (3, n_locations)]
    route = Warehouse(3, n_locations).route(MidpointRouting, nodes)
    assert route.distance == 2 * (1 + 2) + 2 * (n_locations + 1) + 2 * y


@pytest.mark.parametrize(("warehouse", "nodes", "distance"), [
    (Warehouse(4, 10), [(1, 2), (4, 2)], 16),
    # The picks of MinMin item assignment in unit_F10_m5_C60_a3_36. The file has no way to the depot.
    (Warehouse(5, 60, dist_aisle=3), [(1, 7), (1, 2), (2, 2)], 24 + 2),
])
def test_midpoint_routing_turns_around_if_nothing_is_picked_in_the_rear_half(warehouse, nodes, distance):
    route = warehouse.route(MidpointRouting, nodes, gen_tour=True, gen_item_sequence=True)
    assert route.distance == distance
    assert max(y for _, y in route.route) == max(y for _, y in nodes)
    assert set(route.item_sequence) == set(nodes)


def test_largest_gap_compares_distances_and_not_positions():
    # Aisle 2 has 1 between its picks and 1.5 to the rear, so both are picked from the front.
    warehouse = Warehouse(3, 4, dist_pick_locations=0.5)
    route = warehouse.route(LargestGapRouting, [(1, 1), (2, 1), (2, 3), (3, 1)])
    around = 2 * (1 + 2 + 3.5)
    assert route.distance == around + 2 * 2


@pytest.mark.parametrize("router", [ReturnRouting, MidpointRouting, LargestGapRouting])
@pytest.mark.parametrize("seed", range(20))
def test_aisles_do_not_have_to_start_at_0(router, seed):
    warehouse, nodes = _instance(seed)
    distance = warehouse.route(router, nodes).distance

    def move(node):
        return node[0], node[1] + 10

    arguments = warehouse.arguments
    matrix = arguments["distance_matrix"]
    matrix.index = matrix.columns = pd.MultiIndex.from_tuples(map(move, matrix.index))
    for name in ("start_node", "end_node", "closest_node_to_start"):
        arguments[name] = move(arguments[name])
    for name in ("min_aisle_position", "max_aisle_position"):
        arguments[name] += 10
    arguments["node_list"] = list(map(move, arguments["node_list"]))
    arguments["node_to_idx"] = {move(node): i for node, i in arguments["node_to_idx"].items()}
    arguments["idx_to_node"] = dict(enumerate(arguments["node_list"]))
    assert warehouse.route(router, map(move, nodes)).distance == pytest.approx(distance)
