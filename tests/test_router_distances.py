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


def test_midpoint_routing_picks_before_the_middle_from_the_front():
    # The aisle is 5 long, so location 2 is 2 from the front and 3 from the rear.
    route = Warehouse(3, 4).route(MidpointRouting, [(1, 1), (2, 2), (3, 1)])
    assert route.distance == 2 * (1 + 2) + 2 * (1 + 2 + 1)


def test_largest_gap_compares_distances_and_not_positions():
    # Aisle 2 has 1 between its picks and 1.5 to the rear, so both are picked from the front.
    warehouse = Warehouse(3, 4, dist_pick_locations=0.5)
    route = warehouse.route(LargestGapRouting, [(1, 1), (2, 1), (2, 3), (3, 1)])
    around = 2 * (1 + 2 + 3.5)
    assert route.distance == around + 2 * 2
