"""Router distances against distances computed without the routers."""

import random
from itertools import permutations

import pandas as pd
import pytest
from example_warehouse import START, Warehouse

from ware_ops_algos.algorithms import (
    ExactTSPRouting, ExactTSPRoutingDistanceWithWeightPrecedence, LargestGapRouting,
    MidpointRouting, NearestNeighbourhoodRouting, RatliffRosenthalRouting, ReturnRouting,
    SShapeRouting,
)
from ware_ops_algos.domain_models import Article
from ware_ops_algos.utils.fingerprint import inheritors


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


@pytest.mark.parametrize("router", sorted(inheritors(ExactTSPRouting), key=lambda cls: cls.__name__))
def test_all_methods_with_gurobi_find_the_shortest_tour(router):
    warehouse = Warehouse(4, 6, dist_aisle=2.5)
    nodes = [(1, 5), (2, 2), (3, 6), (4, 1), (4, 4)]
    arguments = {"gen_tour": False, "gen_item_sequence": False}
    if router is ExactTSPRoutingDistanceWithWeightPrecedence:
        arguments["articles"] = [Article(i, weight=1) for i in range(len(nodes))]  # no order needed
    shortest = warehouse.route(RatliffRosenthalRouting, nodes, **warehouse.aisles).distance
    assert warehouse.route(router, nodes, **arguments).distance == pytest.approx(shortest)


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


HEURISTICS = [SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting, NearestNeighbourhoodRouting]


@pytest.mark.parametrize("router", HEURISTICS)
@pytest.mark.parametrize("start_aisle", [1, 3, 4])
def test_one_aisle_with_picks_is_left_where_it_was_entered(router, start_aisle):
    warehouse = Warehouse(4, 10, start_aisle=start_aisle)
    route = warehouse.route(router, [(3, 2), (3, 9)], gen_tour=True)
    assert route.distance == 2 * (1 + abs(3 - start_aisle) + 9)
    assert max(y for _, y in route.route) == 9


def test_largest_gap_turns_around_if_nothing_is_picked_in_the_rear_half():
    # The pick at 3 of 5 is exactly in the middle.
    route = Warehouse(4, 5).route(LargestGapRouting, [(1, 2), (2, 3), (4, 2)], gen_tour=True)
    assert route.distance == 2 * (1 + 3) + 2 * (2 + 3 + 2)
    assert max(y for _, y in route.route) == 3


@pytest.mark.parametrize(("router", "distance"), [
    (SShapeRouting, 2 + 2 + 11 + 1 + 11 + 2 + 2 * 9 + 1),  # 3 to 1, up, down, to 4 and back
    (ReturnRouting, 2 + 2 * 3 + 2 * (9 + 2 + 9)),
    (MidpointRouting, 2 + 1 + 2 * 2 + 2 + 11 + 3 + 11 + 2),  # 3 to 2, to 4, up, to 1, down, to 3
    (LargestGapRouting, 2 + 1 + 2 * 2 + 2 + 11 + 3 + 11 + 2),
])
def test_start_point_not_at_the_first_aisle(router, distance):
    warehouse = Warehouse(4, 10, start_aisle=3)
    route = warehouse.route(router, [(1, 9), (2, 2), (4, 9)], gen_tour=True)
    assert route.route[0] == route.route[-1] == (3, -1)
    assert route.distance == distance
