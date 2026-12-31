import copy
from collections import Counter

import networkx as nx
import pandas as pd
import pytest
from example_warehouse import START, Warehouse
from layouts import two_blocks

from ware_ops_algos.algorithms import (
    GreedyItemAssignment, MinMaxItemAssignment, MinMinItemAssignment, NearestNeighborItemAssignment,
    NearestNeighborRouting, SinglePosItemAssignment,
)
from ware_ops_algos.domain_models import (
    LayoutData, LayoutNetwork, LayoutType, Location, Order, OrderPosition, Stock, StorageLocations, StorageType,
)

ASSIGNMENTS = pytest.mark.parametrize("assignment", [
    GreedyItemAssignment, NearestNeighborItemAssignment, MinMinItemAssignment, MinMaxItemAssignment,
    SinglePosItemAssignment])
NODES = [(0, 0), (1, 1), (1, 2)]


def _solver(assignment, amounts):
    """An article with these amounts at two locations."""
    storage = StorageLocations(StorageType.SCATTERED, [
        Stock(Location(node), article_id=7, amount=amount) for node, amount in zip(NODES[1:], amounts)])
    distances = pd.DataFrame([[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in NODES] for a in NODES])
    distances.index = distances.columns = pd.Index(NODES, tupleize_cols=False)
    graph = nx.Graph()
    graph.add_nodes_from(NODES)
    options = {
        GreedyItemAssignment: {},
        SinglePosItemAssignment: dict(
            routing_class=NearestNeighborRouting,
            layout=LayoutData(LayoutType.UNCONVENTIONAL, LayoutNetwork(graph, (0, 0), (0, 0), distances))),
    }.get(assignment, dict(distance_matrix=distances, start_node=(0, 0)))
    return assignment(storage, **options)


def _order(order_id, *amounts):
    return Order(order_id=order_id, order_positions=[
        OrderPosition(order_id=order_id, article_id=7, amount=amount) for amount in amounts])


def _assign(assignment, *amounts):
    """One order, and 4 pieces at each of two locations."""
    return _solver(assignment, (4, 4)).solve([_order(1, *amounts)]).warehouse_orders[0].pick_positions


@ASSIGNMENTS
def test_missing_stock_is_an_error(assignment):
    assert sum(pick.amount for pick in _assign(assignment, 8)) == 8
    with pytest.raises(RuntimeError, match="The orders need 9 of article 7, but only 8 are in stock"):
        _assign(assignment, 9)


def test_single_position_picks_from_two_identical_stock_entries():
    """The left and the right shelf of an aisle hold one piece each."""
    warehouse = Warehouse(2, 3)
    storage = StorageLocations(StorageType.SCATTERED, [
        Stock(Location((2, 2)), article_id=1, amount=1) for _ in range(2)])
    order = Order(order_id=1, order_positions=[OrderPosition(1, 1, 2)])
    picks = SinglePosItemAssignment(
        storage, NearestNeighborRouting, warehouse.layout).solve([order]).warehouse_orders[0].pick_positions
    assert [(pick.pick_node, pick.amount) for pick in picks] == [((2, 2), 1), ((2, 2), 1)]


@ASSIGNMENTS
@pytest.mark.parametrize("amounts", [(3, 2), (2, 3), (4, 4)])
def test_an_article_listed_twice_is_added_up(assignment, amounts):
    picks = _assign(assignment, *amounts)
    assert sum(pick.amount for pick in picks) == sum(amounts)
    for node in NODES[1:]:
        assert sum(pick.amount for pick in picks if pick.pick_node == node) <= 4
    with pytest.raises(RuntimeError, match="The orders need 9 of article 7, but only 8 are in stock"):
        _assign(assignment, 4, 5)


@pytest.mark.parametrize("articles", [(1, 2), (2, 1)])
def test_nearest_neighbor_goes_to_the_nearest_article_of_the_order(articles):
    """From the start it is 6 to (1, 5), 7 to (4, 3) and 8 to (1, 7)."""
    warehouse = Warehouse(4, 8)
    storage = StorageLocations(StorageType.SCATTERED, [
        Stock(Location((4, 3)), article_id=1, amount=1), Stock(Location((1, 7)), article_id=1, amount=1),
        Stock(Location((1, 5)), article_id=2, amount=1)])
    order = Order(order_id=1, order_positions=[OrderPosition(1, article, 1) for article in articles])
    picks = NearestNeighborItemAssignment(
        storage, warehouse.matrix, START).solve([order]).warehouse_orders[0].pick_positions
    tour = [START, *(pick.pick_node for pick in picks), START]
    assert tour == [START, (1, 5), (1, 7), START]
    assert sum(map(warehouse.distance, tour, tour[1:])) == 16


@ASSIGNMENTS
@pytest.mark.parametrize("stock", [(3, 2), (2, 3)])
@pytest.mark.parametrize("amounts", [(3, 2), (2, 3), (1, 1, 3)])
def test_orders_share_the_stock(assignment, stock, amounts):
    solver = _solver(assignment, stock)
    orders = [_order(number, amount) for number, amount in enumerate(amounts)]
    before = copy.deepcopy((solver.storage_locations, orders))
    first = solver.solve(orders).warehouse_orders
    assert [sum(pick.amount for pick in order.pick_positions) for order in first] == list(amounts)
    taken = Counter()
    for order in first:
        for pick in order.pick_positions:
            assert pick.amount > 0
            taken[pick.pick_node] += pick.amount
    assert taken == dict(zip(NODES[1:], stock))
    # Nothing that was passed in changes, so a second call gives the same result.
    assert (solver.storage_locations, orders) == before
    assert solver.solve(orders).warehouse_orders == first


@ASSIGNMENTS
def test_missing_stock_of_all_orders_is_an_error(assignment):
    with pytest.raises(RuntimeError, match="The orders need 6 of article 7, but only 5 are in stock"):
        _solver(assignment, (3, 2)).solve([_order(1, 3), _order(2, 3)])
    unknown = Order(order_id=1, order_positions=[OrderPosition(1, 8, 1)])
    with pytest.raises(RuntimeError, match="The orders need 1 of article 8, but only 0 are in stock"):
        _solver(assignment, (3, 2)).solve([unknown])


def test_greedy_uses_the_current_stock():
    """After the first order, 3 pieces are left at the first location and 4 at the second."""
    first, second = _solver(GreedyItemAssignment, (5, 4)).solve([_order(1, 2), _order(2, 1)]).warehouse_orders
    assert [(pick.pick_node, pick.amount) for pick in first.pick_positions] == [((1, 1), 2)]
    assert [(pick.pick_node, pick.amount) for pick in second.pick_positions] == [((1, 2), 1)]


@pytest.mark.parametrize(("assignment", "node"), [
    (SinglePosItemAssignment, (2, 2)), (MinMaxItemAssignment, (2, 2)), (MinMinItemAssignment, (2, 1))])
def test_the_ways_through_the_cross_aisle_in_the_middle_count(assignment, node):
    """Article 1 is only at (1, 2). From there it is 5 to (2, 2) through the middle and 7 to (2, 1).
    From the start it is 4 to (2, 2) and 2 to (2, 1)."""
    layout = two_blocks()
    network, distance = layout.layout_network, layout.layout_network.distance_matrix.at
    assert [distance[a, b] for a in ((1, 2), network.start_node) for b in ((2, 2), (2, 1))] == [5, 7, 4, 2]
    storage = StorageLocations(StorageType.SCATTERED, [
        Stock(Location(place), article_id, 1) for place, article_id in (((1, 2), 1), ((2, 2), 2), ((2, 1), 2))])
    options = (dict(routing_class=NearestNeighborRouting, layout=layout) if assignment is SinglePosItemAssignment
               else dict(distance_matrix=network.distance_matrix, start_node=network.start_node))
    order = Order(order_id=1, order_positions=[OrderPosition(1, 1, 1), OrderPosition(1, 2, 1)])
    picks = assignment(storage, **options).solve([order]).warehouse_orders[0].pick_positions
    assert {pick.article_id: pick.pick_node for pick in picks} == {1: (1, 2), 2: node}
