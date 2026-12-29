import copy
from collections import Counter

import pandas as pd
import pytest
from example_warehouse import START, Warehouse

from ware_ops_algos.algorithms import (
    GreedyItemAssignment, MinMaxItemAssignment, MinMinItemAssignment, NearestNeighborItemAssignment,
    NearestNeighbourhoodRouting, SinglePositionItemAssignment,
)
from ware_ops_algos.domain_models import Location, Order, OrderPosition, StorageLocations, StorageType

ASSIGNMENTS = pytest.mark.parametrize("assignment", [
    GreedyItemAssignment, NearestNeighborItemAssignment, MinMinItemAssignment, MinMaxItemAssignment,
    SinglePositionItemAssignment])
NODES = [(0, 0), (1, 1), (1, 2)]


def _solver(assignment, amounts):
    """An article with these amounts at two locations."""
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=x, y=y, article_id=7, amount=amount) for (x, y), amount in zip(NODES[1:], amounts)])
    storage.build_article_location_mapping()
    distances = pd.DataFrame([[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in NODES] for a in NODES])
    distances.index = distances.columns = pd.Index(NODES, tupleize_cols=False)
    options = {
        GreedyItemAssignment: {},
        SinglePositionItemAssignment: dict(
            distance_matrix=distances, routing_class=NearestNeighbourhoodRouting,
            routing_class_kwargs=dict(
                start_node=(0, 0), end_node=(0, 0), closest_node_to_start=(0, 0),
                min_aisle_position=0, max_aisle_position=3, distance_matrix=distances,
                predecessor_matrix=None, picker=[])),
    }.get(assignment, dict(distance_matrix=distances, start_node=(0, 0)))
    return assignment(storage, **options)


def _order(order_id, *amounts):
    return Order(order_id=order_id, order_positions=[
        OrderPosition(order_number=order_id, article_id=7, amount=amount) for amount in amounts])


def _assign(assignment, *amounts):
    """One order, and 4 pieces at each of two locations."""
    return _solver(assignment, (4, 4)).solve([_order(1, *amounts)]).resolved_orders[0].pick_positions


@ASSIGNMENTS
def test_missing_stock_is_an_error(assignment):
    assert sum(pick.in_store for pick in _assign(assignment, 8)) == 8
    with pytest.raises(RuntimeError, match="The orders need 9 of article 7, but only 8 are in stock"):
        _assign(assignment, 9)


def test_single_position_picks_from_two_identical_storage_records():
    """The left and the right shelf of an aisle hold one piece each."""
    warehouse = Warehouse(2, 3)
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=2, y=2, article_id=1, amount=1) for _ in range(2)])
    storage.build_article_location_mapping()
    order = Order(order_id=1, order_positions=[OrderPosition(1, 1, 2)])
    picks = SinglePositionItemAssignment(
        storage, warehouse.arguments["distance_matrix"], routing_class=NearestNeighbourhoodRouting,
        routing_class_kwargs=warehouse.arguments).solve([order]).resolved_orders[0].pick_positions
    assert [(pick.pick_node, pick.in_store) for pick in picks] == [((2, 2), 1), ((2, 2), 1)]


@ASSIGNMENTS
@pytest.mark.parametrize("amounts", [(3, 2), (2, 3), (4, 4)])
def test_an_article_listed_twice_is_added_up(assignment, amounts):
    picks = _assign(assignment, *amounts)
    assert sum(pick.in_store for pick in picks) == sum(amounts)
    for node in NODES[1:]:
        assert sum(pick.in_store for pick in picks if pick.pick_node == node) <= 4
    with pytest.raises(RuntimeError, match="The orders need 9 of article 7, but only 8 are in stock"):
        _assign(assignment, 4, 5)


@pytest.mark.parametrize("articles", [(1, 2), (2, 1)])
def test_nearest_neighbor_goes_to_the_nearest_article_of_the_order(articles):
    """From the start it is 6 to (1, 5), 7 to (4, 3) and 8 to (1, 7)."""
    warehouse = Warehouse(4, 8)
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=4, y=3, article_id=1, amount=1), Location(x=1, y=7, article_id=1, amount=1),
        Location(x=1, y=5, article_id=2, amount=1)])
    storage.build_article_location_mapping()
    order = Order(order_id=1, order_positions=[OrderPosition(1, article, 1) for article in articles])
    picks = NearestNeighborItemAssignment(
        storage, warehouse.arguments["distance_matrix"], START).solve([order]).resolved_orders[0].pick_positions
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
    first = solver.solve(orders).resolved_orders
    assert [sum(pick.in_store for pick in order.pick_positions) for order in first] == list(amounts)
    taken = Counter()
    for order in first:
        for pick in order.pick_positions:
            assert pick.in_store > 0
            taken[pick.pick_node] += pick.in_store
    assert taken == dict(zip(NODES[1:], stock))
    # Nothing that was passed in changes, so a second call gives the same result.
    assert (solver.storage_locations, orders) == before
    assert solver.solve(orders).resolved_orders == first


@ASSIGNMENTS
def test_missing_stock_of_all_orders_is_an_error(assignment):
    with pytest.raises(RuntimeError, match="The orders need 6 of article 7, but only 5 are in stock"):
        _solver(assignment, (3, 2)).solve([_order(1, 3), _order(2, 3)])
    unknown = Order(order_id=1, order_positions=[OrderPosition(1, 8, 1)])
    with pytest.raises(RuntimeError, match="The orders need 1 of article 8, but only 0 are in stock"):
        _solver(assignment, (3, 2)).solve([unknown])


def test_greedy_uses_the_current_stock():
    """After the first order, 3 pieces are left at the first location and 4 at the second."""
    first, second = _solver(GreedyItemAssignment, (5, 4)).solve([_order(1, 2), _order(2, 1)]).resolved_orders
    assert [(pick.pick_node, pick.in_store) for pick in first.pick_positions] == [((1, 1), 2)]
    assert [(pick.pick_node, pick.in_store) for pick in second.pick_positions] == [((1, 2), 1)]
