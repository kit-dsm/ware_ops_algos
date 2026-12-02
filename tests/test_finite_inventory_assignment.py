"""Finite location stock must be shared across orders, not reused per order."""

import pytest
import pandas as pd

from ware_ops_algos.algorithms import GreedyItemAssignment, NearestNeighborItemAssignment
from ware_ops_algos.domain_models import Location, Order, OrderPosition, StorageLocations, StorageType


def _orders():
    return [Order(order_id=number, order_positions=[
        OrderPosition(order_number=number, article_id=1, amount=1),
    ]) for number in (1, 2)]


def test_greedy_assignment_consumes_stock_across_orders():
    storage = StorageLocations(StorageType.SCATTERED, [
        Location(x=1, y=0, article_id=1, amount=1),
        Location(x=2, y=0, article_id=1, amount=1),
    ])
    storage.build_article_location_mapping()
    assigner = GreedyItemAssignment(storage)

    for _ in range(2):
        solution = assigner.solve(_orders())
        assert [order.pick_positions[0].pick_node for order in solution.resolved_orders] == [
            (1, 0), (2, 0),
        ]
    assert [location.amount for location in storage.locations] == [1, 1]


def test_greedy_assignment_rejects_insufficient_stock():
    storage = StorageLocations(StorageType.SCATTERED, [
        Location(x=1, y=0, article_id=1, amount=1),
    ])
    storage.build_article_location_mapping()
    with pytest.raises(RuntimeError, match="Insufficient inventory"):
        GreedyItemAssignment(storage).solve(_orders())


def test_nearest_neighbor_consumes_stock_across_orders():
    storage = StorageLocations(StorageType.SCATTERED, [
        Location(x=1, y=0, article_id=1, amount=1),
        Location(x=2, y=0, article_id=1, amount=1),
    ])
    storage.build_article_location_mapping()
    nodes = [(0, 0), (1, 0), (2, 0)]
    distances = pd.DataFrame(
        [[0, 1, 2], [1, 0, 1], [2, 1, 0]], index=nodes, columns=nodes,
    )
    assigner = NearestNeighborItemAssignment(storage, distances)
    for _ in range(2):
        solution = assigner.solve(_orders())
        assert [order.pick_positions[0].pick_node
                for order in solution.resolved_orders] == [(1, 0), (2, 0)]
