import pandas as pd
import pytest

from ware_ops_algos.algorithms import (
    EDDScheduling, GreedyItemAssignment, MinMinItemAssignment, NearestNeighborItemAssignment,
    build_jobs,
)
from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, PickPosition, Route, WarehouseOrder,
)
from ware_ops_algos.domain_models import (
    Location, Order, OrderPosition, Resource, Resources, ResourceType, StorageLocations,
    StorageType,
)

NODES = [(0, 0), (1, 0), (2, 0)]
DISTANCES = pd.DataFrame([[0, 1, 2], [1, 0, 1], [2, 1, 0]], index=NODES, columns=NODES)


def _storage(finite_stock):
    storage = StorageLocations(StorageType.SCATTERED,
                               [Location(1, 0, 7, 1), Location(2, 0, 7, 1)],
                               finite_stock=finite_stock)
    storage.build_article_location_mapping()
    return storage


def _orders(n):
    return [Order(order_id=i, order_positions=[OrderPosition(i, 7, 1)]) for i in range(1, n + 1)]


def _assigners(storage):
    return [GreedyItemAssignment(storage),
            NearestNeighborItemAssignment(storage, DISTANCES),
            MinMinItemAssignment(storage, DISTANCES, start_node=(0, 0))]


def test_finite_stock_is_shared_by_orders_and_restored_per_run():
    storage = _storage(finite_stock=True)
    for assigner in _assigners(storage):
        for _ in range(2):
            nodes = [o.pick_positions[0].pick_node
                     for o in assigner.solve(_orders(2)).resolved_orders]
            assert sorted(nodes) == [(1, 0), (2, 0)]
        with pytest.raises(RuntimeError, match="Insufficient stock"):
            assigner.solve(_orders(3))
    assert [loc.amount for loc in storage.locations] == [1, 1]


def test_descriptive_amounts_are_not_depleted():
    storage = _storage(finite_stock=False)
    for assigner in _assigners(storage):
        resolved = assigner.solve(_orders(3)).resolved_orders
        assert all(len(order.pick_positions) == 1 for order in resolved)


def _route(units, distance=12.0, due_date=100.0):
    order = WarehouseOrder(order_id=1, due_date=due_date, order_date=0.0,
                           pick_positions=(PickPosition(1, 7, units, (1, 0), units),))
    return Route(distance=distance, item_sequence=[(1, 0)], batch=BatchObject(0, [order]))


def test_jobs_use_units_and_the_assigned_pickers_profile():
    slow = Resource(id=1, speed=1.0, time_per_pick=10.0, tour_setup_time=5.0)
    fast = Resource(id=2, speed=2.0, time_per_pick=2.0, tour_setup_time=7.0)
    resources = Resources(ResourceType.HUMAN, [slow, fast])
    jobs = build_jobs([_route(3), _route(3)], resources)
    scheduled = EDDScheduling(resources).solve(jobs).jobs
    # fast: 7 + 12/2 + 2*3 = 19 beats slow: 5 + 12 + 10*3 = 47; the second
    # job still finishes earlier on the fast picker (19 + 19 = 38 < 47).
    assert [(j.picker_id, j.start_time, j.end_time) for j in scheduled] == [
        (2, 0.0, 19.0), (2, 19.0, 38.0)]
    assert [j.job.processing_time for j in scheduled] == [12.0, 12.0]


def test_identical_pickers_keep_earliest_free_assignment():
    pickers = [Resource(id=i, speed=1.0, time_per_pick=1.0, tour_setup_time=2.0)
               for i in range(2)]
    resources = Resources(ResourceType.HUMAN, pickers)
    scheduled = EDDScheduling(resources).solve(build_jobs([_route(1)] * 3, resources)).jobs
    assert [(j.picker_id, j.start_time, j.end_time) for j in scheduled] == [
        (0, 0.0, 15.0), (1, 0.0, 15.0), (0, 15.0, 30.0)]
