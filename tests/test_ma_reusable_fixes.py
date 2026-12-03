import pandas as pd
import pytest

from ware_ops_algos.algorithms import GreedyItemAssignment, NearestNeighborItemAssignment
from ware_ops_algos.algorithms.algorithm_interfaces import BatchObject, PickPosition, Route, WarehouseOrder
from ware_ops_algos.algorithms.scheduling.scheduling import _processing_time, build_jobs, EDDScheduling
from ware_ops_algos.domain_models import (
    Location, Order, OrderPosition, Resource, Resources, ResourceType,
    StorageLocations, StorageType,
)


def test_finite_stock_is_shared_across_orders_and_reset_between_runs():
    locations = StorageLocations(StorageType.SCATTERED, [
        Location(1, 0, 1, 1), Location(2, 0, 1, 1),
    ])
    locations.build_article_location_mapping()
    nodes = [(0, 0), (1, 0), (2, 0)]
    distances = pd.DataFrame([[0, 1, 2], [1, 0, 1], [2, 1, 0]],
                             index=nodes, columns=nodes)
    orders = [Order(order_id=i, order_positions=[OrderPosition(i, 1, 1)])
              for i in (1, 2)]
    for assigner in (GreedyItemAssignment(locations),
                     NearestNeighborItemAssignment(locations, distances)):
        for _ in range(2):
            assigned = assigner.solve(orders).resolved_orders
            assert [o.pick_positions[0].pick_node for o in assigned] == [(1, 0), (2, 0)]
        with pytest.raises(RuntimeError, match="Insufficient inventory"):
            assigner.solve(orders + [Order(order_id=3,
                order_positions=[OrderPosition(3, 1, 1)])])
    assert [loc.amount for loc in locations.locations] == [1, 1]


def test_scheduling_uses_units_and_the_assigned_picker_profile():
    order = WarehouseOrder(order_id=1, due_date=100.0, order_date=0.0,
                           pick_positions=[PickPosition(1, 1, 3, (1, 0), 3)])
    route = Route(distance=12.0, item_sequence=[(1, 0)],
                  batch=BatchObject(1, [order]))
    resources = Resources(ResourceType.HUMAN, [
        Resource(id=1, speed=1, time_per_pick=10, tour_setup_time=5),
        Resource(id=2, speed=2, time_per_pick=2, tour_setup_time=7),
    ])
    assert _processing_time(route, resources.resources[0]) == 42
    scheduled = EDDScheduling(resources).solve(build_jobs([route, route], resources)).jobs
    assert [(job.picker_id, job.end_time - job.start_time)
            for job in scheduled] == [(1, 47), (2, 19)]
