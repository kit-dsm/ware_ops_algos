"""Methods with Gurobi raise an error if they have no solution, and say if the time ran out."""

from types import SimpleNamespace

import pytest
from gurobipy import GRB
from test_router_distances import Warehouse

from ware_ops_algos.algorithms import (
    ExactCombinedBatchingRouting, ExactTSPBatchingAndRoutingDistance,
    ExactTSPBatchingAndRoutingMaxCompletionTime, ExactTSPRoutingDistance, PickPosition,
    WarehouseOrder,
)
from ware_ops_algos.algorithms.routing.routing import check_solved
from ware_ops_algos.domain_models import Resource

NODES = [(1, 1), (2, 3), (3, 2), (1, 4), (3, 4), (2, 1)]
OLD_COMBINED = [ExactTSPBatchingAndRoutingDistance, ExactTSPBatchingAndRoutingMaxCompletionTime]


def _solve(router, nodes=NODES, capacity=4, **arguments):
    """Every order has two pieces at two locations."""
    picks = [PickPosition(i // 2, i, 1, node, 1) for i, node in enumerate(nodes)]
    if router is ExactCombinedBatchingRouting:
        orders = [WarehouseOrder(i, pick_positions=tuple(picks[2 * i:2 * i + 2]))
                  for i in range(len(picks) // 2)]
        picks = orders
    warehouse = Warehouse(3, 4).arguments
    picker = [Resource(0, capacity=capacity, speed=1, time_per_pick=1)]
    warehouse.update(picker=picker, gen_tour=False,
                     gen_item_sequence=True, **arguments)
    if router is not ExactTSPRoutingDistance:
        for name in ("closest_node_to_start", "min_aisle_position", "max_aisle_position"):
            warehouse.pop(name)
    return router(**warehouse).solve(picks)


def test_no_tour_exists():
    with pytest.raises(RuntimeError, match="no solution exists"):
        _solve(ExactTSPRoutingDistance, nodes=[])
    with pytest.raises(RuntimeError, match="no solution exists"):
        _solve(ExactCombinedBatchingRouting, capacity=1)


@pytest.mark.parametrize("router", OLD_COMBINED)
def test_no_tour_exists_in_the_older_methods(router):
    # With big_m=0 no order can be put on a tour.
    with pytest.raises(RuntimeError, match="no solution exists"):
        _solve(router, nodes=NODES[:2], big_m=0)


def test_solutions_in_time_are_optimal():
    tour = _solve(ExactTSPRoutingDistance)
    assert (tour.route.distance, tour.time_limit_reached) == (22, False)
    tours = _solve(ExactCombinedBatchingRouting, time_limit=60)
    assert sum(len(route.batch.orders) for route in tours.routes) == 3
    assert not tours.time_limit_reached


def test_time_limit():
    """Plain numbers, because it depends on the computer what Gurobi finds in a short time."""
    assert check_solved(SimpleNamespace(status=GRB.TIME_LIMIT, SolCount=1), 5) is True
    with pytest.raises(RuntimeError, match="within the time limit of 5 seconds"):
        check_solved(SimpleNamespace(status=GRB.TIME_LIMIT, SolCount=0), 5)
