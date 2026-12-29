"""Scattered Ratliff/Rosenthal routing chooses the locations itself and saves them in its batch."""

import copy
import random

import pytest
from example_warehouse import START, Warehouse
from test_solution_check import _domain

from ware_ops_algos.algorithms import (
    MinMinItemAssignment, RatliffRosenthalRouting, RatliffRosenthalScatteredRouting, SPTScheduling,
    check_solution,
)
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs
from ware_ops_algos.domain_models import (
    Article, DimensionType, Location, Order, OrderPosition, PickCart, Resource,
)


def _instance(seed):
    """Every order lists its first article twice. The stock of all articles covers any order."""
    rng = random.Random(seed)
    warehouse = Warehouse(rng.randint(1, 4), 8, dist_aisle=rng.choice([1, 2.5]))
    locations = [Location(x, y, i % 3, rng.randint(2, 3))
                 for i, (x, y) in enumerate(rng.sample(warehouse.locations, 8))]
    orders = [Order(i, order_positions=[OrderPosition(i, 0, 1), OrderPosition(i, 0, rng.randint(1, 2)),
                                        OrderPosition(i, 1, rng.randint(1, 4))]) for i in range(3)]
    cart = PickCart(1, [9], [DimensionType.ITEMS], n_boxes=1, box_can_mix_orders=True)
    return warehouse, _domain(warehouse, [Article(i) for i in range(3)], locations, orders,
                              [Resource(0, speed=1, time_per_pick=3, tour_setup_time=5, pick_cart=cart)])


@pytest.mark.parametrize("seed", range(20))
def test_scattered_routing_saves_a_batch_that_can_be_scheduled(seed):
    warehouse, domain = _instance(seed)
    router = RatliffRosenthalScatteredRouting(domain.storage, **warehouse.arguments, **warehouse.aisles)
    routes = [router.solve(order.order_positions).route for order in domain.orders.orders]
    # Every tour sees the full stock, so there must be enough for all of them.
    enough = copy.deepcopy(domain)
    for location in enough.storage.locations:
        location.amount *= len(routes)
    check_solution(enough, routes)
    jobs = SPTScheduling(domain.resources).solve(build_jobs(routes, domain.resources)).jobs
    check_solution(enough, routes, jobs)

    # The distance is the shortest tour through the chosen locations and not above that of MinMin.
    assigned = MinMinItemAssignment(domain.storage, warehouse.arguments["distance_matrix"], START).solve(
        domain.orders.orders).resolved_orders
    for route, order in zip(routes, assigned):
        chosen, minmin = (
            RatliffRosenthalRouting(**warehouse.arguments, **warehouse.aisles).solve(picks).route.distance
            for picks in (route.batch.pick_positions, order.pick_positions))
        assert route.distance == pytest.approx(chosen)
        assert route.distance <= minmin + 1e-6


def test_orders_in_one_tour_share_the_stock():
    warehouse = Warehouse(2, 4)
    domain = _domain(warehouse, [Article(1)], [Location(1, 2, 1, 2), Location(2, 3, 1, 1)],
                     [Order(i, order_positions=[OrderPosition(i, 1, amount)]) for i, amount in ((1, 1), (2, 2))],
                     [Resource(0)])
    router = RatliffRosenthalScatteredRouting(domain.storage, **warehouse.arguments, **warehouse.aisles)
    route = router.solve([order.order_positions[0] for order in domain.orders.orders]).route
    assert route.order_numbers == {1, 2}
    check_solution(domain, [route])
    for location in domain.storage.locations:
        assert sum(pick.in_store for pick in route.batch.pick_positions
                   if pick.pick_node == (location.x, location.y)) == location.amount
