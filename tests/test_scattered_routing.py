"""Scattered Ratliff/Rosenthal routing chooses the locations itself and saves them in its batch."""

import random

import pytest
from example_warehouse import START, Warehouse
from test_solution_check import _domain

from ware_ops_algos.algorithms import (
    BatchObject, MinMinItemAssignment, RatliffRosenthalRouting, RatliffRosenthalScatteredRouting,
    SPTScheduling, WarehouseOrder, check_solution,
)
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs
from ware_ops_algos.domain_models import (
    Article, DimensionType, Location, Order, OrderPosition, PickCart, Resource,
    Stock,
)


def _instance(seed):
    """Every order lists its first article twice. The stock covers all orders together."""
    rng = random.Random(seed)
    warehouse = Warehouse(rng.randint(1, 4), 8, dist_aisle=rng.choice([1, 2.5]))
    stock = [Stock(Location(node), i % 3, rng.randint(4, 5))
                 for i, node in enumerate(rng.sample(warehouse.locations, 8))]
    orders = [Order(i, order_positions=[OrderPosition(i, 0, 1), OrderPosition(i, 0, rng.randint(1, 2)),
                                        OrderPosition(i, 1, rng.randint(1, 4))]) for i in range(3)]
    cart = PickCart([DimensionType.ITEMS], [9], n_boxes=1, box_can_mix_orders=True)
    return warehouse, _domain(warehouse, [Article(i) for i in range(3)], stock, orders,
                              [Resource(0, speed=1, time_per_pick=3, tour_setup_time=5, pick_cart=cart)])


@pytest.mark.parametrize("seed", range(20))
def test_scattered_routing_saves_a_batch_that_can_be_scheduled(seed):
    warehouse, domain = _instance(seed)
    stock = domain.storage.copy()
    router = RatliffRosenthalScatteredRouting(domain.storage, **warehouse.arguments, **warehouse.aisles)
    routes = router.solve_orders(domain.orders.orders).routes
    assert domain.storage.stock == stock.stock
    for order, route in zip(domain.orders.orders, routes, strict=True):
        minmin = MinMinItemAssignment(stock, warehouse.arguments["distance_matrix"], START).solve(
            [order]).resolved_orders[0].pick_positions
        picks = route.batch.pick_positions
        stock.take(picks)
        # The distance is the shortest tour through the chosen locations and not above that of MinMin.
        chosen, other = (
            RatliffRosenthalRouting(**warehouse.arguments, **warehouse.aisles).solve(
                BatchObject(0, [WarehouseOrder(1, pick_positions=tuple(p))])).route.distance
            for p in (picks, minmin))
        assert route.distance == pytest.approx(chosen)
        assert route.distance <= other + 1e-6
    check_solution(domain, routes)
    jobs = SPTScheduling(domain.resources).solve(build_jobs(routes)).jobs
    check_solution(domain, routes, jobs)


def test_orders_in_one_tour_share_the_stock():
    warehouse = Warehouse(2, 4)
    stock = [Stock(Location((1, 2)), 1, 2), Stock(Location((2, 3)), 1, 1)]
    domain = _domain(warehouse, [Article(1)], stock,
                     [Order(i, order_positions=[OrderPosition(i, 1, amount)]) for i, amount in ((1, 1), (2, 2))],
                     [Resource(0)])
    router = RatliffRosenthalScatteredRouting(domain.storage, **warehouse.arguments, **warehouse.aisles)
    route = router.solve([order.order_positions[0] for order in domain.orders.orders]).route
    assert route.order_numbers == {1, 2}
    check_solution(domain, [route])
    for entry in stock:
        assert sum(pick.amount for pick in route.batch.pick_positions
                   if pick.location == entry.location) == entry.amount
