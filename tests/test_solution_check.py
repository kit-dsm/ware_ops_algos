"""The solution check accepts what the algorithms build and finds every planted error."""

import random
import re
from collections import Counter
from dataclasses import replace
from itertools import product

import pytest
from example_warehouse import START, Warehouse

from ware_ops_algos.algorithms import (
    BatchObject, ClarkAndWrightBatching, ClosestToDepotSeed, DueDateBatching, EDDScheduling,
    EDDThenSPTScheduling, ERDScheduling, FifoBatching, FIFOScheduling, GreedyItemAssignment,
    LargestGapRouting, LocalSearchBatching, LPTScheduling, MDDScheduling, MidpointRouting,
    MinDistanceSimilarity, MinMaxItemAssignment, MinMinItemAssignment, MSScheduling,
    NearestNeighborItemAssignment, NearestNeighborRouting, NodeType, OrderNrFifoBatching,
    RandomBatching, RatliffRosenthalRouting, ReturnRouting, RouteNode, SeedBatching,
    SinglePosItemAssignment, SPTScheduling, SShapeRouting, check_solution,
)
from ware_ops_algos.algorithms.batching.moves import ShiftNeighborhood, SwapNeighborhood
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs
from ware_ops_algos.domain_models import (
    Article, Articles, ArticleType, BaseWarehouseDomain, DimensionType, Location, Order, OrderPosition, OrdersDomain, OrderType, PickCart, Resource,
    Resources, ResourceType, Stock, StorageLocations, StorageType,
)

ASSIGNMENTS = [GreedyItemAssignment, NearestNeighborItemAssignment, SinglePosItemAssignment,
               MinMaxItemAssignment, MinMinItemAssignment]
BATCHINGS = [OrderNrFifoBatching, FifoBatching, RandomBatching, DueDateBatching,
             ClarkAndWrightBatching, SeedBatching, LocalSearchBatching]
ROUTERS = [SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting,
           NearestNeighborRouting, RatliffRosenthalRouting]
SCHEDULERS = [SPTScheduling, LPTScheduling, EDDScheduling, ERDScheduling, FIFOScheduling,
              MSScheduling, MDDScheduling, EDDThenSPTScheduling]


def _domain(warehouse, articles, stock, orders, resources):
    storage = StorageLocations(StorageType.SCATTERED, stock)
    return BaseWarehouseDomain(
        "OBRSP", "tardiness", warehouse.layout,
        Articles(ArticleType.STANDARD, articles), OrdersDomain(OrderType.STANDARD, orders),
        Resources(ResourceType.HUMAN, resources), storage)


def _random_domain(seed):
    """Six orders and a stock that is hardly larger than what they need together."""
    rng = random.Random(seed)
    warehouse = Warehouse(rng.randint(2, 5), 8, dist_aisle=rng.choice([1, 2.5]),
                          dist_pick_locations=rng.choice([1, 2]))
    articles = [Article(i, weight=rng.choice([0.1, 1, 2.5]), volume=rng.randint(1, 3)) for i in range(6)]
    places = rng.sample(warehouse.locations, 12)
    stock = [Stock(Location(node), i % 6, rng.randint(2, 4)) for i, node in enumerate(places)]
    orders = [Order(i, due_date=rng.randint(50, 300), order_date=rng.randint(0, 50), order_positions=[
        OrderPosition(i, article, rng.randint(1, 4)) for article in rng.sample(range(6), rng.randint(1, 3))])
        for i in range(6)]
    for order in orders:
        line = order.order_positions[0]
        if line.amount > 1 and rng.random() < 0.5:  # list the article twice
            line.amount -= 1
            order.order_positions.append(OrderPosition(order.order_id, line.article_id, 1))
    needed = Counter()
    for order in orders:
        for line in order.order_positions:
            needed[line.article_id] += line.amount
    for article in range(6):
        first, second = stock[article], stock[article + 6]
        first.amount = rng.randint(0, needed[article])
        second.amount = needed[article] - first.amount + rng.randint(0, 1)
    # An order has up to 12 pieces from 6 locations, so every single order fits on the cart.
    limits = {DimensionType.ITEMS: 12, DimensionType.WEIGHT: 30, DimensionType.VOLUME: 36,
              DimensionType.ORDERS: 2, DimensionType.ORDERLINES: 6}
    dimensions = rng.sample(list(limits), rng.randint(1, 3))
    cart = PickCart(dimensions, [limits[d] for d in dimensions],
                    n_boxes=rng.randint(1, 3), box_can_mix_orders=rng.random() < 0.5)
    pickers = [Resource(i, speed=1 + i / 2, time_per_pick=3 + i, tour_setup_time=5, pick_cart=cart)
               for i in range(rng.randint(1, 3))]
    return warehouse, _domain(warehouse, articles, stock, orders, pickers)


def _routes(warehouse, domain, assignment, batching, router, full_route):
    matrix, cart = warehouse.matrix, domain.resources.pick_cart
    inner = dict(routing_class=NearestNeighborRouting, layout=warehouse.layout)
    options = {
        GreedyItemAssignment: {},
        SinglePosItemAssignment: inner,
    }.get(assignment, dict(distance_matrix=matrix, start_node=START))
    orders = assignment(domain.storage, **options).solve(domain.orders.orders).warehouse_orders
    options = {
        ClarkAndWrightBatching: inner,
        SeedBatching: dict(seed_criterion=ClosestToDepotSeed(matrix, START),
                           similarity_measure=MinDistanceSimilarity(matrix)),
        LocalSearchBatching: dict(**inner, start_batching_class=FifoBatching, time_limit=5,
                                  neighborhood_classes=[SwapNeighborhood, ShiftNeighborhood]),
    }.get(batching, {})
    batches = batching(cart, domain.articles, **options).solve(orders).batches
    return router(warehouse.layout, gen_tour=full_route, gen_item_sequence=full_route).solve_batches(batches).routes


@pytest.mark.parametrize(("assignment", "batching"), product(ASSIGNMENTS, BATCHINGS))
def test_solutions_of_the_algorithms_pass(assignment, batching):
    for number, (router, full_route) in enumerate(product(ROUTERS, [True, False])):
        seed = 1000 * ASSIGNMENTS.index(assignment) + 100 * BATCHINGS.index(batching) + number
        warehouse, domain = _random_domain(seed)
        routes = _routes(warehouse, domain, assignment, batching, router, full_route)
        check_solution(domain, routes)
        jobs = build_jobs(routes)
        for scheduler in SCHEDULERS:
            check_solution(domain, routes, scheduler(domain.resources).solve(jobs).jobs)


# ---- two orders of two tours, and one planted error at a time

def _small():
    """Order 1 takes 4 pieces of 2 kg from (1, 2) and one from (3, 1), order 2 takes one piece."""
    warehouse = Warehouse(3, 5)
    cart = PickCart([DimensionType.WEIGHT], [9], n_boxes=1, box_can_mix_orders=True)
    domain = _domain(
        warehouse, [Article(1, weight=2), Article(2, weight=1)],
        [Stock(Location((1, 2)), 1, 9), Stock(Location((3, 1)), 2, 9)],
        [Order(1, due_date=1, order_date=0, order_positions=[OrderPosition(1, 1, 4), OrderPosition(1, 2, 1)]),
         Order(2, due_date=1, order_date=0, order_positions=[OrderPosition(2, 2, 1)])],
        [Resource(0, speed=1, time_per_pick=5, tour_setup_time=10, pick_cart=cart)])
    routes = _routes(warehouse, domain, GreedyItemAssignment, OrderNrFifoBatching, SShapeRouting, True)
    jobs = FIFOScheduling(domain.resources).solve(build_jobs(routes)).jobs
    return domain, routes, jobs


def _nodes(path=(), picks=()):
    return [RouteNode(node, NodeType.ROUTE) for node in path] + [RouteNode(node, NodeType.PICK) for node in picks]


def _change_picks(route, change):
    order, = route.batch.orders
    return replace(route, batch=BatchObject(0, [replace(order, pick_positions=change(order.pick_positions))]))


def test_a_late_order_is_not_an_error():
    domain, routes, jobs = _small()
    assert len(routes) == 2 and all(job.tardiness > 0 for job in jobs)
    check_solution(domain, routes, jobs)


@pytest.mark.parametrize(("change", "message"), [
    (lambda p: p[:1], "order 1: article 2 misses 1"),
    (lambda p: [*p, p[1]], "order 1: article 2 has 1 too many"),
    (lambda p: [replace(p[0], amount=1), p[1]], "order 1: article 1 misses 3"),
    (lambda p: [replace(p[0], location=Location((3, 1))), p[1]], r"article 1 is not at \(3, 1\)"),
])
def test_wrong_goods_are_found(change, message):
    domain, routes, _ = _small()
    with pytest.raises(ValueError, match=message):
        check_solution(domain, [_change_picks(routes[0], change), routes[1]])


def test_orders_together_do_not_take_more_than_the_stock():
    """Two orders on two tours take 3 shirts each from the same location."""
    warehouse = Warehouse(3, 5)
    cart = PickCart([DimensionType.ITEMS], [3], n_boxes=1, box_can_mix_orders=True)
    domain = _domain(
        warehouse, [Article(1, weight=1)], [Stock(Location((1, 2)), 1, 6)],
        [Order(i, due_date=1, order_date=0, order_positions=[OrderPosition(i, 1, 3)]) for i in (1, 2)],
        [Resource(0, speed=1, time_per_pick=5, tour_setup_time=10, pick_cart=cart)])
    routes = _routes(warehouse, domain, GreedyItemAssignment, OrderNrFifoBatching, SShapeRouting, True)
    assert len(routes) == 2
    check_solution(domain, routes)
    domain.storage.stock[0].amount = 3
    message = r"^6 of article 1 are taken from \(1, 2\), but the stock is 3$"
    with pytest.raises(ValueError, match=message):
        check_solution(domain, routes)
    # Two entries for the same location count together.
    domain.storage.add(Stock(Location((1, 2)), 1, 3))
    check_solution(domain, routes)


def test_an_overfull_cart_is_found():
    domain, (first, second), _ = _small()
    both = replace(first, batch=BatchObject(0, first.batch.orders + second.batch.orders))
    with pytest.raises(ValueError, match="^tour 0: 10 weight on a cart for 9$"):
        check_solution(domain, [both])


def test_the_load_is_the_weight_of_the_picked_pieces():
    # Order 1 takes 4 pieces of 2 kg. Weighing one piece per line would give 3 kg, which fits.
    domain, routes, _ = _small()
    domain.resources.pick_cart.capacities = [3]
    with pytest.raises(ValueError, match="^tour 0: 9 weight on a cart for 3$"):
        check_solution(domain, routes)


def test_boxes_for_one_order_are_counted():
    domain, (first, second), _ = _small()
    both = replace(first, batch=BatchObject(0, first.batch.orders + second.batch.orders))
    cart = domain.resources.pick_cart
    cart.capacities, cart.n_boxes = [5], 2
    check_solution(domain, [both])
    cart.box_can_mix_orders = False
    with pytest.raises(ValueError, match="^tour 0: 3 boxes on a cart for 2$"):
        check_solution(domain, [both])


@pytest.mark.parametrize(("change", "message"), [
    (dict(distance=20), "distance 20, but the route is 18 long"),
    (dict(distance=11, nodes=_nodes(picks=[(1, 2), (3, 1)])), "distance 11, but the stops need 12"),
    (dict(distance=7, nodes=[]), "distance 7, but the stops need 8"),
    (dict(nodes=_nodes(picks=[(1, 2)])), r"\[\(3, 1\)\] are not visited"),
    (dict(nodes=_nodes(path=[START, (1, 0), START])), "are not visited"),
    (dict(batch=None), "no batch"),
])
def test_wrong_routes_are_found(change, message):
    domain, (first, second), _ = _small()
    with pytest.raises(ValueError, match=message):
        check_solution(domain, [replace(first, **change), second])


def test_a_path_that_skips_a_node_is_found():
    domain, (first, second), _ = _small()
    check_solution(domain, [first, second])
    i = next(i for i, node in enumerate(first.path) if node[0] == 2)  # where the tour passes aisle 2
    a, b = first.path[i - 1], first.path[i + 1]
    skipped = replace(first, nodes=_nodes([*first.path[:i], *first.path[i + 1:]], first.pick_nodes))
    with pytest.raises(ValueError, match=re.escape(f"the path goes from {a} to {b}, but the graph has no edge")):
        check_solution(domain, [skipped, second])


def test_a_path_against_a_one_way_aisle_is_found():
    domain, (first, second), _ = _small()
    network = domain.layout.layout_network
    graph = network.graph.to_directed()
    a, b = first.path[1:3]
    graph.remove_edge(b, a)
    domain.layout.layout_network = replace(network, graph=graph, distance_matrix=network.distance_matrix)
    check_solution(domain, [first, second])
    graph.add_edge(b, a, weight=1)
    graph.remove_edge(a, b)
    with pytest.raises(ValueError, match=re.escape(f"tour 0: the path goes from {a} to {b}")):
        check_solution(domain, [first, second])


def test_wrong_schedules_are_found():
    domain, routes, (first, second) = _small()
    late = replace(second, job=replace(second.job, release_time=second.end_time))
    for jobs, message in [
        ([first], "tour 1: scheduled 0 times"),
        ([first, second, second], "tour 1: scheduled 2 times"),
        ([replace(first, resource_id=5), second], "no picker 5"),
        ([replace(first, end_time=first.end_time - 1), second], "tour 0: ends at"),
        ([first, replace(second, end_time=second.end_time - 1)], "tour 1: ends at"),
        ([first, late], "tour 1: ends at"),
    ]:
        with pytest.raises(ValueError, match=message):
            check_solution(domain, routes, jobs)
