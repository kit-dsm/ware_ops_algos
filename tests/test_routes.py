"""The result of the routers: nodes, batches and times."""

from collections import Counter
from dataclasses import replace

import pytest
from example_warehouse import START, Warehouse, batch_at
from test_solution_check import _domain

from ware_ops_algos.algorithms import (
    BatchObject, ExactCombinedBatchingRouting, ExactTSPRoutingDistance, GreedyItemAssignment,
    LargestGapRouting, MidpointRouting, NearestNeighbourhoodRouting, NodeType, OrderNrFifoBatching,
    PickListRouting, RatliffRosenthalRouting, RatliffRosenthalScatteredRouting, ReturnRouting, Route,
    RouteNode, RoutingSolution, SPTScheduling, SShapeRouting, UShapeRouting, check_solution,
)
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs
from ware_ops_algos.domain_models import (
    Article, DimensionType, Location, Order, OrderPosition, PickCart, Resource, Stock,
)

FULL = dict(gen_tour=True, gen_item_sequence=True)
ROUTERS = [
    SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting, NearestNeighbourhoodRouting,
    UShapeRouting, PickListRouting, ExactTSPRoutingDistance, RatliffRosenthalRouting,
]
BATCHES = [
    [(1, 2), (2, 1), (2, 3), (3, 4), (4, 2)],
    [(3, 3), (3, 3), (1, 4)],  # two picks at the same node
    [(4, 1), (1, 1), (4, 4), (2, 2)],
    [(2, 4)],
]


@pytest.mark.parametrize("nodes", BATCHES)
@pytest.mark.parametrize("router", ROUTERS)
def test_the_path_is_as_long_as_the_distance_and_has_every_pick(router, nodes):
    warehouse = Warehouse(4, 4)
    aisles = warehouse.aisles if router is RatliffRosenthalRouting else {}
    route = warehouse.route(router, nodes, **aisles, **FULL)
    assert (route.path[0], route.path[-1]) == (START, START)
    assert sum(map(warehouse.distance, route.path, route.path[1:])) == pytest.approx(route.distance)
    assert Counter(route.pick_nodes) == Counter(nodes)
    assert route.n_picks == len(nodes)


@pytest.mark.parametrize("router", ROUTERS)
def test_only_the_requested_nodes_are_returned(router):
    warehouse = Warehouse(4, 4)
    aisles = warehouse.aisles if router is RatliffRosenthalRouting else {}
    path = warehouse.route(router, BATCHES[0], **aisles, gen_tour=True, gen_item_sequence=False)
    assert path.path and not path.pick_nodes
    if router is not RatliffRosenthalRouting:  # finds the picks on the path
        picks = warehouse.route(router, BATCHES[0], gen_tour=False, gen_item_sequence=True)
        assert picks.pick_nodes and not picks.path


def test_the_path_has_no_repetitions():
    nodes = [RouteNode((1, 0), NodeType.ROUTE), RouteNode((1, 1), NodeType.ROUTE), RouteNode((1, 1), NodeType.PICK),
             RouteNode((1, 1), NodeType.PICK), RouteNode((1, 1), NodeType.ROUTE), RouteNode((1, 0), NodeType.ROUTE)]
    route = Route(distance=2, nodes=nodes)
    assert route.path == [(1, 0), (1, 1), (1, 0)]
    assert route.pick_nodes == [(1, 1), (1, 1)]


def test_several_batches_are_one_solution():
    batches = [replace(batch_at(nodes), batch_id=i) for i, nodes in enumerate(BATCHES)]
    router = SShapeRouting(**Warehouse(4, 4).arguments, **FULL)
    solution = router.solve_batches(batches)
    assert [route.batch for route in solution.routes] == batches
    assert [route.nodes for route in solution.routes] == [router.solve(batch).route.nodes for batch in batches]
    assert len(solution.execution_times) == len(batches)
    assert solution.execution_time == sum(solution.execution_times)
    assert solution.algo_name == SShapeRouting.algo_name
    assert not solution.time_limit_reached
    with pytest.raises(ValueError, match="the solution has 4 tours, use 'routes'"):
        solution.route
    assert router.solve_batches(batches[:1]).route.batch is batches[0]
    assert router.solve_batches([]).routes == []


def test_the_time_limit_of_one_tour_is_the_one_of_the_solution(monkeypatch):
    router = SShapeRouting(**Warehouse(4, 4).arguments)
    run = router._run

    def second_tour_reaches_the_limit(picks):
        solution = run(picks)
        solution.time_limit_reached = len(picks) == len(BATCHES[1])
        return solution

    monkeypatch.setattr(router, "_run", second_tour_reaches_the_limit)
    assert router.solve_batches([batch_at(nodes) for nodes in BATCHES[:3]]).time_limit_reached
    assert not router.solve_batches([batch_at(BATCHES[0])]).time_limit_reached


def test_orders_with_several_storage_locations_take_what_is_left():
    warehouse = Warehouse(3, 4)
    stock = [Stock(Location((1, 1)), 1, 2), Stock(Location((3, 4)), 1, 2)]
    orders = [Order(order_id, due_date=due, order_date=5, order_positions=[OrderPosition(order_id, 1, 2)])
              for order_id, due in ((7, 100), (3, 50))]
    domain = _domain(warehouse, [Article(1)], stock, orders, [Resource(0)])
    router = RatliffRosenthalScatteredRouting(domain.storage, **warehouse.arguments, **warehouse.aisles)
    for _ in range(2):  # the second run finds the same stock
        solution = router.solve_orders(orders)
        found = [order for route in solution.routes for order in route.batch.orders]
        assert [(order.order_id, order.due_date, order.order_date) for order in found] == [(7, 100, 5), (3, 50, 5)]
        assert [route.batch.pick_positions[0].pick_node for route in solution.routes] == [(1, 1), (3, 4)]
        assert [route.batch.batch_id for route in solution.routes] == [0, 1]
        assert len(solution.execution_times) == 2
        assert [entry.amount for entry in domain.storage.stock] == [2, 2]
        check_solution(domain, solution.routes)
    with pytest.raises(RuntimeError):
        router.solve_orders([*orders, orders[0]])
    assert router.storage_locations is domain.storage


def _picks(orders):
    return {order.order_id: Counter((pick.article_id, pick.pick_node, pick.amount) for pick in order.pick_positions)
            for order in orders}


def _three_orders():
    warehouse = Warehouse(3, 4)
    cart = PickCart([DimensionType.ITEMS], [4])
    stock = [Stock(Location(node), i, 5) for i, node in enumerate([(1, 2), (2, 3), (3, 1), (1, 4)])]
    orders = [Order(i, due_date=100 * i, order_date=i, order_positions=[
        OrderPosition(i, i % 4, 1), OrderPosition(i, (i + 1) % 4, 1)]) for i in (1, 2, 3)]
    picker = Resource(0, speed=1, time_per_pick=3, tour_setup_time=5, pick_cart=cart)
    return warehouse, cart, _domain(warehouse, [Article(i) for i in range(4)], stock, orders, [picker])


def _check_schedule(domain, solution):
    schedule = SPTScheduling(domain.resources).solve(build_jobs(solution.routes)).jobs
    check_solution(domain, solution.routes, schedule)
    assert Counter(entry.job.route.batch.batch_id for entry in schedule) == Counter(
        route.batch.batch_id for route in solution.routes)
    return [order for entry in schedule for order in entry.job.route.batch.orders]


def test_separate_steps_keep_batches_and_picks():
    warehouse, cart, domain = _three_orders()
    assigned = GreedyItemAssignment(domain.storage).solve(domain.orders.orders).resolved_orders
    batches = OrderNrFifoBatching(cart, domain.articles).solve(assigned).batches
    solution = SShapeRouting(**warehouse.arguments, **FULL).solve_batches(batches)
    assert [route.batch for route in solution.routes] == batches
    assert _picks(_check_schedule(domain, solution)) == _picks(assigned)


def test_batching_and_routing_together_keep_the_picks_and_return_the_nodes():
    warehouse, cart, domain = _three_orders()
    assigned = GreedyItemAssignment(domain.storage).solve(domain.orders.orders).resolved_orders
    arguments = {name: value for name, value in warehouse.arguments.items() if name not in (
        "closest_node_to_start", "min_aisle_position", "max_aisle_position")}
    solution = ExactCombinedBatchingRouting(pick_cart=cart, time_limit=60, **arguments, **FULL).solve(assigned)
    assert len(solution.routes) == 2 and solution.execution_times == []
    for route in solution.routes:
        assert (route.path[0], route.path[-1]) == (START, START)
        assert sum(map(warehouse.distance, route.path, route.path[1:])) == pytest.approx(route.distance)
        assert Counter(route.pick_nodes) == Counter(pick.pick_node for pick in route.batch.pick_positions)
    assert _picks(_check_schedule(domain, solution)) == _picks(assigned)


def test_item_assignment_and_routing_together_keep_the_orders():
    warehouse, _, domain = _three_orders()
    router = RatliffRosenthalScatteredRouting(domain.storage, **warehouse.arguments, **warehouse.aisles)
    solution = router.solve_orders(domain.orders.orders)
    picks = _picks(order for route in solution.routes for order in route.batch.orders)
    assert _picks(_check_schedule(domain, solution)) == picks
    for order in domain.orders.orders:
        amounts = Counter()
        for (article_id, _, amount), number in picks[order.order_id].items():
            amounts[article_id] += amount * number
        assert amounts == Counter({pos.article_id: pos.amount for pos in order.order_positions})


def test_a_batch_id_is_used_only_once():
    warehouse, cart, domain = _three_orders()
    assigned = GreedyItemAssignment(domain.storage).solve(domain.orders.orders).resolved_orders
    batches = [BatchObject(4, [order]) for order in assigned]
    solution = SShapeRouting(**warehouse.arguments).solve_batches(batches)
    assert isinstance(solution, RoutingSolution)
    with pytest.raises(ValueError, match="3 tours have the batch_id 4"):
        check_solution(domain, solution.routes)


@pytest.mark.parametrize("router", ROUTERS)
def test_a_router_needs_a_batch(router):
    warehouse = Warehouse(4, 4)
    aisles = warehouse.aisles if router is RatliffRosenthalRouting else {}
    with pytest.raises(TypeError, match=f"{router.__name__}.solve needs a BatchObject, not list"):
        router(**warehouse.arguments, **aisles, **FULL).solve(batch_at(BATCHES[0]).pick_positions)


def test_methods_that_need_no_batches_name_the_right_method():
    warehouse, cart, domain = _three_orders()
    arguments = {name: value for name, value in warehouse.arguments.items() if name not in (
        "closest_node_to_start", "min_aisle_position", "max_aisle_position")}
    batches = [batch_at([(1, 2)])]
    with pytest.raises(TypeError, match=r"creates the batches itself, use solve\(orders\)"):
        ExactCombinedBatchingRouting(pick_cart=cart, **arguments).solve_batches(batches)
    router = RatliffRosenthalScatteredRouting(domain.storage, **warehouse.arguments, **warehouse.aisles)
    with pytest.raises(TypeError, match=r"selects the storage locations itself, use solve_orders\(orders\)"):
        router.solve_batches(batches)
