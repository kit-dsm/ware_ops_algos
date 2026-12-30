"""The warehouses and the algorithms of test_regression.py.

Every algorithm is tried in the same chain. The other three steps stay as in BASE, so a changed
result belongs to the algorithm in its line or to one of the algorithms in BASE.
"""

import random
from collections import Counter
from dataclasses import dataclass, replace
from functools import partial

import pandas as pd
from example_warehouse import Warehouse
from test_solution_check import _domain

from ware_ops_algos.algorithms import (
    ClarkAndWrightBatching, ClosestToDepotSeed, DueDateBatching, EDDScheduling, EDDThenSPTScheduling,
    ERDScheduling, FewestPositionsSeed, FifoBatching, FIFOScheduling, GreedyItemAssignment,
    LargestGapRouting, LocalSearchBatching, LPTScheduling, MDDScheduling, MidpointRouting,
    MinDistanceSimilarity, MinMaxItemAssignment, MinMinItemAssignment, MostPositionsSeed, MSScheduling,
    NearestNeighborItemAssignment, NearestNeighbourhoodRouting, OrderNrFifoBatching, PickListRouting,
    RandomBatching, RandomSeed, RatliffRosenthalRouting, ReturnRouting, SeedBatching,
    SharedArticlesSimilarity, SinglePositionItemAssignment, SPTScheduling, SShapeRouting, UShapeRouting,
    check_solution,
)
from ware_ops_algos.algorithms.batching.moves import ShiftNeighborhood, SwapNeighborhood
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs
from ware_ops_algos.domain_models import (
    Article, BaseWarehouseDomain, DimensionType, Location, Order, OrderPosition, PickCart, Resource,
    Stock,
)

ITEMS, WEIGHT, VOLUME = DimensionType.ITEMS, DimensionType.WEIGHT, DimensionType.VOLUME


# ---- warehouses

@dataclass
class Case:
    name: str
    warehouse: Warehouse
    domain: BaseWarehouseDomain
    full_route: bool = True  # False: the routers return only the distance
    numbered_from_1: bool = True  # needed by Ratliff/Rosenthal


def _case(name, rng, warehouse, limits, n_pickers=1, same_pickers=True, spare=6, n_orders=6, **options):
    """Orders for 8 articles at two or three locations each.

    `limits` are the capacities of one box, and `spare` is how much more than needed is in stock.
    """
    articles = [Article(i, weight=rng.choice([0.5, 1, 2.5]), volume=rng.randint(1, 3)) for i in range(8)]
    orders = [Order(i, order_date=rng.randint(0, 60), due_date=rng.randint(60, 400), order_positions=[
        OrderPosition(i, article, rng.randint(1, 4)) for article in rng.sample(range(8), rng.randint(1, 3))])
        for i in range(n_orders)]
    needed = Counter()
    for order in orders:
        for line in order.order_positions:
            needed[line.article_id] += line.amount
    places = rng.sample(warehouse.locations, min(20, len(warehouse.locations)))
    amounts = [0] * len(places)
    for article in range(8):
        own = range(article, len(places), 8)
        for _ in range(needed[article] + spare):
            amounts[rng.choice(own)] += 1
    stock = [Stock(Location(node), i % 8, amounts[i]) for i, node in enumerate(places) if amounts[i]]
    can_mix = rng.random() < 0.5
    n_boxes = rng.randint(1, 2) if can_mix else rng.randint(2, 3)  # room for two orders or more
    pickers = []
    for i in range(n_pickers):
        larger = 0 if same_pickers else i  # The batches are built for the cart of the first picker.
        cart = PickCart(len(limits), [limit * (1 + larger) for limit in limits.values()], list(limits),
                        n_boxes=n_boxes, box_can_mix_orders=can_mix)
        pickers.append(Resource(i, speed=1 + larger / 2, time_per_pick=3 + 2 * larger, tour_setup_time=5,
                                pick_cart=cart))
    return Case(name, warehouse, _domain(warehouse, articles, stock, orders, pickers), **options)


def _renumbered(warehouse, aisles, locations):
    """The same warehouse with higher numbers for the aisles and for the locations."""
    def move(node):
        return node[0] + aisles, node[1] + locations

    arguments = warehouse.arguments
    matrix = arguments["distance_matrix"]
    matrix.index = matrix.columns = pd.MultiIndex.from_tuples(map(move, matrix.index))
    for name in ("start_node", "end_node", "closest_node_to_start"):
        arguments[name] = move(arguments[name])
    for name in ("min_aisle_position", "max_aisle_position"):
        arguments[name] += locations
    arguments["node_list"] = list(map(move, arguments["node_list"]))
    arguments["node_to_idx"] = {node: i for i, node in enumerate(arguments["node_list"])}
    arguments["idx_to_node"] = dict(enumerate(arguments["node_list"]))
    warehouse.locations = list(map(move, warehouse.locations))
    return warehouse


def cases():
    # One order has up to 3 lines with 4 pieces each, so it always fits into one box.
    for seed in range(100):
        rng = random.Random(seed)
        n_aisles = rng.randint(2, 6)
        warehouse = Warehouse(n_aisles, rng.randint(6, 10), dist_aisle=rng.randint(1, 5),
                              dist_pick_locations=rng.randint(1, 2), start_aisle=rng.randint(1, n_aisles))
        limits = rng.choice([{ITEMS: 12}, {WEIGHT: 30}, {VOLUME: 36}, {ITEMS: 15, WEIGHT: 30}])
        yield _case(f"random {seed:02}", rng, warehouse, limits, n_pickers=rng.randint(1, 3),
                    full_route=seed % 2 == 0)
    for seed in range(3):
        rng = random.Random(1000 + seed)
        yield _case(f"one aisle {seed}", rng, Warehouse(1, 20), {ITEMS: 12})
        yield _case(f"start at aisle {seed + 2} of 4", rng, Warehouse(4, 8, 2, start_aisle=seed + 2), {ITEMS: 12})
        yield _case(f"aisles from 4 {seed}", rng, _renumbered(Warehouse(4, 8, 2), 3, 0), {ITEMS: 12},
                    numbered_from_1=False)
        yield _case(f"locations from 11 {seed}", rng, _renumbered(Warehouse(4, 8, 2), 0, 10), {ITEMS: 12},
                    numbered_from_1=False)
        yield _case(f"broken distances {seed}", rng, Warehouse(4, 8, 2.7, 0.35), {ITEMS: 12})
        yield _case(f"different pickers {seed}", rng, Warehouse(4, 8, 2), {ITEMS: 12}, n_pickers=3,
                    same_pickers=False, n_orders=9)
        yield _case(f"weight and volume {seed}", rng, Warehouse(4, 8, 2), {WEIGHT: 30, VOLUME: 36}, n_orders=9)
        yield _case(f"little stock {seed}", rng, Warehouse(4, 8, 2), {ITEMS: 12}, spare=0, n_orders=9)


# ---- algorithms: functions that build them for a case

def _routing(router, case, full_route=False):
    aisles = case.warehouse.aisles if router is RatliffRosenthalRouting else {}
    return dict(**case.warehouse.arguments, **aisles, gen_tour=full_route, gen_item_sequence=full_route)


def _inner(router, case):
    return dict(routing_class=router, routing_class_kwargs=_routing(router, case))


def _assignment(algorithm, case):
    arguments = case.warehouse.arguments
    options = dict(distance_matrix=arguments["distance_matrix"])
    if algorithm is SinglePositionItemAssignment:
        options |= _inner(NearestNeighbourhoodRouting, case)
    else:
        options["start_node"] = arguments["start_node"]
    return algorithm(case.domain.storage, **({} if algorithm is GreedyItemAssignment else options))


def _batching(algorithm, case, **options):
    cart = case.domain.resources.resources[0].pick_cart
    return algorithm(cart, case.domain.articles, **options)


def _savings(router, case):
    return _batching(ClarkAndWrightBatching, case, **_inner(router, case))


def _local_search(router, start, case):
    # The search ends long before the time limit, so the result does not depend on the computer.
    return _batching(LocalSearchBatching, case, **_inner(router, case), start_batching_class=start,
                     neighborhood_classes=[SwapNeighborhood, ShiftNeighborhood], time_limit=600)


def _seed(criterion, similarity, case):
    arguments = case.warehouse.arguments
    matrix = arguments["distance_matrix"]
    criterion = criterion(matrix, arguments["start_node"]) if criterion is ClosestToDepotSeed else criterion()
    similarity = similarity(matrix) if similarity is MinDistanceSimilarity else similarity()
    return _batching(SeedBatching, case, seed_criterion=criterion, similarity_measure=similarity)


def _router(algorithm, case):
    return algorithm(**_routing(algorithm, case, case.full_route))


def _scheduler(algorithm, case):
    return algorithm(case.domain.resources)


def _named(build, *algorithms):
    return {algorithm.__name__: partial(build, algorithm) for algorithm in algorithms}


BASE = {"item assignment": "GreedyItemAssignment", "batching": "OrderNrFifoBatching",
        "routing": "SShapeRouting", "scheduling": "FIFOScheduling"}
ALGORITHMS = {
    "item assignment": _named(
        _assignment, GreedyItemAssignment, NearestNeighborItemAssignment, SinglePositionItemAssignment,
        MinMaxItemAssignment, MinMinItemAssignment),
    "batching": {
        **_named(_batching, OrderNrFifoBatching, FifoBatching, DueDateBatching, RandomBatching),
        "ClarkAndWright NearestNeighbour": partial(_savings, NearestNeighbourhoodRouting),
        "ClarkAndWright RatliffRosenthal": partial(_savings, RatliffRosenthalRouting),
        "ClarkAndWright SShape": partial(_savings, SShapeRouting),
        "LocalSearch NearestNeighbour Fifo": partial(_local_search, NearestNeighbourhoodRouting, FifoBatching),
        "LocalSearch RatliffRosenthal Fifo": partial(_local_search, RatliffRosenthalRouting, FifoBatching),
        "LocalSearch SShape Fifo": partial(_local_search, SShapeRouting, FifoBatching),
        "LocalSearch SShape DueDate": partial(_local_search, SShapeRouting, DueDateBatching),
        "Seed ClosestToDepot MinDistance": partial(_seed, ClosestToDepotSeed, MinDistanceSimilarity),
        "Seed ClosestToDepot SharedArticles": partial(_seed, ClosestToDepotSeed, SharedArticlesSimilarity),
        "Seed MostPositions MinDistance": partial(_seed, MostPositionsSeed, MinDistanceSimilarity),
        "Seed FewestPositions MinDistance": partial(_seed, FewestPositionsSeed, MinDistanceSimilarity),
        "Seed Random MinDistance": partial(_seed, RandomSeed, MinDistanceSimilarity),
    },
    "routing": _named(
        _router, SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting,
        NearestNeighbourhoodRouting, UShapeRouting, PickListRouting, RatliffRosenthalRouting),
    "scheduling": _named(
        _scheduler, FIFOScheduling, SPTScheduling, LPTScheduling, EDDScheduling, ERDScheduling,
        MSScheduling, MDDScheduling, EDDThenSPTScheduling),
}


def _fits(algorithm, case):
    if "RatliffRosenthal" in algorithm:
        return case.numbered_from_1
    return algorithm != "UShapeRouting" or case.warehouse.aisles["n_aisles"] % 2 == 0


def _solve(case, chain):
    """Returns the values of the results file and what is wrong with the solution, if anything is."""
    assignment, batching, router, scheduler = (
        ALGORITHMS[step][algorithm](case) for step, algorithm in chain.items())
    orders = assignment.solve(case.domain.orders.orders).resolved_orders
    batches = batching.solve(orders).batches
    routes = [replace(router.solve(batch.pick_positions).route, batch=batch) for batch in batches]
    jobs = scheduler.solve(build_jobs(routes, case.domain.resources)).jobs
    values = {"distance": sum(route.distance for route in routes), "tours": len(routes),
              "picks": sum(route.n_picks for route in routes), "end": max(job.end_time for job in jobs),
              "late": sum(job.tardiness for job in jobs)}
    values = {name: f"{value:.7g}" for name, value in values.items()}
    try:
        check_solution(case.domain, routes, jobs)
    except ValueError as error:
        return values, str(error)
    return values, None


def solve_all():
    """Yields case, step, algorithm, values and error of every solution."""
    for case in cases():
        known = {}  # the chain of BASE is in every step
        for step, algorithms in ALGORITHMS.items():
            for algorithm in algorithms:
                if not _fits(algorithm, case):
                    continue
                chain = {**BASE, step: algorithm}
                key = tuple(chain.values())
                if key not in known:
                    try:
                        known[key] = _solve(case, chain)
                    except Exception as error:  # the other algorithms still have to run
                        known[key] = {"error": type(error).__name__}, f"{type(error).__name__}: {error}"
                yield case.name, step, algorithm, *known[key]
