"""Checks whether a solution can be carried out.

Loads, distances and times are calculated here and not with the classes that the algorithms use.
An error in those would stay hidden otherwise.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import pairwise

from ware_ops_algos.algorithms.algorithm_interfaces import Route, ScheduledJob, WarehouseOrder
from ware_ops_algos.domain_models import (
    Article, BaseWarehouseDomain, DimensionType, LayoutNetwork, PickCart, Resource,
)

__all__ = ["check_solution"]

TOLERANCE = 1e-6


def check_solution(domain: BaseWarehouseDomain, routes: list[Route],
                   jobs: list[ScheduledJob] | None = None) -> None:
    """Check that a solution is feasible and raise a ``ValueError`` that lists all violations otherwise.

    Every route requires its batch. The schedule is checked only if ``jobs`` is given. Late orders are not
    a violation.
    """
    if any(route.batch is None for route in routes):
        raise ValueError("a tour has no batch")
    pickers = {picker.resource_id: picker for picker in domain.resources.resources}
    articles = {article.article_id: article for article in domain.articles.articles}
    errors = [f"{number} tours have the batch_id {batch_id}"
              for batch_id, number in Counter(route.batch.batch_id for route in routes).items() if number > 1]
    errors += _goods(domain, routes)
    for number, route in enumerate(routes):
        errors += [f"tour {number}: {error}" for error in _route(domain.layout.layout_network, route)]
    if jobs is None:
        # Any picker may do the tour, so one cart that is large enough is sufficient.
        for number, route in enumerate(routes):
            overfull = [list(_cart(route, picker.pick_cart, articles)) for picker in pickers.values()]
            if all(overfull):
                errors += [f"tour {number}: {error}" for error in overfull[0]]
    else:
        errors += _schedule(pickers, articles, routes, jobs)
    if errors:
        raise ValueError("; ".join(errors))


def _goods(domain: BaseWarehouseDomain, routes: list[Route]) -> Iterator[str]:
    """The pieces that are picked add up to the orders, and the stock where they lie is enough."""
    missing = defaultdict(Counter)
    for order in domain.orders.orders:
        for position in order.order_positions:
            missing[order.order_id][position.article_id] += position.amount
    stock = Counter()
    for entry in domain.storage.stock:
        stock[entry.location.location_id, entry.article_id] += entry.amount
    taken = Counter()
    for route in routes:
        for order in route.batch.orders:
            for pick in order.pick_positions:
                missing[order.order_id][pick.article_id] -= pick.amount
                if pick.amount < 0:
                    yield f"order {order.order_id}: {pick.amount} of article {pick.article_id} picked"
                place = pick.location.location_id, pick.article_id
                taken[place] += pick.amount
                if place not in stock:
                    yield f"order {order.order_id}: article {pick.article_id} is not at {place[0]}"
    for (location_id, article_id), amount in taken.items():
        if (location_id, article_id) in stock and amount > stock[location_id, article_id]:
            yield (f"{amount} of article {article_id} are taken from {location_id}, "
                   f"but the stock is {stock[location_id, article_id]}")
    for order_id, amounts in missing.items():
        for article_id, amount in amounts.items():
            if amount:
                yield (f"order {order_id}: article {article_id} "
                       + (f"misses {amount}" if amount > 0 else f"has {-amount} too many"))


def _route(network: LayoutNetwork, route: Route) -> Iterator[str]:
    """Every location is visited, the path follows the edges of the graph, and the distance is long enough."""
    index = {node: i for i, node in enumerate(network.distance_matrix.index)}
    distances = network.distance_matrix.values
    stops = {pick.pick_node for pick in route.batch.pick_positions}

    def length(walk: list) -> float:
        return sum(distances[index[a], index[b]] for a, b in pairwise(walk))

    known = [walk for walk in (route.path, route.pick_nodes) if walk]
    unknown = {node for walk in (stops, *known) for node in walk} - set(index)
    if unknown:
        yield f"{sorted(unknown, key=str)} are not in the layout"
        return
    for walk in known:
        if stops - set(walk):
            yield f"{sorted(stops - set(walk), key=str)} are not visited"
    tolerance = TOLERANCE * max(1, abs(route.distance))
    if route.path:
        if (route.path[0], route.path[-1]) != (network.start_node, network.end_node):
            yield "the route does not lead from the start to the end"
        for a, b in pairwise(route.path):
            if a != b and not network.graph.has_edge(a, b):
                yield f"the path goes from {a} to {b}, but the graph has no edge between them in this direction"
        way = length(route.path)
        if not abs(route.distance - way) <= tolerance:
            yield f"distance {route.distance:g}, but the route is {way:g} long"
    # Without a sequence only the way to every single location is certain.
    order = [route.pick_nodes] if route.pick_nodes else [[stop] for stop in stops]
    least = max((length([network.start_node, *part, network.end_node]) for part in order), default=0)
    if not route.distance >= least - tolerance:
        yield f"distance {route.distance:g}, but the stops need {least:g}"


def _load(order: WarehouseOrder, dimension: DimensionType, articles: dict[int, Article]) -> float:
    if dimension == DimensionType.ORDERS:
        return 1
    if dimension == DimensionType.ORDERLINES:
        return len(order.pick_positions)
    if dimension == DimensionType.ITEMS:
        return sum(pick.amount for pick in order.pick_positions)
    # The other dimensions are named like the attribute of the article.
    return sum(pick.amount * getattr(articles[pick.article_id], dimension.value)
               for pick in order.pick_positions)


def _cart(route: Route, cart: PickCart | None, articles: dict[int, Article]) -> Iterator[str]:
    """The goods fit on the cart. Boxes that hold one order only are counted per order."""
    if cart is None:
        return
    boxes = cart.n_boxes or 1
    needed = Counter()
    for dimension, capacity in zip(cart.dimensions_type, cart.capacities):
        loads = {number: _load(order, dimension, articles)
                 for number, order in enumerate(route.batch.orders)}
        load = sum(loads.values())
        if not load <= capacity * boxes + TOLERANCE:
            yield f"{load:g} {dimension.value} on a cart for {capacity * boxes:g}"
        for number, load in loads.items():
            needed[number] = max(needed[number], math.ceil(load / capacity - TOLERANCE))
    if not cart.box_can_mix_orders and needed.total() > boxes:
        yield f"{needed.total()} boxes on a cart for {boxes}"


def _schedule(pickers: dict[int, Resource], articles: dict[int, Article], routes: list[Route],
              jobs: list[ScheduledJob]) -> Iterator[str]:
    """Every tour is done once, and every picker has the time for it.

    Only the end of a tour is used, because the start may be before or after the setup.
    """
    number_of = {route.order_ids: number for number, route in enumerate(routes)}
    scheduled = Counter()
    free = defaultdict(float)
    for entry in sorted(jobs, key=lambda entry: entry.end_time):
        number = number_of.get(entry.order_ids)
        if number is None:
            yield f"job {entry.job.job_id} is none of the tours"
            continue
        scheduled[number] += 1
        if entry.resource_id not in pickers:
            yield f"tour {number}: there is no picker {entry.resource_id}"
            continue
        route, picker = routes[number], pickers[entry.resource_id]
        for error in _cart(route, picker.pick_cart, articles):
            yield f"tour {number}: {error}"
        picker.require_times()
        earliest = (max(free[picker.resource_id], entry.job.release_time) + picker.tour_setup_time
                    + route.distance / picker.speed
                    + picker.time_per_pick * len(route.batch.pick_positions))
        if not entry.end_time >= earliest - TOLERANCE * max(1, abs(earliest)):
            yield (f"tour {number}: ends at {entry.end_time:g}, but picker {picker.resource_id} needs "
                   f"until {earliest:g}")
        free[picker.resource_id] = entry.end_time
    for number in range(len(routes)):
        if scheduled[number] != 1:
            yield f"tour {number}: scheduled {scheduled[number]} times"
