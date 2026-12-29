"""Draws the example of the warehouse model page. All values come from examples/pick_two_orders.py."""

import networkx as nx
from drawings import FONT, GREEN, NAVY, PANEL, PICK, figure, panel, text

COLORS = {"shirt": PICK, "mug": "#ffd58a"}
WAY = (2, 2), (3, 1)  # the distance that the example prints
SIDE, PIECE = 330, 12  # sizes in pixels
TONE = "#cdd5db"  # not a color of the goods


def _names(example):
    return {line.article_id: line.article_name for order in example["orders"] for line in order.order_positions}


def _pieces(x, y, name, amount):
    """One small square for each piece."""
    return "".join(f'<rect x="{x + i * (PIECE + 2)}" y="{y - PIECE + 2}" width="{PIECE}" height="{PIECE}" '
                   f'fill="{COLORS[name]}" stroke="{NAVY}" stroke-width="1.2"/>' for i in range(amount))


def _box(x, y, width, height, fill="white"):
    return (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="6" fill="{fill}" '
            f'stroke="{NAVY}" stroke-width="1.5"/>')


def _arrow(x1, y1, x2, y2):
    head = (f"M{x2} {y2}l-7 -4v8z" if x2 > x1 else f"M{x2} {y2}l7 -4v8z" if x2 < x1 else f"M{x2} {y2}l-4 -7h8z")
    return (f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{NAVY}" stroke-width="1.5"/>'
            f'<path d="{head}" fill="{NAVY}"/>')


def _warehouse(example, title, side, goods=True, **arguments):
    names = _names(example)
    stock = {(place.x, place.y): place for place in example["storage"].locations} if goods else {}
    return figure([panel(
        title, "", 4, 4, {node: COLORS[names[place.article_id]] for node, place in stock.items()},
        labels={node: place.amount for node, place in stock.items()}, network=example["network"].graph,
        side=(SIDE, side), **arguments)], 1)


def layout(example):
    network = example["network"]
    way = nx.shortest_path(network.graph, *WAY, weight="weight")
    side = (text(0, 72, f"Node {WAY[0]}", bold=True)
            + text(0, 90, f"aisle {WAY[0][0]}, location {WAY[0][1]}")
            + text(0, 122, f"Shortest way from {WAY[0]} to {WAY[1]}", bold=True)
            + text(0, 140, f"{len(way) - 1} steps of 1 m = {network.distance_matrix.at[WAY]:g} m"))
    return _warehouse(example, "Layout", side, goods=False, way=way)


def storage(example):
    names, side = _names(example), text(0, 62, "Location", bold=True) + text(70, 62, "Goods", bold=True)
    for row, place in enumerate(example["storage"].locations):
        y, name = 88 + 26 * row, names[place.article_id]
        side += (text(0, y, (place.x, place.y)) + _pieces(70, y, name, place.amount)
                 + text(70 + place.amount * (PIECE + 2) + 6, y, f"{place.amount} {name}s"))
    return _warehouse(example, "Storage", side)


def orders(example):
    """The orders, and where item assignment takes the goods from."""
    side, y = text(0, 58, "Order", bold=True) + text(145, 58, "WarehouseOrder", bold=True), 65
    for order, assigned in zip(example["orders"], example["warehouse_orders"]):
        height = 14 + 20 * len(assigned.pick_positions)
        side += (_box(0, y, 112, height) + text(8, y + 21, order.order_id, bold=True)
                 + _arrow(112, y + height / 2, 143, y + height / 2)
                 + _box(145, y, 165, height) + text(153, y + 21, assigned.order_id, bold=True))
        for row, line in enumerate(order.order_positions):
            side += _pieces(28, y + 21 + 20 * row, line.article_name, line.amount)
        for row, pick in enumerate(assigned.pick_positions):
            side += (text(176, y + 21 + 20 * row, pick.pick_node)
                     + _pieces(222, y + 21 + 20 * row, pick.article_name, pick.in_store))
        y += height + 10
    return _warehouse(example, "Orders", side)


def tour(example):
    route, picker, entry = example["route"], example["picker"], example["schedule"][0]
    side = text(0, 54, f"Cart of picker {picker.id}", bold=True)
    for number, order in enumerate(route.batch.orders):
        x = number * 112
        side += _box(x, 61, 106, 40) + text(x + 8, 75, f"order {order.order_id}", size=12)
        for pick in order.pick_positions:
            side += _pieces(x + 8, 93, pick.article_name, pick.in_store)
            x += pick.in_store * (PIECE + 2)
    side += (f'<path d="M-4 104H222" stroke="{NAVY}" stroke-width="3"/>'
             + "".join(f'<circle cx="{x}" cy="110" r="5" fill="white" stroke="{NAVY}" stroke-width="2"/>'
                       for x in (25, 193)))
    walking = route.distance / picker.speed
    picking = picker.time_per_pick * route.n_picks
    parts = [("setup", picker.tour_setup_time, PANEL), ("walking", walking, "white"),
             ("picking", picking, TONE)]
    scale, x = 290 / entry.end_time, 0
    side += text(0, 140, f"{route.distance:g} m, back after {entry.end_time:g} s", bold=True)
    for name, time, fill in parts:
        width = time * scale
        side += (f'<rect x="{x:.1f}" y="148" width="{width:.1f}" height="20" fill="{fill}" stroke="{NAVY}" '
                 f'stroke-width="1.5"/>' + text(round(x + width / 2, 1), 162, f"{time:g} s", "middle", 12)
                 + text(round(x + width / 2, 1), 181, name, "middle", 12))
        x += width
    return _warehouse(example, "Tour", side, route=route.route)


def chain(example):
    """Which object comes next, which algorithm makes it, and what the algorithm needs."""
    first, assigned = example["orders"][0], example["warehouse_orders"][0]
    route, entry = example["route"], example["schedule"][0]
    objects = [
        ("Order", f"{first.order_id}: " + ", ".join(
            f"{line.amount} {line.article_name}{'s' * (line.amount > 1)}" for line in first.order_positions)),
        ("WarehouseOrder", f"{assigned.order_id}: " + ", ".join(
            f"{pick.in_store} at {pick.pick_node}" for pick in assigned.pick_positions)),
        ("BatchObject", "orders " + " and ".join(str(order.order_id) for order in route.batch.orders)
         + " on one cart"),
        ("Route", f"{route.distance:g} m"),
        ("Job", f"{entry.job.processing_time:g} s of work"),
        ("ScheduledJob", f"picker {entry.picker_id}, {entry.start_time:g} s to {entry.end_time:g} s"),
    ]
    steps = [("GreedyItemAssignment", "StorageLocations", "goods and amounts"),
             ("FifoBatching", "PickCart", "boxes and capacity"),
             ("SShapeRouting", "LayoutNetwork", "distances"),
             ("build_jobs", "Resource", "speed, time per pick"),
             ("EDDScheduling", "Resource", "setup time")]
    width, height, row = 700, 46 + 74 * len(objects) - 24, 74
    body = [f'<rect x="3" y="3" width="{width - 6}" height="{height - 6}" rx="22" fill="{PANEL}" '
            f'stroke="{GREEN}" stroke-width="2" stroke-dasharray="13 6"/>',
            text(130, 28, "Object", "middle", 14, True), text(385, 28, "Algorithm", "middle", 14, True),
            text(590, 28, "Needs", "middle", 14, True)]
    for i, (name, content) in enumerate(objects):
        y = 40 + i * row
        body.append(_box(20, y, 225, 42) + text(30, y + 18, name, bold=True) + text(30, y + 34, content, size=12))
        if i < len(steps):
            algorithm, need, detail = steps[i]
            middle = y + 58
            body.append(_arrow(130, y + 42, 130, y + row) + _arrow(302, middle, 134, middle)
                        + _arrow(507, middle, 468, middle)
                        + f'<rect x="302" y="{middle - 14}" width="166" height="28" rx="14" fill="{TONE}" '
                          f'stroke="{NAVY}" stroke-width="1.5"/>' + text(385, middle + 4.5, algorithm, "middle")
                        + _box(507, middle - 20, 168, 40) + text(517, middle - 4, need, bold=True)
                        + text(517, middle + 12, detail, size=12))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{FONT}">{"".join(body)}</svg>')


DRAWINGS = {"chain": chain, "layout": layout, "storage": storage, "orders": orders, "tour": tour}
