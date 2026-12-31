"""Draws the example of the warehouse model page. All values come from examples/pick_two_orders.py."""

import explicit_layout
import layouts
import networkx as nx
from drawings import FONT, GRAY, GREEN, NAVY, PANEL, PICK, figure, panel, text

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
    stock = {entry.location.node: entry for entry in example["storage"].stock} if goods else {}
    return figure([panel(
        title, "", 4, 4, {node: COLORS[names[entry.article_id]] for node, entry in stock.items()},
        labels={node: entry.amount for node, entry in stock.items()}, network=example["layout"].layout_network.graph,
        side=(SIDE, side), **arguments)], 1)


def layout(example):
    network = example["layout"].layout_network
    way = nx.shortest_path(network.graph, *WAY, weight="weight")
    side = (text(0, 72, f"Node {WAY[0]}", bold=True)
            + text(0, 90, f"aisle {WAY[0][0]}, location {WAY[0][1]}")
            + text(0, 122, f"Shortest way from {WAY[0]} to {WAY[1]}", bold=True)
            + text(0, 140, f"{len(way) - 1} steps of 1 m = {network.distance_matrix.at[WAY]:g} m"))
    return _warehouse(example, "Layout", side, goods=False, way=way)


def storage(example):
    names, side = _names(example), text(0, 62, "Location", bold=True) + text(70, 62, "Goods", bold=True)
    for row, entry in enumerate(example["storage"].stock):
        y, name = 88 + 26 * row, names[entry.article_id]
        side += (text(0, y, entry.location.node) + _pieces(70, y, name, entry.amount)
                 + text(70 + entry.amount * (PIECE + 2) + 6, y, f"{entry.amount} {name}s"))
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
                     + _pieces(222, y + 21 + 20 * row, pick.article_name, pick.amount))
        y += height + 10
    return _warehouse(example, "Orders", side)


def tour(example):
    route, picker, entry = example["route"], example["picker"], example["schedule"][0]
    side = text(0, 54, f"Cart of picker {picker.resource_id}", bold=True)
    for number, order in enumerate(route.batch.orders):
        x = number * 112
        side += _box(x, 61, 106, 40) + text(x + 8, 75, f"order {order.order_id}", size=12)
        for pick in order.pick_positions:
            side += _pieces(x + 8, 93, pick.article_name, pick.amount)
            x += pick.amount * (PIECE + 2)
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
    return _warehouse(example, "Tour", side, route=route.path)


def chain(example):
    """Which object comes next, which algorithm makes it, and what the algorithm needs."""
    first, assigned = example["orders"][0], example["warehouse_orders"][0]
    route, entry = example["route"], example["schedule"][0]
    objects = [
        ("Order", f"{first.order_id}: " + ", ".join(
            f"{line.amount} {line.article_name}{'s' * (line.amount > 1)}" for line in first.order_positions)),
        ("WarehouseOrder", f"{assigned.order_id}: " + ", ".join(
            f"{pick.amount} at {pick.pick_node}" for pick in assigned.pick_positions)),
        ("BatchObject", "orders " + " and ".join(str(order.order_id) for order in route.batch.orders)
         + " on one cart"),
        ("Route", f"{route.distance:g} m"),
        ("Job", f"{entry.job.n_picks} picks, due at {entry.job.due_date:g} s"),
        ("ScheduledJob", f"picker {entry.resource_id}, {entry.start_time:g} s to {entry.end_time:g} s"),
    ]
    steps = [("GreedyItemAssignment", "StorageLocations", "goods and amounts"),
             ("FifoBatching", "PickCart", "boxes and capacity"),
             ("SShapeRouting", "LayoutNetwork", "distances"),
             ("build_jobs", "Order", "arrival, due date"),
             ("EDDScheduling", "Resource", "speed, pick and setup time")]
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


def _graph(title, layout, columns, rows, width, notes):
    """The graph with its cross aisles, start and end. `columns` and `rows` map coordinates to pixels."""
    height = max(rows.values()) + 44
    at = lambda node: (columns[node[0]], rows[node[1]])
    lines = [f'<rect x="3" y="3" width="{width - 6}" height="{height - 6}" rx="22" fill="{PANEL}" '
             f'stroke="{GREEN}" stroke-width="2" stroke-dasharray="13 6"/>',
             text(width / 2, 29, title, "middle", 16, True)]
    network = layout.layout_network
    cross = {a[1] for a, b in network.graph.edges if a[1] == b[1]}
    for a, b in network.graph.edges:
        (ax, ay), (bx, by), on_cross = at(a), at(b), a[1] == b[1]
        lines.append(f'<path d="M{ax} {ay}L{bx} {by}" stroke="{NAVY if on_cross else GRAY}" '
                     f'stroke-width="{3 if on_cross else 1.5}"/>')
    ends = (network.start_node, network.end_node)
    for node in network.graph.nodes:
        x, y = at(node)
        if node in ends:
            lines.append(f'<rect x="{x - 9}" y="{y - 9}" width="18" height="18" fill="white" stroke="{NAVY}" '
                         f'stroke-width="2"/>')
        elif node[1] in cross:
            color = GREEN if node == network.closest_node_to_start else NAVY
            lines.append(f'<circle cx="{x}" cy="{y}" r="{7 if color == GREEN else 5}" fill="{color}"/>')
        else:
            lines.append(f'<rect x="{x - 7}" y="{y - 7}" width="14" height="14" fill="white" stroke="{NAVY}" '
                         f'stroke-width="2"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{FONT}">{"".join(lines + notes)}</svg>')


def _label(x, y, name, detail, anchor="start"):
    return text(x, y, name, anchor, bold=True) + text(x, y + 16, detail, anchor, 12)


def _measure(x1, y1, x2, y2, name, x, y, anchor="start"):
    """A length with a tick at both ends."""
    tick = "v8m0 -4" if y1 == y2 else "h8m-4 0"
    shift = (0, -4) if y1 == y2 else (-4, 0)
    ticks = "".join(f"M{px + shift[0]} {py + shift[1]}{tick}" for px, py in ((x1, y1), (x2, y2)))
    return (f'<path d="M{x1} {y1}L{x2} {y2}{ticks}" fill="none" stroke="{GREEN}" stroke-width="1.5"/>'
            + text(x, y, name, anchor, 12))


def nodes(example):
    """The special nodes of the graph and the distances of the parameters."""
    layout = example["layout"]
    network = layout.layout_network
    aisles = sorted({x for x, _ in network.graph})
    front, rear = layout.graph_data.min_aisle_position, layout.graph_data.max_aisle_position
    columns = {aisle: 250 + 80 * i for i, aisle in enumerate(aisles)}
    rows = {y: 90 + 48 * (rear - y) for y in range(front, rear + 1)}
    rows[network.start_node[1]] = rows[front] + 52
    first, last = columns[aisles[0]], columns[aisles[-1]]
    entry, start = network.closest_node_to_start, network.start_node
    notes = [text(columns[a], 66, f"aisle {a}", "middle", 12) for a in aisles]
    notes += [
        _label(last + 32, rows[rear] - 2, f"max_aisle_position = {rear}", "rear cross aisle"),
        _label(last + 32, rows[front] - 2, f"min_aisle_position = {front}", "front cross aisle"),
        _label(first - 24, rows[front] - 2, "closest_node_to_start", f"node {entry}", "end"),
        _label(first - 24, rows[start[1]] - 2, "start_node, end_node", f"node {start}", "end"),
        _label(first - 24, rows[2] - 2, "storage location", f"node {(aisles[0], 2)}", "end"),
        _measure(columns[2], rows[rear] + 20, columns[3], rows[rear] + 20, "dist_aisle",
                 (columns[2] + columns[3]) / 2, rows[rear] + 36, "middle"),
        _measure(last + 20, rows[3], last + 20, rows[2], "dist_pick_locations", last + 32,
                 (rows[3] + rows[2]) / 2 + 4),
        _measure(last + 20, rows[1], last + 20, rows[front] - 4, "dist_bottom_to_pick_location", last + 32,
                 (rows[1] + rows[front]) / 2 - 6),
        _measure(first + 16, rows[front] + 8, first + 16, rows[start[1]], "dist_start, dist_end", first + 28,
                 rows[front] + 34),
    ]
    return _graph("Nodes and distances", layout, columns, rows, 720, notes)


def explicit(_):
    """The layout of examples/explicit_layout.py. The arcs are drawn to scale and show their length."""
    layout = explicit_layout.explicit_layout()
    network = layout.layout_network
    distances, unit = network.distance_matrix, 38
    front, rear = layout.graph_data.min_aisle_position, layout.graph_data.max_aisle_position
    aisles, entry = sorted({x for x, _ in network.graph}), network.closest_node_to_start
    columns = {a: 186 + unit * distances.at[entry, (a, front)] for a in aisles}
    bottom = 76 + unit * distances.at[entry, (entry[0], rear)]
    rows = {y: bottom - unit * distances.at[entry, (entry[0], y)] for y in range(front, rear + 1)}
    rows[network.start_node[1]] = bottom + unit * distances.at[network.start_node, entry]
    notes = []
    for a, b, length in network.graph.edges(data="weight"):
        (ax, ay), (bx, by) = (columns[a[0]], rows[a[1]]), (columns[b[0]], rows[b[1]])
        notes.append(text((ax + bx) / 2, ay - 9, f"{length:g}", "middle", 12) if ay == by
                     else text(ax + 11, (ay + by) / 2 + 4, f"{length:g}", size=12))
    left, right = columns[aisles[0]] - 20, columns[aisles[-1]] + 24
    notes += [
        _label(left, rows[front] - 6, "closest_node_to_start", entry, "end"),
        _label(left, rows[network.start_node[1]] - 0, "start_node", network.start_node, "end"),
        _label(right, rows[network.end_node[1]] - 0, "end_node", network.end_node),
        _label(right, rows[rear] - 2, "rear cross aisle", f"y = {rear}"),
        _label(right, rows[front] - 6, "front cross aisle", f"y = {front}"),
    ]
    return _graph("Layout from nodes and arcs", layout, columns, rows, right + 130, notes)


def blocks(_):
    """The layout of two_blocks() in examples/layouts.py."""
    layout = layouts.two_blocks()
    network, parameters = layout.layout_network, layout.graph_data
    height = parameters.n_pick_locations + 1
    columns = {a: 190 + 110 * (a - 1) for a in range(1, parameters.n_aisles + 1)}
    rows = {y: 76 + 44 * (parameters.max_aisle_position - y) for y in range(-1, parameters.max_aisle_position + 1)}
    left, right = columns[1] - 24, columns[parameters.n_aisles] + 28
    names = ["front cross aisle", *["shared cross aisle"] * (parameters.n_blocks - 1), "rear cross aisle"]
    notes = [_label(right, rows[i * height] - 2, name, f"y = {i * height}") for i, name in enumerate(names)]
    notes += [_label(left, (rows[i * height] + rows[(i + 1) * height]) / 2, f"block {i + 1}",
                     f"{parameters.n_pick_locations} locations per aisle", "end") for i in range(parameters.n_blocks)]
    notes.append(_label(left, rows[-1] - 2, "start_node, end_node", f"node {network.start_node}", "end"))
    return _graph("Two blocks", layout, columns, rows, right + 160, notes)


DRAWINGS = {"chain": chain, "layout": layout, "nodes": nodes, "blocks": blocks, "explicit": explicit, "storage": storage, "orders": orders, "tour": tour}
