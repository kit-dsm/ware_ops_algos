"""Draws tours in a warehouse as SVG. The tours come from the routers."""

NAVY, PICK, GREEN, PANEL, GRAY = "#002d4c", "#b7fff5", "#276738", "#eef1f3", "#9aa7b1"
FONT = "Arial, Liberation Sans, sans-serif"
AISLE, ROW, RACK, LANE, BORDER = 46, 27, 21, 4, 14  # sizes in pixels


def steps(route):
    """The route in steps between neighbouring aisles and locations."""
    points = [route[0]]
    for x, y in route[1:]:
        while points[-1] != (x, y):
            a, b = points[-1]
            points.append((a, b + (y > b) - (y < b)) if a == x else (a + (x > a) - (x < a), b))
    return points


def _crossings(path):
    """How often the line of a tour crosses itself."""
    flat, upright = [], []
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        if ay == by and ax != bx:
            flat.append((ay, min(ax, bx), max(ax, bx)))
        elif ax == bx and ay != by:
            upright.append((ax, min(ay, by), max(ay, by)))
    return sum(left < x < right and low < y < high for y, left, right in flat for x, low, high in upright)


def _tour(route, position):
    """The line of the tour. The picker walks on the left or on the right, whichever crosses less."""
    path = min((_line(route, position, lane) for lane in (LANE, -LANE)), key=_crossings)
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in path)


def _line(route, position, lane):
    """The corners of the tour. Ways that are walked in both directions get two lanes."""
    points = [point for point in steps(route) if point[1] >= 0]  # the start point covers the first step
    walked = set(zip(points, points[1:]))
    two_lanes = {a[1] for a, b in walked if a[1] == b[1] and (b, a) in walked}  # cross aisles
    lines = []
    for a, b in zip(points, points[1:]):
        (ax, ay), (bx, by) = position(a), position(b)
        length = abs(bx - ax) + abs(by - ay)
        ux, uy = (bx - ax) / length, (by - ay) / length
        side = lane if (b, a) in walked or uy == 0 and a[1] in two_lanes else 0
        dx, dy = uy * side, -ux * side  # left of the walking direction
        lines.append(((ax + dx, ay + dy), (bx + dx, by + dy), ux != 0))
    path = [lines[0][0]]
    for (_, end, flat), (start, _, next_flat) in zip(lines, lines[1:]):
        if flat != next_flat:  # corner
            path.append((start[0], end[1]) if flat else (end[0], start[1]))
        else:  # straight on, change of lane or turn
            path += [end, start]
    path.append(lines[-1][1])
    return path


def text(x, y, content, anchor="start", size=13, bold=False):
    weight = ' font-weight="bold"' if bold else ""
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}"{weight} '
            f'fill="{NAVY}">{content}</text>')


def _way(points, color, width):
    return (f'<path d="M{"L".join(f"{x} {y}" for x, y in points)}" fill="none" stroke="{color}" '
            f'stroke-width="{width}"/>')


def _dot(point, radius, color):
    return f'<circle cx="{point[0]}" cy="{point[1]}" r="{radius}" fill="{color}"/>'


def _columns(n_aisles, u_shape):
    """Where the picker walks, where the racks stand, and where the last rack ends."""
    if not u_shape:
        lanes = [BORDER + 14 + aisle * AISLE for aisle in range(n_aisles)]
        return lanes, [lane + AISLE / 2 for lane in lanes], BORDER + n_aisles * AISLE
    lanes, racks = [], []
    for pair in range(n_aisles // 2):  # rack, lane, lane, rack
        left = BORDER + 8 + pair * (3 * AISLE - 14)
        lanes += [left + RACK + 12, left + RACK + 12 + AISLE - 14]
        racks += [left + RACK / 2, lanes[-1] + 12 + RACK / 2]
    return lanes, racks, racks[-1] + RACK / 2


def panel(title, note, n_aisles, n_locations, picks, route=None, u_shape=False,
          labels=None, network=None, way=(), side=(0, "")):
    """One warehouse with a tour. `picks` maps a location to its color.

    With `u_shape`, two lanes are one aisle with racks on the outside. `labels` maps a location to a
    text, `network` is a graph to draw, `way` are nodes to mark in it. `side` is the width and the
    content of a part to the right of the warehouse.
    """
    lanes, racks, end = _columns(n_aisles, u_shape)
    warehouse = end + BORDER + 16
    width = warehouse + side[0]
    top = BORDER + 46
    front = top + n_locations * ROW + 10
    height = front + 34

    def position(node):
        x, y = node
        return lanes[x - 1], {0: front, n_locations + 1: top - 10}.get(y, front - 10 - (y - 0.5) * ROW)

    parts = [f'<rect x="3" y="3" width="{width - 6}" height="{height - 6}" rx="22" fill="{PANEL}" '
             f'stroke="{GREEN}" stroke-width="2" stroke-dasharray="13 6"/>',
             f'<text x="{width / 2}" y="29" text-anchor="middle" font-size="16" font-weight="bold" '
             f'fill="{NAVY}">{title}</text>']
    for aisle in range(1, n_aisles + 1):
        for y in range(1, n_locations + 1):
            middle = position((aisle, y))[1]
            parts.append(f'<rect x="{racks[aisle - 1] - RACK / 2}" y="{middle - RACK / 2}" width="{RACK}" '
                         f'height="{RACK}" fill="{picks.get((aisle, y), "white")}" stroke="{NAVY}" stroke-width="2"/>')
            if labels and (aisle, y) in labels:
                parts.append(text(racks[aisle - 1], middle + 4.5, labels[aisle, y], "middle"))
    if network:
        inside = [node for node in network if node[1] >= 0]  # the start point covers its node
        parts += [_way([position(a), position(b)], GRAY, 1.5) for a, b in network.subgraph(inside).edges]
        parts += [_dot(position(node), 2.5, GRAY) for node in inside]
    if way:
        parts.append(_way([position(node) for node in way], GREEN, 3))
        parts += [_dot(position(node), 5, GREEN) for node in (way[0], way[-1])]
    if route:
        parts.append(f'<path d="{_tour(route, position)}" fill="none" stroke="{NAVY}" stroke-width="2" '
                     'stroke-dasharray="7 3.5"/>')
    if side[0]:
        parts.append(f'<g transform="translate({warehouse} 0)">{side[1]}</g>')
    x, y = position((1, 0))
    parts.append(f'<rect x="{x - 10}" y="{y - 8}" width="20" height="20" fill="white" stroke="{NAVY}" stroke-width="2"/>')
    parts.append(f'<text x="{width - BORDER - 6}" y="{height - 13}" text-anchor="end" font-size="13" '
                 f'fill="{NAVY}">{note}</text>')
    return width, height, "".join(parts)


def figure(panels, columns):
    """Puts panels next to each other."""
    width, height = panels[0][0] + 10, panels[0][1] + 10
    rows = -(-len(panels) // columns)
    body = "".join(f'<g transform="translate({i % columns * width} {i // columns * height})">{content}</g>'
                   for i, (_, _, content) in enumerate(panels))
    w, h = columns * width - 10, rows * height - 10
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}">{body}</svg>')
