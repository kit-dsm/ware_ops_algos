"""Draws the class diagrams of the documentation. The fields and the relations are read from the classes."""

import inspect
from dataclasses import fields, is_dataclass
from typing import get_args, get_origin, get_type_hints

from drawings import FONT, GREEN, NAVY, PANEL, PICK, text

from ware_ops_algos import algorithms, domain_models
from ware_ops_algos.algorithms.algorithm_interfaces import AlgorithmSolution

# Each list is a column, from top to bottom. None leaves a place empty.
DATA = [["LayoutData", "LayoutParameters", "LayoutNetwork"], ["StorageLocations", "Stock", "Location", "BoundingBox"],
        ["Articles", "Article"], ["OrdersDomain", "Order", "OrderPosition"], ["Resources", "Resource", "PickCart"]]
RESULTS = [["ItemAssignmentSolution", "WarehouseOrder", "PickPosition"], ["BatchingSolution", "BatchObject"],
           ["RoutingSolution", "Route", "RouteNode"], [None, "Job"], ["SchedulingSolution", "ScheduledJob"]]
# The object belongs to another one, or it comes from the previous planning step.
REFERS = {("Stock", "location"), ("PickPosition", "location"), ("Resource", "pick_cart"), ("BatchObject", "orders"),
          ("Route", "batch"), ("Job", "route"), ("ScheduledJob", "job")}
IDENTIFIERS = {"article_id": "Article", "order_id": "Order", "resource_id": "Resource"}
LINE, HEAD, GAP, STEP = 17, 26, 38, 38  # sizes in pixels
SHOWN = {name for column in DATA + RESULTS for name in column if name}


def get_class(name):
    return getattr(domain_models, name, None) or getattr(algorithms, name)


def attributes(name):
    """The attributes of a class with their types, without those that all solutions have."""
    one = get_class(name)
    if issubclass(one, tuple):
        return get_type_hints(one)
    if not is_dataclass(one):
        hints = get_type_hints(one.__init__)
        return {key: hints[key] for key in inspect.signature(one).parameters}
    hints = get_type_hints(one)
    general = {field.name for field in fields(AlgorithmSolution)} if issubclass(one, AlgorithmSolution) else set()
    return {field.name: hints[field.name] for field in fields(one)
            if field.name not in general and not field.name.startswith("_")}


def relation(hint):
    """The class in a type and how many objects of it there are, or None."""
    parts = [part for part in get_args(hint) if part not in (type(None), ...)]
    many = get_origin(hint) in (list, tuple)
    for part in parts:
        found = relation(part)
        if found:
            optional = type(None) in get_args(hint)
            return found[0], "*" if many or found[1] == "*" else "0..1" if optional else found[1]
    return (hint.__name__, "1") if getattr(hint, "__name__", None) in SHOWN else None


def relations(name):
    """The attributes of a class that hold objects of other classes: attribute, class, number, contained or not."""
    for attribute, hint in attributes(name).items():
        found = relation(hint)
        if found:
            yield attribute, *found, (name, attribute) not in REFERS


def _rows(name, drawn):
    """The lines of a box. An arrow names a class that is not connected by a line."""
    others = {attribute: other for attribute, other, *_ in relations(name) if other not in drawn}
    for attribute in attributes(name):
        other = others.get(attribute) or IDENTIFIERS.get(attribute)
        yield f"{attribute} → {other}" if other and other != name else attribute


def _box(x, y, width, name, rows):
    height = HEAD + LINE * len(rows) + 8
    return (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="white" stroke="{NAVY}" stroke-width="1.5"/>'
            f'<rect x="{x}" y="{y}" width="{width}" height="{HEAD}" fill="{PICK}" stroke="{NAVY}" stroke-width="1.5"/>'
            + text(x + width / 2, y + 18, name, "middle", bold=True)
            + "".join(text(x + 8, y + HEAD + LINE * (i + 1) - 2, row, size=12) for i, row in enumerate(rows)))


def _line(points, contained, number=""):
    """A line from a class to the one that it contains or refers to."""
    (x, y), (x2, y2), (end_x, end_y) = points[0], points[-2], points[-1]
    path = "L".join(f"{a} {b}" for a, b in points)
    dash = "" if contained else ' stroke-dasharray="5 3"'
    drawn = f'<path d="M{path}" fill="none" stroke="{NAVY}" stroke-width="1.5"{dash}/>'
    if contained:
        sideways = points[1][1] == y
        towards = -1 if sideways and points[1][0] < x else 1
        drawn += (f'<path d="M{x} {y}l{6 * towards} -4l{6 * towards} 4l{-6 * towards} 4z" fill="{NAVY}"/>' if sideways
                  else f'<path d="M{x} {y}l-4 6l4 6l4 -6z" fill="{NAVY}"/>')
    else:
        dx, dy = (end_x > x2) - (end_x < x2), (end_y > y2) - (end_y < y2)
        drawn += (f'<path d="M{end_x - 7 * dx - 4 * dy} {end_y - 7 * dy - 4 * dx}L{end_x} {end_y}'
                  f'L{end_x - 7 * dx + 4 * dy} {end_y - 7 * dy + 4 * dx}" fill="none" stroke="{NAVY}" stroke-width="1.5"/>')
    if end_x == x2:  # from above
        return drawn + text(end_x + 7, end_y - 5, number, size=12)
    if end_x > x2:  # past another class
        return drawn + text(x2 - 5, end_y - 5, number, "end", size=12)
    return drawn + text(end_x + 9, end_y - 5, number, size=12)


def diagram(columns, top=None, aligned=False):
    """The classes in columns, optionally below a class that contains the first class of each column.

    With `aligned`, the classes in the same row begin at the same height.
    """
    drawn = {name for column in columns for name in column if name}
    rows = {name: list(_rows(name, drawn)) for name in drawn}
    heights = {name: HEAD + LINE * len(rows[name]) + 8 for name in drawn}
    first = 20 + (HEAD + LINE + 8 + STEP if top else 0)
    x, boxes = 38, {}
    for column in columns:
        width = max(max(7.6 * len(name), *(6.3 * len(row) for row in rows[name])) + 18 for name in column if name)
        y = first
        for i, name in enumerate(column):
            if name:
                boxes[name] = x, y, round(width)
            level = [other[i] for other in columns if i < len(other) and other[i]] if aligned else [name]
            y += max(heights[one] for one in level) + STEP
        x += round(width) + GAP
    width = x - GAP + 20
    bottom = max(boxes[name][1] + heights[name] for name in drawn)
    height = bottom + 50

    parts = [f'<rect x="3" y="3" width="{width - 6}" height="{height - 6}" rx="22" fill="{PANEL}" stroke="{GREEN}" '
             'stroke-width="2" stroke-dasharray="13 6"/>']
    if top:
        parts.append(_box(38, 20, width - 58, top, [", ".join(attributes(top))]))
        for _, other, number, contained in relations(top):
            box = boxes[other]
            parts.append(_line([(box[0] + box[2] / 2, first - STEP), (box[0] + box[2] / 2, first)], contained, number))
    places = {name: (i, column.index(name)) for i, column in enumerate(columns) for name in column if name}
    for name in boxes:
        x, y, wide = boxes[name]
        for _, other, number, contained in relations(name):
            if other not in drawn:
                continue
            (column, row), (other_column, other_row) = places[name], places[other]
            to_x, to_y, to_wide = boxes[other]
            if column == other_column and other_row == row + 1:
                line = [(x + wide / 2, y + heights[name]), (x + wide / 2, to_y)]
            elif column == other_column and other_row > row:  # past the class between them
                line = [(x, y + 13), (x - 11, y + 13), (x - 11, to_y + 13), (x, to_y + 13)]
            elif row == other_row and other_column == column - 1:
                line = [(x, y + 13), (to_x + to_wide, y + 13)]
            else:
                raise ValueError(f"there is no place for the line from {name} to {other}")
            parts.append(_line(line, contained, number))
    parts += [_box(*boxes[name], name, rows[name]) for name in boxes]
    y = height - 22
    parts += [_line([(38, y - 4), (68, y - 4)], True), text(76, y, "contains", size=12),
              _line([(148, y - 4), (178, y - 4)], False), text(186, y, "refers to", size=12),
              text(258, y, "order_id → Order: refers to a class by its identifier or in the other diagram", size=12)]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'font-family="{FONT}">{"".join(parts)}</svg>')


DRAWINGS = {
    "data": lambda: diagram(DATA, top="BaseWarehouseDomain"),
    "results": lambda: diagram(RESULTS, aligned=True),
}
