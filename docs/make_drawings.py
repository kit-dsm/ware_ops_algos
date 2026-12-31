"""Creates the drawings and the table of the documentation from the real algorithms."""

from contextlib import redirect_stdout
from io import StringIO

import class_drawings
import pick_two_orders
import warehouse_drawings
from drawings import PICK, figure, panel
from example_warehouse import PICKS, example

from ware_ops_algos.algorithms import (
    ClarkAndWrightBatching, LargestGapRouting, MidpointRouting, NearestNeighborRouting,
    OrderNrFifoBatching, PickPosition, RatliffRosenthalRouting, ReturnRouting, SShapeRouting,
    WarehouseOrder,
)
from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.algorithms.routing.routing import UShapeRouting
from ware_ops_algos.domain_models import Article, Articles, ArticleType, DimensionType, Location, PickCart

WAREHOUSE = example()
AISLES, LOCATIONS = WAREHOUSE.layout.layout_parameters.n_aisles, WAREHOUSE.layout.layout_parameters.n_pick_locations
LAYOUTS = {"conventional": "parallel aisles", "any": "any"}  # type in the algorithm card
TOUR = dict(gen_tour=True, gen_item_sequence=True)

# Name of the drawing: title, router, short description
ROUTERS = {
    "s_shape": ("S-shape", SShapeRouting, "Aisles are traversed completely, in alternating directions"),
    "return": ("Return", ReturnRouting, "Every aisle is entered and left at the front"),
    "midpoint": ("Midpoint", MidpointRouting,
                 "The front half is collected from the front, the rear half from the rear"),
    "largest_gap": ("Largest gap", LargestGapRouting, "The largest gap of an aisle is not traversed"),
    "nearest_neighbor": ("Nearest neighbor", NearestNeighborRouting,
                         "The nearest remaining pick is visited next"),
    "u_shape": ("U-shape", UShapeRouting, "The right lane is followed to the rear, the left lane back"),
    "ratliff_rosenthal": ("Ratliff/Rosenthal", RatliffRosenthalRouting,
                          "A shortest tour is determined by dynamic programming"),
}
U_SHAPE_PICKS = [(1, 2), (2, 1), (2, 3), (3, 4), (4, 2)]


def tour(name):
    """The picks and the tour of a router in the example."""
    router = ROUTERS[name][1]
    picks = U_SHAPE_PICKS if name == "u_shape" else PICKS
    return picks, WAREHOUSE.route(router, picks, **TOUR)


def draw(title, colors, route, u_shape=False):
    return panel(title, f"{route.distance:g}", AISLES, LOCATIONS, colors, route.path, u_shape)


def routing(name):
    picks, route = tour(name)
    return figure([draw(ROUTERS[name][0], dict.fromkeys(picks, PICK), route, name == "u_shape")], 1)


def routing_table():
    lines = [".. list-table::", "   :header-rows: 1", "", "   * - Router", "     - Description",
             "     - Layout", "     - Blocks", "     - Lanes per aisle", "     - Distance in the example"]
    cards = {card.implementation["class_name"]: card.requirements["layout"] for card in load_packaged_algo_cards()}
    for name, (title, router, description) in ROUTERS.items():
        layout = cards[router.__name__]
        constraints = layout.get("constraints", {})
        blocks, lanes = (constraints.get(feature, {}).get("equals", "any")
                         for feature in ("n_blocks", "lanes_per_aisle"))
        u_shape = name == "u_shape"
        distance = "other warehouse" if u_shape else f"{tour(name)[1].distance:g}"
        lines += [f"   * - `{title}`_", f"     - {description}", f"     - {LAYOUTS[layout['type'][0]]}",
                  f"     - {blocks}", f"     - {lanes}", f"     - {distance}"]
    return "\n".join(lines) + "\n"


def batching():
    """Four orders, two fit on the cart. Every order has its own color. For the batching page."""
    colors = {1: PICK, 2: "#ffd58a", 3: "#c9c3ff", 4: "#ffb3ab"}
    locations = {1: [(1, 2), (1, 4)], 2: [(3, 3), (4, 1)], 3: [(1, 1), (2, 3)], 4: [(3, 1), (4, 4)]}
    orders = [WarehouseOrder(i, pick_positions=tuple(PickPosition(i, 1, Location(node), 1) for node in nodes))
              for i, nodes in locations.items()]
    cart = PickCart([DimensionType.ORDERS], [2], n_boxes=1, box_can_mix_orders=True)
    articles = Articles(ArticleType.STANDARD, [Article(1)])
    panels = []
    for name, algorithm in [
        ("FIFO", OrderNrFifoBatching(cart, articles)),
        ("Savings", ClarkAndWrightBatching(cart, articles, routing_class=SShapeRouting,
                                           layout=WAREHOUSE.layout))]:
        for number, batch in enumerate(algorithm.solve(orders).batches, 1):
            nodes = {node: colors[order.order_id] for order in batch.orders for node in locations[order.order_id]}
            route = WAREHOUSE.route(SShapeRouting, list(nodes), **TOUR)
            panels.append(draw(f"{name}, tour {number}", nodes, route))
    return figure(panels, 2)


def write(folder):
    """Writes the files that the pages use."""
    folder.mkdir(exist_ok=True)
    for name in ROUTERS:
        (folder / f"{name}.svg").write_text(routing(name), encoding="utf-8")
    with redirect_stdout(StringIO()):
        example = pick_two_orders.main()
    for name, drawing in warehouse_drawings.DRAWINGS.items():
        (folder / f"warehouse_{name}.svg").write_text(drawing(example), encoding="utf-8")
    for name, drawing in class_drawings.DRAWINGS.items():
        (folder / f"classes_{name}.svg").write_text(drawing(), encoding="utf-8")
    (folder / "routing_table.rst").write_text(routing_table(), encoding="utf-8")
