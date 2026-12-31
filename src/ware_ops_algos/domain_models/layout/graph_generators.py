from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from ware_ops_algos.domain_models.layout.models import LayoutParameters


def generate_parallel_aisles(parameters: LayoutParameters) -> nx.Graph:
    """Create the graph of parallel aisles with one or several blocks.

    Node `(a, y)` lies in aisle `a = 1, 2, ...`. With `n` storage locations per aisle in each block, the
    cross aisles are at `y = 0, n + 1, 2 * (n + 1), ...`, and all other nodes are storage locations. Two
    adjacent blocks share one cross aisle.

    The start and the end of the tours are not included. They are connected with `graph.add_edge(...)`.
    """
    needed = ["n_pick_locations", "dist_front_to_pick_location", "dist_rear_to_pick_location"]
    if parameters.n_aisles > 1:
        needed.append("dist_aisle")
    if parameters.n_pick_locations != 1:
        needed.append("dist_pick_locations")
    parameters.require(*needed)
    if parameters.lanes_per_aisle != 1:
        raise ValueError("the parameters do not state the distance between the lanes of an aisle, so the graph "
                         "has to be created without generate_parallel_aisles")

    aisles = range(1, parameters.n_aisles + 1)
    n, height = parameters.n_pick_locations, parameters.n_pick_locations + 1
    cross_aisles = range(0, parameters.n_blocks * height + 1, height)
    stated = parameters.cross_aisles
    if stated != (cross_aisles[0], cross_aisles[-1]):
        raise ValueError(f"the graph has its front and rear cross aisle at {(cross_aisles[0], cross_aisles[-1])}, "
                         f"but the parameters state {stated}")

    graph = nx.Graph()
    graph.add_nodes_from((a, y) for a in aisles for y in range(cross_aisles[-1]) if y % height)
    graph.add_nodes_from((a, y) for y in cross_aisles for a in aisles)
    for a in aisles:
        for front, rear in pairwise(cross_aisles):
            graph.add_edge((a, front), (a, front + 1), weight=parameters.dist_front_to_pick_location)
            graph.add_edge((a, front + n), (a, rear), weight=parameters.dist_rear_to_pick_location)
            for y in range(front + 1, front + n):
                graph.add_edge((a, y), (a, y + 1), weight=parameters.dist_pick_locations)
    for y in cross_aisles:
        for a, b in pairwise(aisles):
            graph.add_edge((a, y), (b, y), weight=parameters.dist_aisle)
    return graph


def generate_from_arcs(vertices: dict, arcs: list[tuple], directed: bool = False) -> nx.Graph:
    """Create a graph from vertices and arcs, for example from a data file.

    Args:
        vertices: The coordinates and the type of each vertex, `{name: (x, y, type)}`. The node of the graph
            is the pair `(x, y)`.
        arcs: The two names and the length of each arc, `(name, name, length)`.
        directed: Each arc can be used only from the first to the second vertex.
    """
    graph = nx.DiGraph() if directed else nx.Graph()
    for x, y, name in vertices.values():
        graph.add_node((x, y), type=name)
    for a, b, length in arcs:
        unknown = [vertex for vertex in (a, b) if vertex not in vertices]
        if unknown:
            raise ValueError(f"arc ({a}, {b}) uses {unknown}, but there is no such vertex")
        graph.add_edge(vertices[a][:2], vertices[b][:2], weight=length)
    return graph
