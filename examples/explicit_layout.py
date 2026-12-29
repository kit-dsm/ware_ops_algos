"""A layout from explicit nodes and arcs; see docs/source/warehouse_model.rst."""

import networkx as nx
from scipy.sparse.csgraph import floyd_warshall

from ware_ops_algos.domain_models import LayoutData, LayoutNetwork, LayoutType
from ware_ops_algos.domain_models.layout.graph_generators import (
    ExplicitGraphGenerator, distance_matrix_generator,
)


def explicit_graph() -> nx.Graph:
    nodes = {
        "start": (1, -1, "start"), "end": (3, -1, "end"),
        "f1": (1, 0, "front"), "a1": (1, 1, "storage"),
        "b1": (1, 2, "storage"), "r1": (1, 3, "rear"),
        "f2": (2, 0, "front"), "a2": (2, 1, "storage"),
        "b2": (2, 2, "storage"), "r2": (2, 3, "rear"),
        "f3": (3, 0, "front"), "a3": (3, 1, "storage"),
        "b3": (3, 2, "storage"), "r3": (3, 3, "rear"),
    }
    arcs = [
        ("start", "f1", 1), ("f3", "end", 1),
        ("f1", "a1", 1), ("a1", "b1", 2), ("b1", "r1", 1),
        ("f2", "a2", 1), ("a2", "b2", 2), ("b2", "r2", 1),
        ("f3", "a3", 1), ("a3", "b3", 2), ("b3", "r3", 1),
        ("f1", "f2", 3), ("f2", "f3", 5), ("r1", "r2", 3), ("r2", "r3", 5),
    ]
    generator = ExplicitGraphGenerator(nodes, arcs)
    generator.populate_graph()
    return generator.G


def explicit_layout() -> LayoutData:
    graph = explicit_graph()
    _, predecessors = floyd_warshall(nx.to_scipy_sparse_array(graph), directed=False,
                                     return_predecessors=True)
    network = LayoutNetwork(
        graph=graph, node_list=list(graph.nodes),
        distance_matrix=distance_matrix_generator(graph), predecessor_matrix=predecessors,
        start_node=(1, -1), end_node=(3, -1), closest_node_to_start=(1, 0),
        min_aisle_position=0, max_aisle_position=3,
    )
    return LayoutData(LayoutType.CONVENTIONAL, layout_network=network)


if __name__ == "__main__":
    distances = explicit_layout().layout_network.distance_matrix
    print(f"{distances.at[(1, 2), (3, 1)]:g} m")
