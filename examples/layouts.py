"""Layouts with two blocks, with a start at any aisle and with any shape; see docs/source/warehouse_model.rst."""

import networkx as nx

from ware_ops_algos.domain_models import (
    LayoutData, LayoutNetwork, LayoutParameters, LayoutType, generate_parallel_aisles,
)


def two_blocks() -> LayoutData:
    parameters = LayoutParameters(
        n_aisles=3, n_pick_locations=2, n_blocks=2, dist_aisle=3, dist_pick_locations=2,
        dist_bottom_to_pick_location=1, dist_top_to_pick_location=1)
    graph = generate_parallel_aisles(parameters)
    depot = (2, -1)  # in front of the aisle in the middle
    graph.add_edge(depot, (2, 0), weight=1)
    network = LayoutNetwork(graph, start_node=depot, end_node=depot)
    return LayoutData(LayoutType.CONVENTIONAL, network, parameters)


def start_at_any_aisle() -> LayoutData:
    parameters = LayoutParameters(
        n_aisles=4, n_pick_locations=4, dist_aisle=3, dist_pick_locations=1,
        dist_bottom_to_pick_location=1, dist_top_to_pick_location=1)
    graph = generate_parallel_aisles(parameters).to_directed()
    for aisle in range(1, 5):
        graph.add_edge("start", (aisle, 0), weight=0)
        graph.add_edge((aisle, 0), "end", weight=0)
    network = LayoutNetwork(graph, start_node="start", end_node="end")
    return LayoutData(LayoutType.CONVENTIONAL, network, parameters)


def own_layout() -> LayoutData:
    graph = nx.DiGraph()
    for a, b, length in [("depot", "hall", 5), ("hall", "shelf 1", 4), ("hall", "shelf 2", 6)]:
        graph.add_edge(a, b, weight=length)
        graph.add_edge(b, a, weight=length)
    graph.add_edge("shelf 1", "shelf 2", weight=3)  # one-way
    network = LayoutNetwork(graph, start_node="depot", end_node="depot")
    return LayoutData(LayoutType.UNCONVENTIONAL, network)


if __name__ == "__main__":
    distances = two_blocks().layout_network.distance_matrix
    print(f"{distances.at[(1, 2), (3, 4)]:g} m")
    distances = own_layout().layout_network.distance_matrix
    print(f"{distances.at['shelf 1', 'shelf 2']:g} m, back {distances.at['shelf 2', 'shelf 1']:g} m")
