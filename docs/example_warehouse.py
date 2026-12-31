"""A small warehouse for the tests and the documentation."""

import networkx as nx
import numpy as np
import pandas as pd

from ware_ops_algos.algorithms import BatchObject, PickPosition, WarehouseOrder
from ware_ops_algos.domain_models import Location

START = (1, -1)
PICKS = [(1, 1), (2, 2), (2, 3), (2, 4), (3, 2), (3, 4), (4, 4)]  # in example()


class Warehouse:
    """Parallel aisles with a cross aisle at the front (0) and at the rear.

    The start point is in front of `start_aisle`.
    """

    def __init__(self, n_aisles, n_locations, dist_aisle=1, dist_pick_locations=1, start_aisle=1):
        rear = n_locations + 1
        start = (start_aisle, -1)
        graph = nx.Graph()
        graph.add_edge(start, (start_aisle, 0), weight=1)
        for aisle in range(1, n_aisles + 1):
            for y in range(rear):
                graph.add_edge((aisle, y), (aisle, y + 1),
                               weight=1 if y in (0, n_locations) else dist_pick_locations)
            if aisle < n_aisles:
                for y in (0, rear):
                    graph.add_edge((aisle, y), (aisle + 1, y), weight=dist_aisle)
        nodes = list(graph.nodes)
        matrix = pd.DataFrame(nx.floyd_warshall_numpy(graph, nodelist=nodes))
        matrix.index = matrix.columns = pd.MultiIndex.from_tuples(nodes)
        index = {node: i for i, node in enumerate(nodes)}
        predecessors, _ = nx.floyd_warshall_predecessor_and_distance(graph)
        predecessor_matrix = np.full((len(nodes), len(nodes)), -1)
        for source, row in predecessors.items():
            for target, node in row.items():
                predecessor_matrix[index[source], index[target]] = index[node]

        self.locations = [(a, y) for a in range(1, n_aisles + 1) for y in range(1, rear)]
        self.arguments = dict(
            start_node=start, end_node=start, closest_node_to_start=(start_aisle, 0),
            min_aisle_position=0, max_aisle_position=rear, distance_matrix=matrix,
            predecessor_matrix=predecessor_matrix, node_list=nodes, node_to_idx=index,
            idx_to_node=dict(enumerate(nodes)),
        )
        self.aisles = dict(
            n_aisles=n_aisles, n_pick_locations=n_locations, dist_aisle=dist_aisle,
            dist_pick_locations=dist_pick_locations, dist_aisle_location=1, dist_start=1, dist_end=1,
        )
        self._distance = matrix.values, index

    def distance(self, a, b):
        values, index = self._distance
        return values[index[a], index[b]]

    def route(self, router, nodes, **arguments):
        return router(**self.arguments, **arguments).solve(batch_at(nodes)).route


def batch_at(nodes):
    """A batch with one order that has one pick at each node."""
    picks = tuple(PickPosition(order_number=1, article_id=i, location=Location(node), amount=1)
                  for i, node in enumerate(nodes))
    return BatchObject(batch_id=0, orders=[WarehouseOrder(1, pick_positions=picks)])


def example():
    """The warehouse of the documentation: 4 aisles with 4 locations each, all steps have length 1."""
    return Warehouse(4, 4)
