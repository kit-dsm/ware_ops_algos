from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import Enum
from math import isclose
from typing import Any, Hashable, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import floyd_warshall

from ware_ops_algos.domain_models import BaseDomainObject
from ware_ops_algos.domain_models.layout.graph_generators import ShelfStorageGraphGenerator


class LayoutType(str, Enum):
    CONVENTIONAL = "conventional"
    UNCONVENTIONAL = "unconventional"


@dataclass
class LayoutParameters:
    """Dimensions and distances of parallel aisles. A value that the data does not state is `None`.

    Ratliff/Rosenthal calculates the tour length from these parameters, also for scattered storage. All
    other algorithms that need distances use `LayoutNetwork`. For one block, it can be created with
    `LayoutNetwork.from_parameters`.

    Attributes:
        n_aisles: Number of aisles.
        n_pick_locations: Number of storage locations per aisle in each block.
        n_blocks: Number of blocks, arranged one behind the other. Some algorithms require one block.
        dist_bottom_to_pick_location: Distance from the front cross aisle to the first storage location.
        dist_top_to_pick_location: Distance from the last storage location to the rear cross aisle.
        dist_pick_locations: Distance between adjacent storage locations of an aisle.
        dist_aisle: Distance between adjacent aisles.
        min_aisle_position: Value of `y` at the front cross aisle.
        max_aisle_position: Value of `y` at the rear cross aisle.
    """
    n_aisles: int
    n_pick_locations: Optional[int] = None
    n_blocks: int = 1
    dist_top_to_pick_location: Optional[float] = None
    dist_bottom_to_pick_location: Optional[float] = None
    dist_pick_locations: Optional[float] = None
    dist_aisle: Optional[float] = None
    min_aisle_position: Optional[int | float] = None
    max_aisle_position: Optional[int | float] = None

    def require(self, *names: str) -> None:
        """Raise an error that names the values that are missing."""
        missing = [name for name in names if getattr(self, name) is None]
        if missing:
            raise ValueError(f"the layout parameters do not state {', '.join(missing)}")


@dataclass
class LayoutNetwork:
    """Graph of the positions that a picker can take, and the distances between them.

    In a warehouse with parallel aisles, node `(a, y)` lies in aisle `a`, and `y` is the number of the
    storage location. The cross aisles have the lowest and the highest value of `y`. In other layouts, a node
    can have any name.

    Attributes:
        graph: Graph of the nodes. The `weight` of an edge is its length. In a directed graph, an edge can be
            used only in its direction.
        start_node: Node at which every tour starts.
        end_node: Node at which every tour ends.
        distance_matrix: Shortest distance from the node of the row to the node of the column. It is
            calculated from the graph, unless the data states its own distances.
        predecessor_matrix: Array that describes the shortest paths. Entry `[i, j]` is the index of the
            node before node `j` on the path from node `i`, where the indices follow `node_list`. It is
            always calculated and is needed for the path of a tour, but not for its distance.
    """
    graph: nx.Graph
    start_node: Hashable
    end_node: Hashable
    distance_matrix: Optional[pd.DataFrame] = None
    predecessor_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("start_node", "end_node"):
            if getattr(self, name) not in self.graph:
                raise ValueError(f"the {name} {getattr(self, name)} is not in the graph")
        nodes = self.node_list
        distances, self.predecessor_matrix = floyd_warshall(
            nx.to_scipy_sparse_array(self.graph, nodelist=nodes, weight="weight", dtype=float),
            directed=self.graph.is_directed(), return_predecessors=True)
        if self.distance_matrix is None:
            self.distance_matrix = pd.DataFrame(distances, index=nodes, columns=nodes)

    @classmethod
    def from_parameters(cls, parameters: LayoutParameters, start_node: tuple, end_node: tuple,
                        closest_node_to_start: tuple, closest_node_to_end: tuple,
                        dist_start: float, dist_end: float) -> LayoutNetwork:
        """Create one block of parallel aisles.

        Storage location `y` of aisle `a` is node `(a, y)`. The cross aisles are at 0 and at
        `n_pick_locations + 1`. The start and the end are connected to a node of a cross aisle.
        """
        parameters.require("n_pick_locations", "dist_aisle", "dist_pick_locations",
                           "dist_bottom_to_pick_location", "dist_top_to_pick_location")
        if parameters.n_blocks != 1:
            raise ValueError(f"the layout has {parameters.n_blocks} blocks, but only one block can be created. "
                             f"Use MultiBlockShelfStorageGraphGenerator for the graph")
        if parameters.dist_bottom_to_pick_location != parameters.dist_top_to_pick_location:
            raise ValueError("the distances at the front and at the rear of the aisles differ")
        cross_aisles = (0, parameters.n_pick_locations + 1)
        stated = (parameters.min_aisle_position, parameters.max_aisle_position)
        if any(value not in (None, position) for value, position in zip(stated, cross_aisles)):
            raise ValueError(f"the cross aisles are at {cross_aisles}, but the parameters state {stated}")
        generator = ShelfStorageGraphGenerator(
            n_aisles=parameters.n_aisles, n_pick_locations=parameters.n_pick_locations,
            dist_aisle=parameters.dist_aisle, dist_pick_locations=parameters.dist_pick_locations,
            dist_aisle_location=parameters.dist_bottom_to_pick_location,
            dist_start=dist_start, dist_end=dist_end, start_location=start_node, end_location=end_node,
            start_connection_point=closest_node_to_start, end_connection_point=closest_node_to_end)
        generator.populate_graph()
        return cls(generator.G, start_node, end_node)

    @property
    def node_list(self) -> list:
        """All nodes, in the order of `graph`."""
        return list(self.graph.nodes)

    @property
    def closest_node_to_start(self) -> Hashable:
        """Node at which the tour enters the aisles: the nearest neighbor of the start, or the start itself if
        it lies in an aisle or a cross aisle, so that a shortest path between two of its neighbors leads
        through it.
        """
        return self._closest(self.start_node, arriving=False)

    @property
    def closest_node_to_end(self) -> Hashable:
        """Node at which the tour leaves the aisles, determined as `closest_node_to_start`."""
        return self._closest(self.end_node, arriving=True)

    @property
    def dist_start(self) -> float:
        """Distance from the start to `closest_node_to_start`."""
        return self._distances()(self.start_node, self.closest_node_to_start)

    @property
    def dist_end(self) -> float:
        """Distance from `closest_node_to_end` to the end."""
        return self._distances()(self.closest_node_to_end, self.end_node)

    def _distances(self):
        index = {node: i for i, node in enumerate(self.distance_matrix.index)}
        values = self.distance_matrix.values
        return lambda a, b: float(values[index[a], index[b]])

    def _closest(self, node: Hashable, arriving: bool) -> Hashable:
        distance = self._distances()
        following = [n for n in self.graph[node] if n != node]
        previous = [n for n in self.graph.pred[node] if n != node] if self.graph.is_directed() else following
        for a in previous:
            for b in following:
                if a != b and isclose(distance(a, node) + distance(node, b), distance(a, b)):
                    return node
        if arriving:
            return min(previous, key=lambda n: distance(n, node), default=node)
        return min(following, key=lambda n: distance(node, n), default=node)


@dataclass
class LayoutData(BaseDomainObject):
    """Layout of a warehouse.

    Attributes:
        tpe: `CONVENTIONAL` for parallel aisles and `UNCONVENTIONAL` for all other layouts. Most routers
            require parallel aisles.
        layout_network: Graph and distance matrix.
        graph_data: Dimensions and distances of parallel aisles. `None` for other layouts.
    """
    tpe: LayoutType
    layout_network: LayoutNetwork
    graph_data: Optional[LayoutParameters] = None

    def router_arguments(self, aisles: bool = False) -> dict[str, Any]:
        """The values of the layout that a router needs.

        Without parallel aisles, the positions of the cross aisles are `None`, and only routers that do not
        need them can be created.

        Args:
            aisles: Add the dimensions of the aisles for Ratliff/Rosenthal.
        """
        network, parameters = self.layout_network, self.graph_data
        nodes = network.node_list
        arguments = dict(
            start_node=network.start_node, end_node=network.end_node,
            closest_node_to_start=network.closest_node_to_start,
            min_aisle_position=parameters.min_aisle_position if parameters else None,
            max_aisle_position=parameters.max_aisle_position if parameters else None,
            distance_matrix=network.distance_matrix, predecessor_matrix=network.predecessor_matrix,
            node_list=nodes, node_to_idx={node: i for i, node in enumerate(nodes)},
            idx_to_node=dict(enumerate(nodes)),
        )
        if aisles:
            if parameters is None:
                raise ValueError("the layout has no parameters, but Ratliff/Rosenthal needs parallel aisles")
            arguments.update(
                n_aisles=parameters.n_aisles, n_pick_locations=parameters.n_pick_locations,
                dist_aisle=parameters.dist_aisle, dist_pick_locations=parameters.dist_pick_locations,
                dist_aisle_location=parameters.dist_bottom_to_pick_location,
                dist_start=network.dist_start, dist_end=network.dist_end,
            )
        return arguments

    def get_features(self) -> dict[str, any]:
        network = self.layout_network
        values = {name: getattr(network, name) for name in (
            "graph", "distance_matrix", "predecessor_matrix", "start_node", "end_node", "node_list",
            "closest_node_to_start", "closest_node_to_end", "dist_start", "dist_end")}
        if self.graph_data:
            values |= {f.name: getattr(self.graph_data, f.name) for f in fields(self.graph_data)}
        features = {}
        for name, value in values.items():
            if isinstance(value, (nx.Graph, pd.DataFrame, np.ndarray)):
                features[name] = True
            elif value is not None:
                features[name] = list(value) if isinstance(value, tuple) else value
        return features
