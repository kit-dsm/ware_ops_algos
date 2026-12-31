from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import Enum
from itertools import pairwise
from math import isclose, isfinite
from numbers import Real
from typing import Any, Hashable, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import floyd_warshall

from ware_ops_algos.domain_models import BaseDomainObject


class LayoutType(str, Enum):
    CONVENTIONAL = "conventional"
    UNCONVENTIONAL = "unconventional"


@dataclass
class LayoutParameters:
    """Dimensions and distances of parallel aisles. A value that the data does not state is `None`.

    Ratliff/Rosenthal calculates the tour length from these parameters, also for scattered storage. All
    other algorithms that need distances use `LayoutNetwork`. Its graph can be created with
    `generate_parallel_aisles`.

    Attributes:
        n_aisles: Number of aisles.
        lanes_per_aisle: Number of lanes in each aisle. It is 1 if the picker reaches both sides from the same
            node. With 2, each side has its own nodes. The nodes of a lane have the same `x`.
        n_pick_locations: Number of storage locations per aisle in each block. It is not compared with the
            graph, because some data sets contain only the locations that are used.
        n_blocks: Number of blocks, arranged one behind the other. Two adjacent blocks share one cross aisle.
            Some algorithms require one block.
        dist_bottom_to_pick_location: Distance from the front cross aisle of a block to its first storage
            location.
        dist_top_to_pick_location: Distance from the last storage location of a block to its rear cross
            aisle.
        dist_pick_locations: Distance between adjacent storage locations of an aisle.
        dist_aisle: Distance between adjacent aisles. With several lanes, it is the distance between the same
            lanes of adjacent aisles, for example between their left lanes.
        min_aisle_position: Value of `y` at the front cross aisle of the first block. If it is not stated, it
            is `None`, and `cross_aisles` uses 0.
        max_aisle_position: Value of `y` at the rear cross aisle of the last block. If it is not stated, it is
            `None`, and `cross_aisles` uses `n_blocks * (n_pick_locations + 1)`.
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
    lanes_per_aisle: int = 1

    @property
    def cross_aisles(self) -> tuple[int | float, int | float | None]:
        """Values of `y` at the front and at the rear cross aisle, stated or calculated. The rear one is `None`
        if neither it nor `n_pick_locations` is stated.
        """
        front, rear = self.min_aisle_position, self.max_aisle_position
        if rear is None and self.n_pick_locations is not None:
            rear = self.n_blocks * (self.n_pick_locations + 1)
        return 0 if front is None else front, rear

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
        graph: Graph of the nodes. The `weight` of an edge is its length, and every edge needs one. In a directed graph, an edge can be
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
        for a, b, weight in self.graph.edges(data="weight"):
            if weight is None:
                raise ValueError(f"the edge from {a} to {b} has no weight")
            if not isinstance(weight, Real) or not isfinite(weight) or weight < 0:
                raise ValueError(f"the edge from {a} to {b} has the weight {weight!r}, but a length is a number "
                                 f"and not negative")
        nodes = self.node_list
        distances, self.predecessor_matrix = floyd_warshall(
            nx.to_scipy_sparse_array(self.graph, nodelist=nodes, weight="weight", dtype=float),
            directed=self.graph.is_directed(), return_predecessors=True)
        if self.distance_matrix is None:
            self.distance_matrix = pd.DataFrame(distances, index=nodes, columns=nodes)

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


def _is_pair(node: Hashable) -> bool:
    """Whether a node is a pair of the aisle and the position. Other nodes have a name."""
    return isinstance(node, tuple) and len(node) == 2


@dataclass
class LayoutData(BaseDomainObject):
    """Layout of a warehouse. It is checked when it is created, and an error names the problem.

    In a conventional layout, all nodes that are pairs belong to an aisle, except for the start and the end.
    Further nodes, for example a packing station, need a name.

    Attributes:
        tpe: `CONVENTIONAL` for parallel aisles and `UNCONVENTIONAL` for all other layouts. Most routers
            require parallel aisles.
        layout_network: Graph and distance matrix.
        graph_data: Dimensions and distances of parallel aisles. `None` for other layouts.
    """
    tpe: LayoutType
    layout_network: LayoutNetwork
    graph_data: Optional[LayoutParameters] = None

    def __post_init__(self):
        if self.tpe == LayoutType.CONVENTIONAL:
            if self.graph_data is None:
                raise ValueError("a conventional layout needs its parameters")
            self._check_aisles()
        elif self.graph_data is not None:
            raise ValueError("an unconventional layout has no parameters, because they describe parallel aisles")

    def _check_aisles(self) -> None:
        """The graph has parallel aisles, and the stated distances are those of the graph."""
        network, parameters = self.layout_network, self.graph_data
        graph, depots = network.graph, (network.start_node, network.end_node)
        front, rear = parameters.cross_aisles
        if rear is None:
            parameters.require("n_pick_locations", "max_aisle_position")

        positions = {}  # of the nodes of each aisle
        for node in graph:
            if _is_pair(node) and node not in depots:
                positions.setdefault(node[0], []).append(node[1])
        aisles = sorted(positions)
        lanes = parameters.lanes_per_aisle
        if len(aisles) != parameters.n_aisles * lanes:
            raise ValueError(f"the parameters state {parameters.n_aisles} aisles with {lanes} lane(s) each, but the "
                             f"graph has {len(aisles)} different values of x")
        for aisle in aisles:
            for name, y in (("front", front), ("rear", rear)):
                if (aisle, y) not in graph:
                    raise ValueError(f"aisle {aisle} has no node ({aisle}, {y}) on the {name} cross aisle")

        for name, y in (("front", front), ("rear", rear)):
            nodes = [(aisle, y) for aisle in aisles]
            self._check_cross_aisle(name, nodes)
            self._check_cross_aisle(name, nodes[::-1])

        for aisle in aisles:
            stops = {front, rear, *positions[aisle], *(node[1] for node in depots if _is_pair(node) and node[0] == aisle)}
            stops = sorted(y for y in stops if front <= y <= rear)
            crossings = {y for y in stops if y in (front, rear) or self._is_crossing((aisle, y), len(aisles))}
            for a, b in pairwise(stops):
                if a in crossings and b in crossings:
                    continue  # no storage location between them
                name = ("dist_bottom_to_pick_location" if a in crossings else
                        "dist_top_to_pick_location" if b in crossings else "dist_pick_locations")
                if getattr(parameters, name) is None:
                    continue
                edges = [edge for edge in (((aisle, a), (aisle, b)), ((aisle, b), (aisle, a))) if graph.has_edge(*edge)]
                if not edges:
                    raise ValueError(f"aisle {aisle} has no edge between {(aisle, a)} and {(aisle, b)}")
                for source, target in edges:
                    self._compare(name, graph.edges[source, target]["weight"], source, target)

    def _check_cross_aisle(self, name: str, nodes: list[tuple]) -> None:
        """Adjacent aisles are connected, and the cross aisle is the shortest path between all aisles."""
        network, y = self.layout_network, nodes[0][1]
        cross_aisle = network.graph.subgraph(
            node for node in network.graph if _is_pair(node) and node[1] == y)
        position = [0]  # along the cross aisle
        for a, b in pairwise(nodes):
            if not nx.has_path(cross_aisle, a, b):
                raise ValueError(f"aisles {a[0]} and {b[0]} are not connected on the {name} cross aisle")
            position.append(position[-1] + nx.shortest_path_length(cross_aisle, a, b, weight="weight"))
        lanes = self.graph_data.lanes_per_aisle
        for i in range(len(nodes) - lanes):  # the same lanes of adjacent aisles
            self._compare("dist_aisle", position[i + lanes] - position[i], nodes[i], nodes[i + lanes])

        distances = network.distance_matrix.loc[nodes, nodes].to_numpy()
        shorter = distances < np.subtract.outer(position, position).T - 1e-6
        for i, j in np.argwhere(np.triu(shorter)):
            a, b, distance = nodes[i], nodes[j], distances[i, j]
            text = (f"the way from {a} to {b} is {position[j] - position[i]:g} on the {name} cross aisle, "
                    f"but the graph has a way of {distance:g}")
            named = [(f"node {node!r}", node) for node in network.graph if not _is_pair(node)]
            for way, node in [("the start", network.start_node), ("the end", network.end_node), *named]:
                if isclose(network.distance_matrix.at[a, node] + network.distance_matrix.at[node, b], distance,
                           abs_tol=1e-6):
                    text += f" through {way}"
                    if way in ("the start", "the end"):
                        text += (". Use a directed graph with one-way edges from the start to the aisles and from "
                                 "the aisles to the end")
                    break
            raise ValueError(text)

    def _is_crossing(self, node: tuple, n_aisles: int) -> bool:
        """Whether a node lies on a cross aisle between two blocks."""
        parameters = self.graph_data
        if n_aisles > 1:
            depots = (self.layout_network.start_node, self.layout_network.end_node)
            return any(_is_pair(other) and other not in depots and other[0] != node[0] for other in self.layout_network.graph[node])
        if parameters.n_blocks == 1 or parameters.n_pick_locations is None:
            return False
        return (node[1] - parameters.cross_aisles[0]) % (parameters.n_pick_locations + 1) == 0

    def _compare(self, name: str, distance: float, source: tuple, target: tuple) -> None:
        stated = getattr(self.graph_data, name)
        if stated is not None and not isclose(stated, distance, abs_tol=1e-9):
            raise ValueError(f"the parameters state {name}={stated:g}, but the graph has {distance:g} "
                             f"from {source} to {target}")

    def router_arguments(self, aisles: bool = False) -> dict[str, Any]:
        """The values of the layout that a router needs.

        Without parallel aisles, the positions of the cross aisles are `None`, and only routers that do not
        need them can be created.

        Args:
            aisles: Add the dimensions of the aisles for Ratliff/Rosenthal.
        """
        network, parameters = self.layout_network, self.graph_data
        nodes = network.node_list
        front, rear = parameters.cross_aisles if parameters else (None, None)
        arguments = dict(
            start_node=network.start_node, end_node=network.end_node,
            closest_node_to_start=network.closest_node_to_start,
            min_aisle_position=front, max_aisle_position=rear,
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
            values["min_aisle_position"], values["max_aisle_position"] = self.graph_data.cross_aisles
        features = {}
        for name, value in values.items():
            if isinstance(value, (nx.Graph, pd.DataFrame, np.ndarray)):
                features[name] = True
            elif value is not None:
                features[name] = list(value) if isinstance(value, tuple) else value
        return features
