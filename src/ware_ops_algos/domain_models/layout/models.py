from dataclasses import dataclass, fields
from enum import Enum
from typing import Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from ware_ops_algos.domain_models import BaseDomainObject

Coord = tuple[int | float, int | float]


class LayoutType(str, Enum):
    CONVENTIONAL = "conventional"
    UNCONVENTIONAL = "unconventional"


@dataclass
class LayoutParameters:
    """Dimensions and distances of a warehouse with parallel aisles.

    Ratliff/Rosenthal calculates the tour length from these parameters, also for scattered storage. All
    other algorithms that need distances use `LayoutNetwork`, which is not created automatically from the
    parameters.

    Attributes:
        n_aisles: Number of aisles.
        n_pick_locations: Number of storage locations per aisle in each block.
        n_blocks: Number of blocks, arranged one behind the other. Some algorithms require one block.
        dist_bottom_to_pick_location: Distance from the front cross aisle to the first storage location.
            The graph generators and Ratliff/Rosenthal also use it at the rear.
        dist_pick_locations: Distance between adjacent storage locations of an aisle.
        dist_aisle: Distance between adjacent aisles.
        dist_start: Distance from `start_location` to `start_connection_point`.
        start_location: Node at which every tour starts.
        dist_end: Distance from `end_connection_point` to `end_location`.
        end_location: Node at which every tour ends.
        start_connection_point: Node of a cross aisle to which the start is connected.
        end_connection_point: Node of a cross aisle to which the end is connected.
    """
    n_aisles: int
    n_pick_locations: int
    n_blocks: int
    dist_top_to_pick_location: float
    dist_bottom_to_pick_location: float
    dist_pick_locations: float
    dist_aisle: float
    dist_start: float
    start_location: tuple[int, int]
    dist_end: Optional[float] = None
    dist_change_aisle: Optional[float] = None
    dist_cross_aisle: Optional[float] = None
    end_location: Optional[tuple[int, int]] = None
    start_connection_point: Optional[tuple[int, int]] = None
    end_connection_point: Optional[tuple[int, int]] = None
    depot_location: Optional[str] = None


@dataclass
class LayoutNetwork:
    """Graph of the positions that a picker can take, and the distances between them.

    In a warehouse with parallel aisles, node `(a, y)` lies in aisle `a`, and `y` is the number of the
    storage location. The cross aisles have the lowest and the highest value of `y`.

    Attributes:
        graph: Graph of the nodes. The `weight` of an edge is its length.
        distance_matrix: Shortest distance between each pair of nodes. Rows and columns are the nodes.
        predecessor_matrix: Array that describes the shortest paths. Entry `[i, j]` is the index of the
            node before node `j` on the path from node `i`, where the indices follow the order of the
            nodes in `graph`. It is needed for the path of a tour, but not for its distance.
        closest_node_to_start: Node of a cross aisle at which the tour enters the aisles.
        min_aisle_position: Value of `y` at the front cross aisle.
        max_aisle_position: Value of `y` at the rear cross aisle.
        start_node: Node at which every tour starts, as `start_location`.
        end_node: Node at which every tour ends, as `end_location`.
        node_list: All nodes, in the order of `graph`.
    """
    graph: nx.Graph
    distance_matrix: Optional[pd.DataFrame] = None
    predecessor_matrix: Optional[np.ndarray] = None
    shortest_paths: Optional[dict] = None
    closest_node_to_start: Optional[Coord] = None
    min_aisle_position: Optional[int | float] = None
    max_aisle_position: Optional[int | float] = None
    start_node: Optional[Tuple[int | float, int | float]] = None
    end_node: Optional[Tuple[int | float, int | float]] = None
    node_list: Optional[list[Tuple[int | float, int | float]]] = None


@dataclass
class LayoutData(BaseDomainObject):
    """Layout of a warehouse, described by parameters, by a graph or by both.

    Attributes:
        tpe: `CONVENTIONAL` for parallel aisles and `UNCONVENTIONAL` for all other layouts. Most routers
            require parallel aisles.
        graph_data: Dimensions and distances.
        layout_network: Graph and distance matrix.
    """
    tpe: LayoutType

    graph_data: Optional[LayoutParameters] = None
    layout_network: Optional[LayoutNetwork] = None

    def get_features(self) -> dict[str, any]:
        check_types = (nx.Graph, pd.DataFrame, np.ndarray, dict)
        features = {}

        if self.graph_data:
            for f in fields(self.graph_data):
                value = getattr(self.graph_data, f.name)
                if value is not None:
                    if isinstance(value, check_types):
                        features[f"{f.name}"] = True
                    elif isinstance(value, tuple):
                        features[f.name] = list(value)
                    else:
                        features[f.name] = value

        if self.layout_network:
            for f in fields(self.layout_network):
                value = getattr(self.layout_network, f.name)
                if value is not None:
                    if isinstance(value, check_types):
                        features[f"{f.name}"] = True
                    elif isinstance(value, tuple):
                        features[f.name] = list(value)
                    else:
                        features[f.name] = value

        return features
