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
    """Size and distances of a warehouse with parallel aisles.

    Ratliff/Rosenthal calculates with these numbers, also for scattered storage. All other
    algorithms use the distances of `LayoutNetwork`. The numbers do not create a network by themselves.

    Attributes:
        n_aisles: Number of aisles.
        n_pick_locations: Number of locations in one aisle of one block.
        n_blocks: Number of blocks, one behind the other. Some algorithms work only with one block.
        dist_bottom_to_pick_location: Distance from the front cross aisle to the first location. The
            generators and Ratliff/Rosenthal use it at the rear as well.
        dist_pick_locations: Distance between two neighboring locations of an aisle.
        dist_aisle: Distance between two neighboring aisles.
        dist_start: Distance from `start_location` to `start_connection_point`.
        start_location: Node where every tour starts.
        dist_end: Distance from `end_connection_point` to `end_location`.
        end_location: Node where every tour ends.
        start_connection_point: Node in a cross aisle to which the start is connected.
        end_connection_point: Node in a cross aisle to which the end is connected.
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
    """The nodes where a picker can stand and the distances between them.

    With parallel aisles, node `(a, y)` is in aisle `a`. `y` is the number of the location, and the
    cross aisles have the lowest and the highest `y`.

    Attributes:
        graph: Network of the nodes. The `weight` of an edge is its length.
        distance_matrix: Shortest distance between every two nodes. Rows and columns are the nodes.
        predecessor_matrix: Array with the shortest ways. Entry `[i, j]` is the number of the node
            before node `j` on the way from node `i`. The numbers follow the order of the nodes in
            `graph`. Needed only for the nodes of a tour, not for its distance.
        closest_node_to_start: First node after the start, in a cross aisle. The routers enter the
            warehouse here.
        min_aisle_position: `y` of the front cross aisle.
        max_aisle_position: `y` of the rear cross aisle.
        start_node: Node where every tour starts, as `start_location`.
        end_node: Node where every tour ends, as `end_location`.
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
    """The layout of a warehouse.

    Attributes:
        tpe: `CONVENTIONAL` for parallel aisles, `UNCONVENTIONAL` for everything else. Most routers
            need parallel aisles.
        graph_data: Size and distances as numbers.
        layout_network: Nodes and distances as a network.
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
