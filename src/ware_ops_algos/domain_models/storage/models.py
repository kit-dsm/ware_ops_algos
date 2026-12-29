from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from ware_ops_algos.domain_models import BaseDomainObject

if TYPE_CHECKING:
    from ware_ops_algos.algorithms.algorithm_interfaces import PickPosition


class StorageType(str, Enum):
    SCATTERED = "scattered"
    DEDICATED = "dedicated"


@dataclass
class Position:
    x: float
    y: float


@dataclass
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass
class StorageSlot:
    id: str
    # bbox: BoundingBox
    level: int
    # aisle_id: Optional[int] = None
    # pick_node: Optional[tuple[float, float]] = None


@dataclass
class StorageLocation:
    id: str
    bbox: BoundingBox
    aisle_id: Optional[int] = None
    slots: list[StorageSlot] = field(default_factory=list)
    pick_node: Optional[tuple[float, float]] = None


@dataclass
class Location:
    """Goods of one article at one node. Several articles at a node are several locations.

    Attributes:
        x: First part of the node from which the picker takes the goods. With parallel aisles, the
            aisle.
        y: Second part of this node. With parallel aisles, the number of the location in the aisle.
        article_id: The article that lies here.
        amount: Pieces in stock.
    """
    x: int | float
    y: int | float
    article_id: int
    amount: int | float


@dataclass
class StorageLocations(BaseDomainObject):
    """All goods in the warehouse.

    Call `build_article_location_mapping()` after the locations are set. Item assignment needs it.

    Attributes:
        tpe: `DEDICATED` if every article has one location, `SCATTERED` if it can have several.
        locations: All locations with goods.
        article_location_mapping: The locations of every article. Created by
            `build_article_location_mapping()`.
    """
    tpe: StorageType
    locations: Optional[list[Location]] = None
    storage_slots: Optional[list[StorageLocation]] = None
    article_location_mapping: Optional[dict[int, list[Location]]] = field(init=False, repr=False)
    location_article_mapping: Optional[dict[tuple[int | float, int | float], int]] = field(init=False, repr=False)

    def build_article_location_mapping(self):
        self.article_location_mapping = {}
        self.location_article_mapping = {}
        for loc in self.locations:
            if loc.article_id not in self.article_location_mapping.keys():
                self.article_location_mapping[loc.article_id] = []

            self.article_location_mapping[loc.article_id].append(loc)

        for loc in self.locations:
            if (loc.x, loc.y) not in self.location_article_mapping.keys():
                self.location_article_mapping[(loc.x, loc.y)] = loc.article_id

    def get_locations_by_article_id(self, article_id: int) -> list[Location]:
        return self.article_location_mapping[article_id]

    def copy(self, article_ids: Iterable[int] | None = None) -> "StorageLocations":
        """The same goods with their own amounts, so that `take` does not change this storage.

        Args:
            article_ids: Copy only the locations of these articles. By default, all are copied.
        """
        locations = self.locations if article_ids is None else [
            loc for article_id in dict.fromkeys(article_ids)
            for loc in self.article_location_mapping.get(article_id, [])]
        copied = replace(self, locations=[copy(loc) for loc in locations])
        copied.build_article_location_mapping()
        return copied

    def take(self, picks: "Iterable[PickPosition]") -> None:
        """Lower the stock by the picked pieces. More than the stock of a location is an error."""
        for pick in picks:
            records = [loc for loc in self.article_location_mapping.get(pick.article_id, [])
                       if (loc.x, loc.y) == tuple(pick.pick_node)]
            stock = sum(loc.amount for loc in records)
            if pick.in_store > stock:
                raise ValueError(f"{pick.in_store} of article {pick.article_id} are taken from "
                                 f"{pick.pick_node}, but the stock is {stock}")
            remaining = pick.in_store
            for loc in records:
                taken = min(remaining, loc.amount)
                loc.amount -= taken
                remaining -= taken

    def get_features(self) -> dict[str, Any]:
        features = {}

        # Aggregate features
        features["n_locations"] = len(self.locations)
        features["n_unique_articles"] = len(self.article_location_mapping)

        features["amount"] = any(loc.amount is not None for loc in self.locations)
        x_coords = [loc.x for loc in self.locations]
        y_coords = [loc.y for loc in self.locations]
        features["x"] = x_coords  # Keep for compatibility
        features["y"] = y_coords
        features["article_id"] = [loc.article_id for loc in self.locations]
        return features
