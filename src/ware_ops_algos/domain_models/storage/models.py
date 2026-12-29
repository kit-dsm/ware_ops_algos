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
    """Stock of one article at one node. If a node holds several articles, each of them has its own
    `Location`.

    Attributes:
        x: First coordinate of the node from which the items are picked. With parallel aisles, this is the
            aisle.
        y: Second coordinate of the node. With parallel aisles, this is the number of the storage location
            in the aisle.
        article_id: Identifier of the stored article.
        amount: Number of items in stock.
    """
    x: int | float
    y: int | float
    article_id: int
    amount: int | float


@dataclass
class StorageLocations(BaseDomainObject):
    """All storage locations of the warehouse and their stock.

    Item assignment requires the mapping from articles to storage locations, which is created with
    `build_article_location_mapping()` after the locations have been set.

    Attributes:
        tpe: `DEDICATED` if each article has one storage location, `SCATTERED` if it can have several.
        locations: All storage locations with stock.
        article_location_mapping: Storage locations of each article, created by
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
        """Copy the storage locations, so that `take` does not change the stock of this object.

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
        """Reduce the stock by the picked items. Picking more than the stock raises an error."""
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
