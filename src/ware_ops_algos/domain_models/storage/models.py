from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from ware_ops_algos.domain_models import BaseDomainObject

if TYPE_CHECKING:
    from ware_ops_algos.algorithms.algorithm_interfaces import PickPosition


class StorageType(str, Enum):
    SCATTERED = "scattered"
    DEDICATED = "dedicated"


@dataclass(frozen=True)
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(frozen=True)
class Location:
    """A place where items are stored. It does not change, and it can be empty.

    Attributes:
        node: Node from which the items are picked. With parallel aisles, this is the aisle and the number
            of the storage location in the aisle.
        location_id: Identifier of the location. It has to be unique in the warehouse. By default, this is
            the node. Several locations at one node, for example shelves above each other, need different
            identifiers.
        bbox: Outline of the location in the floor plan.
    """
    node: Hashable
    location_id: Hashable = None
    bbox: Optional[BoundingBox] = None

    def __post_init__(self):
        if self.location_id is None:
            object.__setattr__(self, "location_id", self.node)


@dataclass
class Stock:
    """Items of one article at one location. If a location holds several articles, each of them has its own
    `Stock`.

    Attributes:
        location: The location where the items are stored.
        article_id: Identifier of the stored article.
        amount: Number of items in stock.
    """
    location: Location
    article_id: int
    amount: int | float


@dataclass
class StorageLocations(BaseDomainObject):
    """All storage locations of the warehouse and their stock.

    Use `add` to store more items. Items that are appended to `stock` are not found by `stock_of`.

    Attributes:
        tpe: `DEDICATED` if each article has one storage location, `SCATTERED` if it can have several.
        stock: The stored items.
        locations: All storage locations. Only the empty ones have to be given, because the locations of
            `stock` are always included.
    """
    tpe: StorageType
    stock: list[Stock] = field(default_factory=list)
    locations: list[Location] = field(default_factory=list)
    _stock_of: dict[int, list[Stock]] = field(init=False, repr=False, compare=False)
    _location_of: dict[Hashable, Location] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        given, self.locations = self.locations, []
        self._stock_of, self._location_of = {}, {}
        for location in given:
            self._add_location(location)
        for entry in self.stock:
            self._add_location(entry.location)
            self._stock_of.setdefault(entry.article_id, []).append(entry)

    def _add_location(self, location: Location) -> None:
        known = self._location_of.get(location.location_id)
        if known is None:
            self._location_of[location.location_id] = location
            self.locations.append(location)
        elif known != location:
            raise ValueError(f"two different locations have the location_id {location.location_id}: "
                             f"{known} and {location}")

    def stock_of(self, article_id: int) -> list[Stock]:
        """The stock of an article at all its locations. The list is empty if there is none."""
        return self._stock_of.get(article_id, [])

    def add(self, stock: Stock) -> None:
        """Store more items."""
        self._add_location(stock.location)
        self.stock.append(stock)
        self._stock_of.setdefault(stock.article_id, []).append(stock)

    def copy(self, article_ids: Iterable[int] | None = None) -> StorageLocations:
        """Copy the stock, so that `take` and `add` do not change this object.

        Args:
            article_ids: Copy only the stock of these articles. By default, all stock is copied.
        """
        stock = self.stock if article_ids is None else [
            entry for article_id in dict.fromkeys(article_ids) for entry in self.stock_of(article_id)]
        return replace(self, stock=[replace(entry) for entry in stock])

    def take(self, picks: Iterable[PickPosition]) -> None:
        """Reduce the stock by the picked items. Picking more than the stock raises an error."""
        for pick in picks:
            location_id = pick.location.location_id
            entries = [entry for entry in self.stock_of(pick.article_id)
                       if entry.location.location_id == location_id]
            stock = sum(entry.amount for entry in entries)
            if pick.amount > stock:
                raise ValueError(f"{pick.amount} of article {pick.article_id} are taken from "
                                 f"{location_id}, but the stock is {stock}")
            remaining = pick.amount
            for entry in entries:
                taken = min(remaining, entry.amount)
                entry.amount -= taken
                remaining -= taken

    def get_features(self) -> dict[str, Any]:
        features = {}

        # Aggregate features
        features["n_locations"] = len(self.stock)
        features["n_unique_articles"] = len(self._stock_of)

        features["amount"] = any(entry.amount is not None for entry in self.stock)
        features["x"] = [entry.location.node[0] for entry in self.stock]  # Keep for compatibility
        features["y"] = [entry.location.node[1] for entry in self.stock]
        features["article_id"] = [entry.article_id for entry in self.stock]
        return features
