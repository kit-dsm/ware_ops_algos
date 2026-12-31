from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from ware_ops_algos.domain_models import BaseDomainObject, OrderPosition, Article


class ResourceType(str, Enum):
    HUMAN = "human"
    ROBOT = "robot"
    COBOT = "cobot"
    MIXED = "mixed"


class DimensionType(str, Enum):
    WEIGHT = "weight"
    ITEMS = "items"
    VOLUME = "volume"
    ORDERS = "orders"
    ORDERLINES = "orderline"


@dataclass
class PalletSpec:
    """Physical pallet limits."""
    max_weight: float = 1500.0    # kg
    max_volume: float = 1500.0    # L
    max_height: float = 1800.0    # mm
    length: float = 1200.0        # mm
    width: float = 800.0          # mm

    @property
    def floor_area(self) -> float:
        return self.length * self.width


@dataclass
class Pallet:
    """A pallet under construction.

    Tracks total weight, volume, and a simple layer-based geometric state.
    """
    spec: PalletSpec
    positions: list[OrderPosition] = field(default_factory=list)
    weight: float = 0.0
    volume: float = 0.0
    height_below: float = 0.0
    layer_height: float = 0.0
    layer_area_used: float = 0.0

    @property
    def total_height(self) -> float:
        return self.height_below + self.layer_height

    def can_fit_kolli(self, art: Article) -> bool:
        ks = art.kolli_size or 1
        if self.weight + art.weight * ks > self.spec.max_weight:
            return False
        if self.volume + art.volume * ks > self.spec.max_volume:
            return False
        if art.length is None or art.width is None or art.height is None:
            return True
        footprint = art.length * art.width
        if (art.height <= self.layer_height
                and self.layer_area_used + footprint <= self.spec.floor_area):
            return True
        return self.total_height + art.height <= self.spec.max_height

    def add_kolli(self, art: Article) -> None:
        ks = art.kolli_size or 1
        self.weight += art.weight * ks
        self.volume += art.volume * ks
        if art.length is None or art.width is None or art.height is None:
            return
        footprint = art.length * art.width
        if (art.height <= self.layer_height
                and self.layer_area_used + footprint <= self.spec.floor_area):
            self.layer_area_used += footprint
            return
        self.height_below += self.layer_height
        self.layer_height = art.height
        self.layer_area_used = footprint


@dataclass
class PickCart:
    """Cart of a picker with boxes of equal size.

    The load is measured in one or more dimensions, and a tour must not exceed the capacity in any of them.
    Each single item has to fit into one box.

    Attributes:
        dimensions: Measured quantities: items, orders, order lines, weight or volume. An order line that
            is picked at several storage locations counts once per location. Weight and volume are taken
            from the articles and must have the same unit as the capacity.
        capacities: Capacity of one box in each dimension, in the order of `dimensions`.
        n_boxes: Number of boxes on the cart.
        box_can_mix_orders: If true, the orders share the boxes, and only the total capacity of the cart is
            limited. If false, each box contains items of one order only, but an order can occupy several
            boxes.
    """
    dimensions: list[DimensionType]
    capacities: list[float]
    n_boxes: int = 1
    box_can_mix_orders: bool = True

    def __post_init__(self):
        if len(self.dimensions) != len(self.capacities):
            raise ValueError(f"the cart has {len(self.dimensions)} dimensions, but {len(self.capacities)} "
                             f"capacities")

    @property
    def n_dimension(self) -> int:
        """Number of dimensions."""
        return len(self.dimensions)


@dataclass
class Resource:
    """A picker. The values do not change while the picker works.

    Attributes:
        resource_id: Identifier of the picker. It has to be unique.
        speed: Distance per unit of time, for example meters per second.
        time_per_pick: Time for one pick, independent of the number of items. A pick comprises the items of
            one article that are taken for one order at one storage location.
        tour_setup_time: Time before each tour, for example to fetch a cart. It can be 0.
        pick_cart: Cart of the picker.

    Scheduling requires `speed`, `time_per_pick` and `tour_setup_time`.
    """
    resource_id: int
    speed: Optional[float] = None
    time_per_pick: Optional[float] = None
    tour_setup_time: Optional[float] = None
    pick_cart: Optional[PickCart] = None

    def require_times(self) -> None:
        """Raise an error if a value that is needed to calculate times is missing."""
        if self.speed is None or self.speed <= 0:
            raise ValueError(f"Resource {self.resource_id} needs a positive 'speed'.")
        for name in ("time_per_pick", "tour_setup_time"):
            if getattr(self, name) is None:
                raise ValueError(f"Resource {self.resource_id} needs '{name}'.")

    def tour_time(self, route) -> float:
        """Time for traveling and picking, without setup."""
        self.require_times()
        return route.distance / self.speed + self.time_per_pick * route.n_picks


@dataclass
class Resources(BaseDomainObject):
    tpe: ResourceType
    resources: Optional[list[Resource]] = None

    def __post_init__(self):
        known = set()
        for resource in self.resources or []:
            if resource.resource_id in known:
                raise ValueError(f"two resources have the resource_id {resource.resource_id}")
            known.add(resource.resource_id)

    @property
    def pick_cart(self) -> Optional[PickCart]:
        """The cart that all pickers have. Different carts are an error."""
        carts = [resource.pick_cart for resource in self.resources]
        if any(cart != carts[0] for cart in carts):
            raise ValueError("the pickers have different carts")
        return carts[0] if carts else None

    def get_features(self) -> dict[str, any]:
        features = {}

        # Aggregate features
        features["n_resources"] = len(self.resources)

        features["capacity"] = any(r.pick_cart is not None for r in self.resources)
        features["capacities"] = True
        features["dimensions_type"] = True
        features["speed"] = any(r.speed is not None for r in self.resources)
        features["time_per_pick"] = any(r.time_per_pick is not None for r in self.resources)
        return features
