import importlib
import pkgutil
from importlib.resources import files

import ware_ops_algos.algorithms as algorithms
from ware_ops_algos.algorithms import GreedyItemAssignment
from ware_ops_algos.algorithms.algorithm_cards import load_algo_cards, load_packaged_algo_cards
from ware_ops_algos.domain_models import (
    Location,
    Order,
    OrderPosition,
    OrdersDomain,
    OrderType,
    StorageLocations,
    StorageType,
)


def test_packaged_algorithm_cards_are_loadable_and_unique():
    cards = load_packaged_algo_cards()

    assert cards
    assert len({card.algo_name for card in cards}) == len(cards)
    assert {card.problem_type for card in cards} >= {
        "batching",
        "item_assignment",
        "routing",
        "scheduling",
    }
    assert all(card.implementation.get("class_name") for card in cards)


def test_every_algorithm_card_has_a_description():
    cards = load_algo_cards(files("ware_ops_algos").joinpath("algorithms", "algorithm_cards"))
    names = {card.algo_name for card in cards if not any(map(str.isalpha, card.description or ""))}
    assert not names


def test_greedy_assignment_resolves_a_physical_pick_node():
    storage = StorageLocations(
        StorageType.DEDICATED,
        locations=[Location(x=2, y=4, article_id=7, amount=2)],
    )
    storage.build_article_location_mapping()
    orders = OrdersDomain(
        OrderType.STANDARD,
        orders=[
            Order(
                order_id=1,
                order_positions=[OrderPosition(order_number=1, article_id=7, amount=1)],
            )
        ],
    )

    solution = GreedyItemAssignment(storage).solve(orders.orders)

    assert solution.resolved_orders[0].pick_positions[0].pick_node == (2, 4)


def test_every_algorithm_card_names_an_existing_class():
    names = set()
    for module in pkgutil.walk_packages(algorithms.__path__, algorithms.__name__ + "."):
        names |= set(vars(importlib.import_module(module.name)))
    unknown = {card.algo_name: card.implementation["class_name"] for card in load_packaged_algo_cards()
               if card.implementation["class_name"] not in names}
    assert not unknown
