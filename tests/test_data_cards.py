"""The algorithms are selected with data cards. Every feature is a field of the domain model."""

import json
from dataclasses import fields
from pathlib import Path

import pytest
import yaml
from example_warehouse import Warehouse
from test_solution_check import _domain

from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.domain_algo_mapper.domain_algo_mapper import DomainAlgoMapper
from ware_ops_algos.domain_models import (
    Article, LayoutNetwork, LayoutParameters, Location, Order, OrderPosition, PickCart, Resource, Stock,
    load_and_flatten_data_card,
)
from ware_ops_algos.taxonomy.taxonomy import TAXONOMY

EXAMPLES = Path(__file__).parents[1] / "examples"
CARD = EXAMPLES / "data_card.yaml"
CLASSES = {
    "layout": (LayoutParameters, LayoutNetwork), "articles": (Article,), "orders": (Order, OrderPosition),
    "resources": (Resource, PickCart), "storage": (Stock, Location),
}


def _names(*classes):
    return {field.name for one in classes for field in fields(one)}


def _objects(section):
    for entry in section.get("objects", []):
        yield entry
        yield from _objects(entry)


@pytest.mark.parametrize("card", load_packaged_algo_cards(), ids=lambda card: card.algo_name)
def test_the_features_of_an_algorithm_card_are_fields(card):
    for section, requirements in card.requirements.items():
        used = {*(requirements.get("features") or []), *(requirements.get("constraints") or {})}
        assert used <= _names(*CLASSES[section]), section


def test_the_features_of_the_data_card_are_fields_of_the_named_class():
    card = yaml.safe_load(CARD.read_text(encoding="utf-8"))
    for section, classes in CLASSES.items():
        of_class = {one.__name__: _names(one) for one in classes}
        for entry in _objects(card[section]):
            assert {feature["name"] for feature in entry["features"]} <= of_class[entry["name"]]


def _notebook_domain(monkeypatch):
    """Run the notebook up to the cell that creates the domain."""
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", plt.close)
    names = {}
    for cell in json.loads((EXAMPLES / "getting_started.ipynb").read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code" and "domain" not in names:
            exec("".join(cell["source"]), names)
    return names["domain"]


def test_the_values_of_the_data_card_match_the_domain(monkeypatch):
    domain, card = _notebook_domain(monkeypatch), yaml.safe_load(CARD.read_text(encoding="utf-8"))
    objects = {
        "LayoutParameters": [domain.layout.layout_parameters], "LayoutNetwork": [domain.layout.layout_network],
        "Article": domain.articles.articles, "Order": domain.orders.orders,
        "OrderPosition": [line for order in domain.orders.orders for line in order.order_positions],
        "Resource": domain.resources.resources, "PickCart": [domain.resources.pick_cart], "Stock": domain.storage.stock,
    }
    assert card["problem_class"] == domain.problem_class
    for section in (*CLASSES, "warehouse_info"):
        assert card[section]["type"] == getattr(domain, section).get_type_value()
        for entry in _objects(card[section]):
            for feature in entry["features"]:
                values = [getattr(one, feature["name"]) for one in objects[entry["name"]]]
                assert all(value is not None for value in values), feature
                if "value" in feature:
                    assert all(value == feature["value"] for value in values), feature


def test_the_selection_needs_a_data_card():
    mapper, cards = DomainAlgoMapper(TAXONOMY), load_packaged_algo_cards()
    names = {card.algo_name for card in mapper.filter(cards, load_and_flatten_data_card(CARD))}
    assert {"GreedyIA", "SShape", "RatliffRosenthal"} <= names
    assert not {"UShape", "RatliffRosenthalNF"} & names  # one lane per aisle, dedicated storage
    with pytest.raises(TypeError, match="with a data card, not with the domain"):
        mapper.filter(cards, _domain(Warehouse(2, 3), [], [], [], []))


def test_the_taxonomy_contains_every_problem_type_of_the_cards():
    assert set(TAXONOMY) == {"PRP", "OBRP", "OBRSP"}
    subproblems = {subproblem for entry in TAXONOMY.values() for subproblem in entry["variables"]}
    assert subproblems == {card.problem_type for card in load_packaged_algo_cards()}


def test_only_edd_needs_due_dates():
    needed = {card.algo_name: card.requirements for card in load_packaged_algo_cards()
              if card.problem_type == "scheduling"}
    assert {name for name, one in needed.items() if "due_date" in one["orders"]["features"]} == {"EDDScheduler"}
    assert all("tour_setup_time" in one["resources"]["features"] for one in needed.values())


@pytest.mark.parametrize("problem_class", TAXONOMY)
def test_the_combined_subproblems_belong_to_their_problem_classes(problem_class):
    """Item assignment with routing creates one tour per order, so it is not used if orders are batched."""
    card = load_and_flatten_data_card(CARD)
    card.problem_class, card.storage["type"] = problem_class, "scattered"
    names = {one.algo_name for one in DomainAlgoMapper(TAXONOMY).filter(load_packaged_algo_cards(), card)}
    assert ("RatliffRosenthalNF" in names) == (problem_class == "PRP")
    assert ("CombinedBatchingRoutingAssigning" in names) == (problem_class != "PRP")
