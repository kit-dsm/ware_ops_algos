"""The drawings of the documentation show the tours of the real routers."""

import inspect
from enum import Enum
from itertools import chain

import class_drawings
import make_drawings
import pytest
import warehouse_drawings
from drawings import steps
from example_warehouse import PICKS

from ware_ops_algos import domain_models
from ware_ops_algos.algorithms import algorithm_interfaces


@pytest.mark.parametrize("name", make_drawings.ROUTERS)
def test_the_drawn_tour_is_as_long_as_the_distance_and_passes_every_pick(name):
    picks, route = make_drawings.tour(name)
    line = steps(route.path)
    assert len(line) - 1 == route.distance  # all steps have length 1
    assert set(picks) <= set(line)
    assert name == "u_shape" or picks == PICKS


def test_the_pages_get_a_drawing_for_every_router_and_step_and_the_table(tmp_path):
    make_drawings.write(tmp_path)
    assert {file.name for file in tmp_path.iterdir()} == {
        "routing_table.rst", *(f"{name}.svg" for name in make_drawings.ROUTERS),
        *(f"warehouse_{name}.svg" for name in warehouse_drawings.DRAWINGS),
        *(f"classes_{name}.svg" for name in class_drawings.DRAWINGS)}


def test_the_batching_drawing_has_two_tours_for_each_algorithm():
    drawing = make_drawings.batching()
    assert drawing.count("FIFO, tour") == drawing.count("Savings, tour") == 2


def test_the_class_diagrams_show_all_classes_of_the_model():
    """A new class has to be added to a diagram or to the exceptions."""
    not_drawn = {"BaseDomainObject", "AlgorithmSolution", "Algorithm",  # base classes
                 "BaseWarehouseDomain",  # drawn above the others
                 "WarehouseInfo",  # has only a type
                 "BatchingState", "DataCard"}  # neither warehouse data nor a result
    classes = {name for module in (domain_models, algorithm_interfaces) for name, one in vars(module).items()
               if inspect.isclass(one) and one.__module__.startswith("ware_ops_algos") and not issubclass(one, Enum)}
    assert classes - not_drawn == class_drawings.SHOWN


def test_the_class_diagrams_show_all_attributes_and_relations():
    drawings = [drawing() for drawing in class_drawings.DRAWINGS.values()]
    for drawing, columns in zip(drawings, (class_drawings.DATA, class_drawings.RESULTS)):
        for name in filter(None, chain(*columns)):
            assert f">{name}<" in drawing
            for attribute in class_drawings.attributes(name):
                assert f">{attribute}<" in drawing or f">{attribute} → " in drawing
    relations = {(name, relation[0]) for name in class_drawings.SHOWN for relation in class_drawings.relations(name)}
    assert class_drawings.REFERS <= relations


def test_the_relations_come_from_the_types():
    assert set(class_drawings.relations("StorageLocations")) == {
        ("stock", "Stock", "*", True), ("locations", "Location", "*", True)}
    assert set(class_drawings.relations("Resource")) == {("pick_cart", "PickCart", "0..1", False)}
    assert set(class_drawings.relations("Job")) == {("route", "Route", "1", False)}
