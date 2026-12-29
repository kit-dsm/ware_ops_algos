"""The drawings of the documentation show the tours of the real routers."""

import make_drawings
import pytest
import warehouse_drawings
from drawings import steps
from example_warehouse import PICKS


@pytest.mark.parametrize("name", make_drawings.ROUTERS)
def test_the_drawn_tour_is_as_long_as_the_distance_and_passes_every_pick(name):
    picks, route = make_drawings.tour(name)
    line = steps(route.route)
    assert len(line) - 1 == route.distance  # all steps have length 1
    assert set(picks) <= set(line)
    assert name == "u_shape" or picks == PICKS


def test_the_pages_get_a_drawing_for_every_router_and_step_and_the_table(tmp_path):
    make_drawings.write(tmp_path)
    assert {file.name for file in tmp_path.iterdir()} == {
        "routing_table.rst", *(f"{name}.svg" for name in make_drawings.ROUTERS),
        *(f"warehouse_{name}.svg" for name in warehouse_drawings.DRAWINGS)}


def test_the_batching_drawing_has_two_tours_for_each_algorithm():
    drawing = make_drawings.batching()
    assert drawing.count("FIFO, tour") == drawing.count("Savings, tour") == 2
