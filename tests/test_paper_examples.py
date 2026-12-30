"""Examples from papers with the result that the paper states.

To add one, append it to EXAMPLES with the page. Enter only what the paper states. If a result was
calculated here or needs an assumption, say so.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import pytest
from example_warehouse import Warehouse

from ware_ops_algos.algorithms import PickPosition, RatliffRosenthalRouting
from ware_ops_algos.domain_models import Location
from ware_ops_algos.algorithms.routing.dynamic_programming_helpers import aisle_mapping


@dataclass
class Example:
    name: str
    source: str  # with the page of the instance and of the result
    solve: Callable[[], Any]
    expected: Any


def _actions(warehouse, nodes):
    """What Ratliff/Rosenthal does in every aisle and on the way to the next one."""
    router = RatliffRosenthalRouting(**warehouse.arguments, **warehouse.aisles)
    router.solve([PickPosition(1, i, Location(node), 1) for i, node in enumerate(nodes, 1)])
    actions = [router.state_graph.edges[edge]["action"] for edge in pairwise(router.path)]
    return [aisle_mapping[action] if action in aisle_mapping else "{}{}".format(*action) for action in actions]


EXAMPLES = [
    Example(
        name="Hessler and Irnich, Figure 1",
        source="Heßler and Irnich (2022), Modeling and Exact Solution of Picker Routing and Order Batching "
               "Problems, Technical Report LM-2022-03. Instance: Figure 1, p. 4. Sequence: p. 5.",
        # The paper gives no distances. Here all of them are 1. It states no length of the tour.
        solve=lambda: _actions(Warehouse(3, 10, start_aisle=3), [
            (1, 9), (1, 4), (2, 9), (2, 8), (2, 4), (2, 2), (3, 10), (3, 9), (3, 7)]),
        expected=["one_pass", "11", "one_pass", "22", "top", "00"],
    ),
]


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda example: example.name)
def test_the_result_is_the_one_in_the_paper(example):
    assert example.solve() == example.expected, example.source
