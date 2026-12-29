"""A fingerprint changes with all code that an algorithm uses, and only with this code."""

import importlib
from itertools import count

import pytest

from ware_ops_algos.utils.fingerprint import build_map

FILES = {
    "__init__.py": "from .algorithms import *",
    "models.py": '''
from dataclasses import dataclass

@dataclass
class Tour:
    """A tour."""
    stops: list
    length: float = 0

    @property
    def n_stops(self) -> int:
        return len(self.stops)

    def reverse(self):
        return self.stops[::-1]
''',
    "helpers.py": '''
SPEED = 2
TABLE = {"a": 1}

def travel_time(tour):
    return tour.length / SPEED

def duration(tour: "Tour"):
    return travel_time(tour) + tour.n_stops

def unused():
    return 0

class Checker:
    def fits(self, tour):
        return self._load(tour) < 5

    def _load(self, tour):
        return len(tour.stops)

    def report(self):
        return "report"
''',
    "algorithms.py": '''
from . import helpers
from .helpers import TABLE, duration as time_of
from .models import Tour

class Algorithm:
    def solve(self, tour):
        return self._run(tour)

class Router(Algorithm):
    def _run(self, tour):
        # a comment
        return Tour(tour, TABLE["a"])

class Scheduler(Algorithm):
    def _run(self, tour):
        return time_of(tour)

class Batching(Algorithm):
    def __init__(self, router, criterion):
        self.router, self.criterion = router, criterion
        self.checker = helpers.Checker()

    def _run(self, tour):
        return self.checker.fits(tour) and self.router.solve(self.criterion(tour))

class Criterion:
    def __call__(self, tour):
        return tour
''',
}
ALL = {"Router", "Scheduler", "Batching"}
number = count()


@pytest.fixture
def fingerprints(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(tmp_path)

    def build(file=None, old="", new=""):
        name = f"fingerprint_package_{next(number)}"
        (tmp_path / name).mkdir()
        for path, text in FILES.items():
            if path == file:
                assert old in text
                text = text.replace(old, new)
            (tmp_path / name / path).write_text(text, encoding="utf-8")
        importlib.invalidate_caches()
        package = importlib.import_module(name)
        return {key.rpartition(".")[2]: value for key, value in build_map(package.Algorithm).items()}
    return build


@pytest.mark.parametrize(("file", "old", "new", "changed"), [
    # used directly, by another function, as a constant, and as a property
    ("helpers.py", "+ tour.n_stops", "- tour.n_stops", {"Scheduler"}),
    ("helpers.py", "tour.length / SPEED", "tour.length * SPEED", {"Scheduler"}),
    ("helpers.py", "SPEED = 2", "SPEED = 3", {"Scheduler"}),
    ("helpers.py", '{"a": 1}', '{"a": 2}', {"Router"}),
    ("helpers.py", 'TABLE = {"a": 1}', 'TABLE = {"a": 1}\nTABLE["a"] = 2', {"Router"}),
    ("models.py", "return len(self.stops)", "return 0", {"Scheduler"}),
    # a method that calls another one, and an object that is passed and called
    ("helpers.py", "return len(tour.stops)", "return 1", {"Batching"}),
    ("algorithms.py", "        return tour\n", "        return None\n", {"Batching"}),
    # the algorithm itself, its base class, and the fields of a class that it creates
    ("algorithms.py", "return time_of(tour)", "return 0", {"Scheduler"}),
    ("algorithms.py", "return self._run(tour)", "return None", ALL),
    ("models.py", "length: float = 0", "length: float = 1", {"Router", "Scheduler"}),
    # code that no algorithm uses
    ("helpers.py", "return 0", "return 1", set()),
    ("helpers.py", '"report"', '"no report"', set()),
    ("models.py", "self.stops[::-1]", "self.stops", set()),
    # comments, docstrings and type hints
    ("algorithms.py", "# a comment", "# another comment", set()),
    ("models.py", '"""A tour."""', '"""Another text."""', set()),
    ("models.py", '    """A tour."""\n', "", set()),
    ("models.py", "stops: list", "stops: tuple[int, ...]", set()),
    ("models.py", "-> int", "-> float", set()),
    ("helpers.py", 'tour: "Tour"', "tour", set()),
    ("helpers.py", "SPEED = 2", "SPEED: int = 2", set()),
])
def test_only_the_algorithms_that_use_the_code_change(fingerprints, file, old, new, changed):
    before, after = fingerprints(), fingerprints(file, old, new)
    assert set(before) == ALL
    assert {name for name in before if before[name] != after[name]} == changed
