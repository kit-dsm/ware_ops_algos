"""Shows which results a change affects.

The results of all algorithms without Gurobi are in regression_results.txt. If a change of the results
is intended, write the file again, and the diff shows every changed value:

    uv run --extra dev pytest tests/test_regression.py --write-results
"""

from collections import defaultdict
from pathlib import Path

import pytest
from regression_cases import solve_all

FILE = Path(__file__).with_name("regression_results.txt")
HEADER = """\
# Written by: uv run --extra dev pytest tests/test_regression.py --write-results
# Every algorithm is tried with the same other steps, see BASE in regression_cases.py.
# warehouse | step | algorithm | distance of all tours, number of tours and picks, end of the last
# tour, sum of the time that tours are late
"""
SHOWN = 5  # changes per algorithm in the message


@pytest.fixture(scope="module")
def solutions():
    return list(solve_all())


def _read():
    results = {}
    for line in FILE.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            *key, values = (part.strip() for part in line.split("|"))
            results[tuple(key)] = dict(value.split("=") for value in values.split())
    return results


def _write(results):
    lines = [f"{case:<21} | {step:<15} | {algorithm:<34} | "
             + " ".join(f"{name}={value}" for name, value in values.items())
             for (case, step, algorithm), values in results.items()]
    FILE.write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _changes(old, new):
    """One text per algorithm, with the old and the new values."""
    changes = defaultdict(list)
    for key in old | new:
        before, after = old.get(key), new.get(key)
        if before != after:
            before, after = before or {"result": "none"}, after or {"result": "none"}
            text = ", ".join(f"{name} {before.get(name, '-')} -> {after.get(name, '-')}"
                             for name in before | after if before.get(name) != after.get(name))
            case, step, algorithm = key
            changes[step, algorithm].append(f"  {case}: {text}")
    return [f"{step} {algorithm}: {len(lines)} changed\n" + "\n".join(lines[:SHOWN])
            + (f"\n  and {len(lines) - SHOWN} more" if len(lines) > SHOWN else "")
            for (step, algorithm), lines in changes.items()]


def test_every_solution_can_be_carried_out(solutions):
    errors = [f"{case}, {step} {algorithm}: {error}" for case, step, algorithm, _, error in solutions if error]
    assert not errors, f"{len(errors)} solutions are wrong:\n" + "\n".join(errors[:20])


def test_results_are_the_same(solutions, request):
    new = {(case, step, algorithm): values for case, step, algorithm, values, _ in solutions}
    if request.config.getoption("--write-results"):
        _write(new)
        return
    changes = _changes(_read(), new)
    if changes:
        pytest.fail("Results have changed. If this is intended, run\n"
                    "uv run --extra dev pytest tests/test_regression.py --write-results\n\n"
                    + "\n".join(changes), pytrace=False)


def test_a_change_names_the_algorithm_and_both_values():
    old = {("random 00", "routing", "ReturnRouting"): {"distance": "40", "tours": "2"},
           ("random 01", "routing", "ReturnRouting"): {"distance": "50", "tours": "2"}}
    new = {**old, ("random 01", "routing", "ReturnRouting"): {"distance": "46", "tours": "2"}}
    assert _changes(old, old) == []
    assert _changes(old, new) == ["routing ReturnRouting: 1 changed\n  random 01: distance 50 -> 46"]
