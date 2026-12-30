# Releasing

A release can be made from `main` at any time if

- the tests pass,
- `CHANGELOG.md` names the changes that affect results or the interface,
- the pipelines have run with the new version on the sample below and `CHANGELOG.md` explains every changed result,
- no result of the sample is better than a proven optimum,
- no known error was introduced since the last release.

The changes decide the version, see [Semantic Versioning](https://semver.org). Before 1.0:

- only corrections: patch, for example 0.2.0 to 0.2.1
- new features or a changed interface: minor, for example 0.2.1 to 0.3.0

## Regression tests

They run for every pull request and show which results a change affects:

- `tests/test_regression.py` compares all algorithms without Gurobi on small random warehouses with
  `tests/regression_results.txt`. If a change of the results is intended, write the file again with
  `uv run --extra dev pytest tests/test_regression.py --write-results`, commit it with the change and
  explain it in the pull request.
- `tests/test_paper_examples.py` compares with results that papers state.

## Sample

The first 20 instances of each set in
[`benchmark_samples.json`](https://github.com/kit-dsm/ware_pipes_cosy/blob/main/experiments/benchmark_samples.json)
of `ware_pipes_cosy`, without KrisLargeData. This takes longer,
so it runs only before a release and not for every pull request.

## Steps

1. Set the version in `pyproject.toml`, `uv.lock`, `CITATION.cff` and `docs/source/conf.py`, and the date in `CITATION.cff`.
2. Replace "Unreleased" in `CHANGELOG.md` by the version and the date.
3. Merge this into `main` and set the tag `vX.Y.Z`.
4. Create the release on GitHub with the text from `CHANGELOG.md`. This starts the
   [benchmark](https://github.com/kit-dsm/ware_pipes_cosy/actions/workflows/benchmark.yaml) with the new version.
