def pytest_addoption(parser):
    parser.addoption("--write-results", action="store_true",
                     help="write regression_results.txt again instead of comparing with it")
