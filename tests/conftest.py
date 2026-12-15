"""Mark the heavy statistical tests as `slow`.

Every chi-square test over many repetitions is `slow`, plus a few other
long distribution checks. The cibuildwheel wheel tests run
`pytest -m "not slow"`; the regular test and ASan jobs run everything.
"""

import pytest

SLOW = {"test_fit_after_merge", "test_merge_during_fill_then_fit"}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long statistical test (deselect with -m 'not slow')")


def pytest_collection_modifyitems(config, items):
    for item in items:
        name = item.originalname or item.name
        if "chisq" in name or name in SLOW:
            item.add_marker(pytest.mark.slow)
