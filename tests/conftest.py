"""Shared pytest configuration.

Several tests read the Moreira et al. views through ``effdim.load.ViewLoader``,
which raises ``FileNotFoundError("No raw CSV for view ...")`` when neither
``dataset/CSVs/`` (see dataset/README.md) nor the local cache holds that view.
Those tests are reported as skipped rather than failed, so a fresh clone without
the dataset still gets a clean run of every test that needs no raw data. Any
other FileNotFoundError still fails the test.
"""
from __future__ import annotations

import pytest

_MISSING_VIEW = "No raw CSV for view"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except FileNotFoundError as exc:
        if str(exc).startswith(_MISSING_VIEW):
            pytest.skip(f"raw dataset not available ({exc})")
        raise
