"""Shared pytest setup: project root on sys.path, and the ``integration`` marker."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "integration: checks against the recorded Delta chain in data/")
