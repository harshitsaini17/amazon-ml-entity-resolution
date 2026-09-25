"""Shared test setup.

The pipeline is run as `python -m src.run` from the repository root, and every path in
configs/default.yaml is relative to it ("artifacts", "reports", "dataset"). Tests read
those same relative paths, so the working directory decides whether they pass. Pinning it
here makes the suite give the same answer from any directory and encodes the assumption
production actually makes, instead of leaving it to however pytest was invoked.
"""
import os

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
