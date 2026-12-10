"""Test utilities."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

STRUCTURAL_ATOL = 1e-12
STRUCTURAL_RTOL = 1e-10


def pytest_addoption(parser: pytest.Parser) -> None:
    """Expose CLI flag to force a specific mathematics backend."""

    parser.addoption(
        "--run-admitted-research",
        action="store_true",
        help="Select prospective research tests after independent protocol admission.",
    )
    parser.addoption(
        "--math-backend",
        action="store",
        default=None,
        help="Force TNFR_MATH_BACKEND during the session (numpy, jax, torch).",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Propagate backend selection from CLI or environment before tests import."""

    config.addinivalue_line(
        "markers",
        "admitted_research: prospective evaluation with independent scientific admission",
    )
    requested = config.getoption("math_backend")
    env_override = os.getenv("TNFR_TEST_MATH_BACKEND")
    choice = requested or env_override
    if not choice:
        return

    os.environ["TNFR_MATH_BACKEND"] = choice

    # Ensure stale caches do not override the requested backend.
    from tnfr.mathematics import backend as backend_module  # imported lazily

    backend_module._BACKEND_CACHE.clear()


_TESTS = Path(__file__).resolve().parent
_CONSUMED = frozenset(
    line
    for line in (_TESTS / "consumed_trajectories.txt").read_text("utf8").splitlines()
    if line and not line.startswith("#")
)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Stop consumed preparations before their fixtures, even under explicit selection."""
    opt_in = config.getoption("--run-admitted-research")
    for item in items:
        if item.path.is_relative_to(_TESTS):
            path = item.path.relative_to(_TESTS.parent).as_posix()
            name = getattr(item, "originalname", None) or item.name
            if f"{path}::{name}" in _CONSUMED:
                item.add_marker(
                    pytest.mark.skip(reason="Scientific trajectory already consumed")
                )
                continue
        if item.get_closest_marker("admitted_research") and not opt_in:
            item.add_marker(
                pytest.mark.skip(
                    reason="Prospective evaluation requires explicit selection"
                )
            )


@pytest.fixture(scope="session")
def structural_tolerances() -> dict[str, float]:
    """Return the shared numerical comparison tolerances used in tests."""

    return {"atol": STRUCTURAL_ATOL, "rtol": STRUCTURAL_RTOL}


@pytest.fixture
def source_tree_environment(pytestconfig: pytest.Config) -> dict[str, str]:
    """Give an opt-in child process the same configured source paths as pytest.

    Pytest's pythonpath setting changes only the current process's sys.path.
    Preserve the caller environment without mutating it or affecting tests of
    installed distributions, which deliberately do not request this fixture.
    """
    environment = os.environ.copy()
    paths = [str(path) for path in pytestconfig.getini("pythonpath")]
    inherited = environment.get("PYTHONPATH")
    if inherited:
        paths.append(inherited)
    if paths:
        environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


@pytest.fixture
def structural_rng() -> np.random.Generator:
    """Provide a reproducible RNG aligned with TNFR structural conventions."""

    return np.random.default_rng(seed=0)


@pytest.fixture(autouse=True)
def reset_global_state():
    """Isolate process caches, callback limits and logging diagnostics per test."""
    _reset_all_state()
    yield
    _reset_all_state()


def _reset_all_state() -> None:
    from tnfr import immutable, rng
    from tnfr.mathematics import backend
    from tnfr.utils import cache, init
    from tnfr.utils.callbacks import callback_manager

    init._reset_logging_state()
    # Clear diagnostics but keep cached modules and their shared identities.
    init.IMPORT_LOG.clear()
    callback_manager.set_callback_error_limit(100)
    backend._BACKEND_CACHE.clear()
    cache.configure_global_cache_layers(replace=True)
    with immutable._IMMUTABLE_CACHE_LOCK:
        immutable._IMMUTABLE_CACHE.clear()
    # Restores graph-based sizing and clears the entries even if a test
    # disabled the seed cache or fixed a different capacity.
    rng.set_cache_maxsize(rng._DEFAULT_CACHE_MAXSIZE)
