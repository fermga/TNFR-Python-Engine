"""Engine facades stay available whichever module is imported first.

The structural-field owner, the self-optimizing engine and pattern discovery
import one another. Each guarded its import with ``except ImportError``, so a
half-initialized partner silently disabled one of them and the outcome
depended on the import order. These cold-process controls fix the order
explicitly; they assert availability, not any optimization.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

_PROBE = """
import importlib
import sys

importlib.import_module(sys.argv[1])

import tnfr.dynamics.self_optimizing_engine as optimizer
import tnfr.engines as hub
import tnfr.engines.pattern_discovery.mathematical_patterns as patterns
import tnfr.physics.fields as fields

assert optimizer.HAS_UNIFIED_FIELDS is True
assert optimizer.HAS_ENGINES is True
assert fields._self_optimizing_available() is True
assert fields.TNFRSelfOptimizingEngine is optimizer.TNFRSelfOptimizingEngine
assert hub.__all__ == [
    "TNFRSelfOptimizingEngine",
    "TNFREmergentPatternEngine",
    "FFTDynamicsEngine",
]
assert hub.TNFRSelfOptimizingEngine is optimizer.TNFRSelfOptimizingEngine
assert hub.TNFREmergentPatternEngine is patterns.TNFREmergentPatternEngine
assert hub.FFTDynamicsEngine is not None
for absent in ("not_an_engine", "TNFREmergentIntegrationEngine"):
    try:
        getattr(hub, absent)
    except AttributeError:
        pass
    else:
        raise AssertionError(f"{absent} must not resolve through the hub")
"""


@pytest.mark.parametrize(
    "first",
    (
        "tnfr",
        "tnfr.physics.fields",
        "tnfr.dynamics.self_optimizing_engine",
        "tnfr.engines.pattern_discovery.mathematical_patterns",
        "tnfr.engines",
    ),
)
def test_engine_availability_does_not_depend_on_import_order(
    first: str, source_tree_environment
) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", _PROBE, first],
        capture_output=True,
        text=True,
        env=source_tree_environment,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_pattern_hints_carry_a_plain_opportunity_label() -> None:
    # The label is a string of the discovery record; no engine resolves it.
    from tnfr.engines.pattern_discovery import mathematical_patterns as patterns

    hint = patterns._make_integration_hint("eigenmode_resonance", {"modes": (0, 1)})
    assert hint == {
        "kind": "eigenmode_resonance",
        "metadata": {"modes": (0, 1)},
        "opportunity_type": "spectral_sharing",
    }
    assert "opportunity_type" not in patterns._make_integration_hint("unlisted")
