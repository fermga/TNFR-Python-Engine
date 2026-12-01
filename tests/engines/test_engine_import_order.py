"""Engine facades stay available whichever module is imported first.

The structural-field owner, the self-optimizing engine, pattern discovery and
the integration engine import one another. Each guarded its import with
``except ImportError``, so a half-initialized partner silently disabled one of
them and the outcome depended on the import order. These cold-process controls
fix the order explicitly; they assert availability, not any optimization.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

_PROBE = """
import importlib
import sys

importlib.import_module(sys.argv[1])

import tnfr.dynamics.emergent_integration_engine as integration
import tnfr.dynamics.self_optimizing_engine as optimizer
import tnfr.engines as hub
import tnfr.engines.pattern_discovery.mathematical_patterns as patterns
import tnfr.physics.fields as fields

assert optimizer.HAS_UNIFIED_FIELDS is True
assert optimizer.HAS_ENGINES is True
assert integration.HAS_ALL_ENGINES is True
assert fields._self_optimizing_available() is True
assert fields.TNFRSelfOptimizingEngine is optimizer.TNFRSelfOptimizingEngine
assert hub.__all__ == [
    "TNFRSelfOptimizingEngine",
    "TNFREmergentPatternEngine",
    "FFTDynamicsEngine",
    "TNFREmergentIntegrationEngine",
]
assert hub.TNFRSelfOptimizingEngine is optimizer.TNFRSelfOptimizingEngine
assert hub.TNFREmergentPatternEngine is patterns.TNFREmergentPatternEngine
assert hub.TNFREmergentIntegrationEngine is integration.TNFREmergentIntegrationEngine
assert hub.FFTDynamicsEngine is not None
try:
    hub.not_an_engine
except AttributeError:
    pass
else:
    raise AssertionError("an unknown hub name must raise AttributeError")
"""


@pytest.mark.parametrize(
    "first",
    (
        "tnfr",
        "tnfr.physics.fields",
        "tnfr.dynamics.self_optimizing_engine",
        "tnfr.dynamics.emergent_integration_engine",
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


def test_pattern_hints_name_existing_integration_opportunities() -> None:
    # The labels are written out in pattern discovery to avoid the import
    # cycle; they must remain values of the integration engine's enumeration.
    from tnfr.dynamics.emergent_integration_engine import IntegrationOpportunity
    from tnfr.engines.pattern_discovery import mathematical_patterns as patterns

    declared = {opportunity.value for opportunity in IntegrationOpportunity}
    assert set(patterns._INTEGRATION_HINT_MAPPING.values()) <= declared
    hint = patterns._make_integration_hint("eigenmode_resonance", {"modes": (0, 1)})
    assert hint == {
        "kind": "eigenmode_resonance",
        "metadata": {"modes": (0, 1)},
        "opportunity_type": IntegrationOpportunity.SPECTRAL_SHARING.value,
    }
    assert "opportunity_type" not in patterns._make_integration_hint("unlisted")
