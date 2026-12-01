"""
TNFR Engines Hub - Centralized Mathematical & Optimization Tools

This module centralizes all TNFR engines for easier discovery and maintenance.
Each engine implements specific mathematical capabilities based on TNFR physics.

Engines Available
-----------------
1. **Self-Optimization**: Automatic network optimization using TNFR operators
2. **Pattern Discovery**: Mathematical pattern detection and emergence analysis
3. **Computation**: High-performance computing backends (GPU, FFT, etc.)
4. **Integration**: Emergent integration and multi-scale analysis

Usage
-----
```python
# Direct engine imports
from tnfr.engines.self_optimization import TNFRSelfOptimizingEngine
from tnfr.engines.pattern_discovery import TNFREmergentPatternEngine
from tnfr.engines.computation import FFTDynamicsEngine
from tnfr.engines.integration import TNFREmergentIntegrationEngine

# Or via SDK (recommended)
from tnfr.sdk import TNFR
net = TNFR.create(50).auto_optimize()  # Uses self-optimization engine
```

Architecture
------------
Each engine follows TNFR principles:
- Based on nodal equation: ∂EPI/∂t = νf · ΔNFR(t)
- Respects unified grammar (U1-U6)
- Maintains canonical invariants
- Provides measurable improvements

Documentation
-------------
- Main theory: AGENTS.md (Single Source of Truth)
- Grammar rules: UNIFIED_GRAMMAR_RULES.md
- Individual engine docs in each subdirectory
"""

from importlib import import_module
from typing import Any

# The engines import one another through this hub. Resolving the four exports
# on first access keeps a half-initialized engine from silently dropping out
# of the hub, which an eager import here did depending on the import order.
_EXPORT_MODULES = {
    "TNFRSelfOptimizingEngine": ".self_optimization.engine",
    "TNFREmergentPatternEngine": ".pattern_discovery.mathematical_patterns",
    "FFTDynamicsEngine": ".computation.fft_engine",
    "TNFREmergentIntegrationEngine": ".integration.emergent_integration",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORT_MODULES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


# Version info
__version__ = "0.0.1"
__engines_hub_version__ = "1.0.0"
