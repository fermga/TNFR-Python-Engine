"""Engine hub: self-optimization advisories, pattern discovery and computation.

The hub exposes ``TNFRSelfOptimizingEngine``, ``TNFREmergentPatternEngine``
and ``FFTDynamicsEngine``, the compatibility export of the shared
graph-dynamics owner, each resolved on first access. They are diagnostics and
policies: an advisory or a detected pattern is not an executed operator, a
derived law or a measured improvement. ``tnfr.engines.manifest`` owns the
graph transport of the manifest-driven workflow and
``tnfr.engines.computation`` the backend selection.

    from tnfr.engines.self_optimization import TNFRSelfOptimizingEngine
    from tnfr.engines.pattern_discovery import TNFREmergentPatternEngine
    from tnfr.engines.computation import FFTDynamicsEngine
"""

from importlib import import_module
from typing import Any

# The engines import one another through this hub. Resolving the three exports
# on first access keeps a half-initialized engine from silently dropping out
# of the hub, which an eager import here did depending on the import order.
_EXPORT_MODULES = {
    "TNFRSelfOptimizingEngine": ".self_optimization.engine",
    "TNFREmergentPatternEngine": ".pattern_discovery.mathematical_patterns",
    "FFTDynamicsEngine": ".computation.fft_engine",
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
