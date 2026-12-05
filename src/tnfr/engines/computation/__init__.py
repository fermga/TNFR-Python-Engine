"""TNFR Computation Engines

Computation adapters for backend selection and graph dynamics.
Backend availability and actual acceleration are reported by each operation;
importing this namespace does not establish a speedup or a dynamical theorem.

Main Classes:
- TNFRUnifiedGPUSystem: Backend selection and CPU/GPU provenance
- FFTDynamicsEngine: Compatibility export of the shared graph-dynamics owner

Usage:
```python
from tnfr.engines.computation import get_unified_gpu_system
gpu_system = get_unified_gpu_system()
```
"""

try:
    from .unified_gpu_system import (
        GPUOperationResult,
        TNFRUnifiedGPUSystem,
        UnifiedGPUConfig,
        cleanup_unified_gpu_memory,
        compute_unified_delta_nfr,
        compute_unified_structural_fields,
        get_unified_gpu_stats,
        get_unified_gpu_system,
    )

    __all__ = [
        # Unified GPU System (consolidates all GPU functionality)
        "TNFRUnifiedGPUSystem",
        "UnifiedGPUConfig",
        "GPUOperationResult",
        "get_unified_gpu_system",
        "compute_unified_delta_nfr",
        "compute_unified_structural_fields",
        "cleanup_unified_gpu_memory",
        "get_unified_gpu_stats",
    ]
except ImportError:
    __all__ = []

try:
    from .fft_engine import FFTDynamicsEngine

    __all__.append("FFTDynamicsEngine")
except ImportError:
    pass
