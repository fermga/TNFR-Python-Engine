# Torch Backend Support

**Status:** Supported optional numerical backend
**Scope:** Backend compatibility; no dedicated CUDA engine or speedup guarantee

Install the optional Torch dependency with:

```bash
pip install -e ".[compute-torch]"
```

Request the backend through the public mathematics backend interface and inspect
the actual selection:

```python
from tnfr.mathematics.backend import get_backend

backend = get_backend("torch")
print(backend.name, backend.get_device_name())
```

If Torch is unavailable, `get_backend("torch")` can return the NumPy fallback.
Check `backend.name == "torch"` when Torch execution is required. A Torch backend
can itself use CPU or CUDA according to the installation, device availability
and `TNFR_CUDA_ENABLED`; requesting Torch does not guarantee GPU execution.
`backend.get_backend_info()` exposes additional execution metadata.

Backend agreement is covered by
[`tests/mathematics/test_backends.py`](../tests/mathematics/test_backends.py).
Those backend-specific checks skip when the requested dependency is unavailable;
a passing NumPy-only run does not establish Torch agreement.

TNFR does not currently ship the historical
tnfr.engines.computation.gpu_engine.TNFRGPUEngine class. The retired
[pytorch_cuda_demo.py](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/examples/10_applications/pytorch_cuda_demo.py)
example compared Torch operations with NumPy and reported the selected device;
it asserted no CUDA speedup. The canonical graph-pressure adapter currently
reports a CPU realization.

A future GPU acceleration claim must include:

1. an implementation reachable through a supported public API;
2. numerical agreement with the canonical CPU computation;
3. reproducible inputs, seeds, hardware and software versions;
4. warm-up, transfer-time and memory accounting;
5. recorded benchmark results with uncertainty and crossover sizes.

Until those conditions are met, `compute-torch` means optional Torch numerical
compatibility, not guaranteed CUDA acceleration.
