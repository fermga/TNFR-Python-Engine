"""Earlier import path of :mod:`tnfr.pulse.resonance`.

The law moved to the canonical package ``tnfr.pulse`` on 2026-12-09. This
name stays importable and is that module itself, so every name of it,
public or not, is the one of the canonical owner.
"""

import sys

from tnfr.pulse import resonance as _canonical

sys.modules[__name__] = _canonical
