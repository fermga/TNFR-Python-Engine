"""Resonance (RA) operator.

RA reads phase-compatible neighbors under U3, blends their EPI into the
target, and applies configured phase and capacity updates to that target.
The admission gate preserves an established kind and forbids a strict
nonzero sign reversal. Optional preconditions assess further readiness.
"""

from __future__ import annotations

from typing import Any, ClassVar

from ..config.operator_names import RESONANCE
from ..types import Glyph, TNFRGraph
from .definitions_base import Operator


class Resonance(Operator):
    """Mix form across compatible neighbors with phase/capacity updates.

    Capacity amplification has its own input threshold. The optional event
    metrics report the source count, input means, capacity ratio and local
    phase alignment relative to the admitted pre-event inputs.
    """

    __slots__ = ()
    name: ClassVar[str] = RESONANCE
    glyph: ClassVar[Glyph] = Glyph.RA

    def _validate_hard_invariants(self, G: TNFRGraph, node: Any) -> None:
        """U3 phase gate (Invariant #2) — always enforced, cannot be disabled."""
        from .preconditions import validate_phase_gate_u3

        validate_phase_gate_u3(G, node, "Resonance")

    def _validate_preconditions(self, G: TNFRGraph, node: Any) -> None:
        """Validate RA-specific preconditions."""
        from .preconditions import validate_resonance

        validate_resonance(G, node)

    def _collect_metrics(
        self, G: TNFRGraph, node: Any, state_before: dict[str, Any]
    ) -> dict[str, Any]:
        """Collect RA metrics including vf amplification tracking."""
        from .metrics import resonance_metrics

        return resonance_metrics(
            G,
            node,
            state_before["epi"],
            vf_before=state_before["vf"],  # vf for amplification tracking
        )


_CANONICAL_RESONANCE_CALL = Resonance.__call__
_CANONICAL_RESONANCE_EXECUTE = Resonance._execute
