from __future__ import annotations

from typing import Any, ClassVar

from ..types import Glyph, NodeId, TNFRGraph

__all__ = [
    "Operator",
    "Emission",
    "Reception",
    "Coherence",
    "Dissonance",
    "Coupling",
    "Resonance",
    "Silence",
    "Expansion",
    "Contraction",
    "SelfOrganization",
    "Mutation",
    "Transition",
    "Recursivity",
]

from .definitions_base import Operator as Operator

class Emission(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Reception(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Coherence(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Dissonance(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Coupling(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Resonance(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Silence(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Expansion(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Contraction(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class SelfOrganization(Operator):
    def _compute_epi_acceleration(self, G: TNFRGraph, node: NodeId) -> float: ...
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Mutation(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Transition(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]

class Recursivity(Operator):
    name: ClassVar[str]
    glyph: ClassVar[Glyph]
