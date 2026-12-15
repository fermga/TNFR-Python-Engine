"""Exact model of the floor rule set written in angles, with a step of phase.

``angles`` and ``forms`` are the two directions of the chart between the
form of a unit and its angle, the share of the free fall from the raised
form that the form has covered. ``phase_rates`` is the phase row that the
form row gives. ``PhaseStepModel`` adds one event to the set: after an
emission, a unit related to an emitter and within the gate of its angle
moves its own angle by a share toward the circular mean of its related
units inside that gate. In form that move is a dilation about the sink.

No engine code runs: these are the independent side of the comparisons.
"""

import math

import numpy as np

from tests.operators._floor_emission_model import RAISED
from tests.operators._floor_group_model import WeightedFloorModel


def angles(model, state):
    """Angle of every unit, in turns, at the forms ``state``."""
    heights = np.asarray(state, float) - model.sink
    return np.log((RAISED - model.sink) / heights) / model.turn


def forms(model, turns):
    """Forms of the units that stand at the angles ``turns``."""
    return model.sink + (RAISED - model.sink) * np.exp(
        -model.turn * np.asarray(turns, float)
    )


def phase_rates(model, turns):
    """Rate of every angle, in turns per unit time, from the angles alone."""
    turns = np.asarray(turns, float)
    apart = turns[None, :] - turns[:, None]
    pull = (model.between * (1.0 - np.exp(-model.turn * apart))).sum(axis=1)
    return model.intrinsic * (model.sinks + pull) / model.turn


def consensus_move(own, others, share, gate):
    """Move of an angle, in turns, toward the circular mean of its gate.

    ``others`` are the angles of the related units. Those within ``gate`` of
    ``own`` on the circle enter the mean, and the move is ``share`` of the
    shortest arc from ``own`` to it. This is the phase action of the
    registered Coupling on its target, with its two-way write off.
    """
    apart = [(other - own + 0.5) % 1.0 - 0.5 for other in others]
    inside = [2.0 * math.pi * gap for gap in apart if abs(gap) <= gate]
    if not inside:
        return 0.0
    mean = math.atan2(sum(map(math.sin, inside)), sum(map(math.cos, inside)))
    return share * mean / (2.0 * math.pi)


class PhaseStepModel(WeightedFloorModel):
    """The set with a step of phase after each emission.

    A unit related to an emitter, which did not emit and lies within the
    gate of it, moves its angle by ``consensus_move`` over its related
    units. Every unit reads the angles that follow the emission. In form
    the move is a dilation about the sink.
    """

    def __init__(self, support, *, share, gate=0.25, **options):
        super().__init__(support, **options)
        self.share, self.gate = share, gate
        self.moved, self.turns = (), ()

    def event(self, state):
        elapsed, targets, after = super().event(state)
        turns = angles(self, after) % 1.0
        moves = {}
        for unit, related in enumerate(self.related):
            emitters = [other for other in related if other in targets]
            if unit in targets or not emitters:
                continue
            apart = (turns[emitters] - turns[unit] + 0.5) % 1.0 - 0.5
            if np.abs(apart).min() > self.gate:
                continue
            moves[unit] = consensus_move(
                turns[unit], turns[list(related)], self.share, self.gate
            )
        for unit, move in moves.items():
            height = after[unit] - self.sink
            after[unit] = self.sink + height * math.exp(-self.turn * move)
        self.moved, self.turns = tuple(moves), tuple(moves.values())
        return elapsed, targets, after
