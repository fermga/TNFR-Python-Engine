"""Runs of the pulse law that several test modules of this folder read."""

from types import SimpleNamespace

import pytest

import tnfr.pulse as pulse


@pytest.fixture(scope="session")
def apart():
    """Three unequal units that start with no relation, over a time of four.

    The run of the set as it stands writes relations, exchanges capacity and
    leaves the three units emitting apart.
    """
    numbers = pulse.PulseNumbers(full=0.1, share=1.0)
    rates = {0: 1.0, 1: 0.9, 2: 1.15}
    stages = {0: 0.0, 1: 0.3, 2: 0.55}
    forms = {unit: pulse.form_at_stage(stage) for unit, stage in stages.items()}
    medium = pulse.prepare_medium(rates, forms, [(0, 1), (1, 2), (0, 2)], numbers)
    result = pulse.run_pulse(medium, horizon=4.0, step=0.02)
    return SimpleNamespace(medium=medium, forms=forms, rates=rates, result=result)
