"""The declared reading of the coherence and the words of media at rest.

``tests.pulse._pulse_rest_reading`` owns the runs of the reading of
``theory/PULSE_REST.md`` and is kept as it ran. Its parts are held here on
media small enough to say what they have to read, on one run of its pilot
starts, and on lists of runs made by hand for its criteria. No run of its
reserved starts is made here.
"""

import networkx as nx
import numpy as np
import pytest

import tnfr.pulse as pulse
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_pressure_sweep as sweep
from tests.operators._floor_resonant_relation_sweep import rates_of
from tests.pulse import _pulse_rest_reading as reading
from tnfr.pulse import language, readers
from tnfr.pulse.kernel import PulseKernel

# Four units on a path that come to rest in two parts of two.
RATES = (1.02, 1.019, 0.975, 1.006)
STAGES = (0.873, 0.37, 0.167, 0.022)
PAIRS = ((0, 1), (1, 2), (2, 3))
FULL = 0.1


def _at_rest():
    kernel = PulseKernel(
        forms=[pulse.form_at_stage(stage) for stage in STAGES],
        rates=RATES,
        pairs=PAIRS,
        full=FULL,
        share=1.0,
        rise=pulse.REGISTERED_RISE,
    )
    kernel.run(300.0)
    return kernel, kernel.run(100.0)


def test_the_grid_is_the_declared_one():
    assert (reading.PILOT, reading.RESERVED) == ((0, 1), (8, 9, 10, 11))
    assert not set(reading.PILOT) & set(reading.RESERVED)
    assert (reading.WINDOW, reading.FORMATION, reading.READ) == (100.0, 12, 3)
    assert (reading.FULL, reading.SHARES) == ((0.1, 0.3), (1.0, 0.1))
    todo = reading.tasks()
    assert len(todo) == 160 == len({(a, tuple(b), c, d, e) for a, b, c, d, e in todo})
    assert {task[2] for task in todo} == set(reading.RESERVED)
    assert len(reading.tasks(reading.PILOT)) == 80
    sizes = {name: build().number_of_nodes() for name, build in reading.MEDIA.items()}
    assert sizes == {
        "complete12": 12,
        "complete24": 24,
        "ring24": 24,
        "torus36": 36,
        "random20": 20,
    }
    assert {name: build().number_of_edges() for name, build in reading.MEDIA.items()}[
        "torus36"
    ] == 72
    # The starts and the rates are those of the readings of the line, in the
    # chart in which the sink stands at zero and the boost is one.
    for seed in (0, 8):
        mine = np.array(reading.forms_of(12, seed))
        theirs = (sweep.start(12, seed) - model.FLOOR) / model.BOOST
        assert (mine - pulse.FLOOR) / pulse.BOOST == pytest.approx(theirs, abs=1e-15)
        assert pulse.FLOOR < mine.min() and mine.max() < pulse.RAISED
    for kind in reading.KINDS:
        assert reading.rates_of(20, kind) == pytest.approx(
            rates_of(20, kind).tolist(), abs=1e-15
        )


def test_a_stretch_at_rest_in_parts_is_read():
    """Two parts of two on a path: what the functions of the reading give."""
    kernel, stretch = _at_rest()
    parts, kind, width = reading.stretch_of(stretch)
    assert parts == ((0, 1), (2, 3)) and kind == "settled" and width <= reading.WIDTH
    relations = dict(zip(PAIRS, kernel.relations))
    # Inside each part the pair is whole, and the pair between them holds
    # the weight of their lag.
    missed, closest = reading.lags_between(stretch, parts, relations, FULL)
    assert relations[(0, 1)] == relations[(2, 3)] == FULL
    assert missed <= reading.LAGGED and 0.0 < closest <= 0.5
    weight = max(0.0, 1.0 - closest / pulse.QUARTER_TURN)
    assert relations[(1, 2)] / FULL == pytest.approx(weight, abs=reading.LAGGED)
    cut = {frozenset(part) for part in parts}
    whole = reading.cut_of_relations(4, relations, FULL, 1.0 - reading.JOINED)
    assert whole == cut
    half = reading.cut_of_relations(4, relations, FULL, reading.HALF)
    assert (half == cut) == (relations[(1, 2)] <= reading.HALF * FULL)
    # The words of the stretch are those of a medium at rest.
    found = language.read_grammar(language.occurrences_of(stretch, FULL))
    assert [name for name, _count in found.counts] == [
        "emission",
        "take",
        "rise",
        "settle",
        "fall",
    ]
    assert all(allowed for _one, allowed, _rules in found.decisions)


def test_a_stretch_that_moves_is_read_as_moving():
    kernel = PulseKernel(
        forms=[pulse.form_at_stage(stage) for stage in STAGES],
        rates=RATES,
        pairs=PAIRS,
        full=FULL,
        share=1.0,
        rise=pulse.REGISTERED_RISE,
    )
    # The first cycles of the run: the parts have not formed.
    parts, kind, width = reading.stretch_of(kernel.run(6.0))
    assert kind == "moving" and width > reading.WIDTH and len(parts) > 1
    # One unit alone is one part, at rest.
    alone = PulseKernel(
        forms=[pulse.form_at_stage(0.3)],
        rates=[1.1],
        pairs=[],
        full=FULL,
        share=1.0,
        rise=pulse.REGISTERED_RISE,
    )
    assert reading.stretch_of(alone.run(20.0))[:2] == (((0,),), "one")


@pytest.mark.slow
def test_a_run_of_the_pilot_starts():
    """Twelve units in which every pair can relate, from the pilot start 0."""
    found = reading.run("complete12", ("step", 0.3), 0, 0.1, 1.0)
    assert (found["size"], found["pairs"]) == (12, 66)
    assert found["kind"] == "settled" and found["parts"] == [2, 10]
    # Forty-six of the sixty-six pairs lie inside the two parts.
    assert found["share_inside"] == pytest.approx(46 / 66, abs=1e-15)
    assert found["lowest_inside"] >= 1.0 - reading.WHOLE
    assert found["highest_between"] == 0.0 and found["above_half"] == 0
    assert found["coherence"] == pytest.approx(46 / 66, abs=1e-12)
    assert found["half_cut_matches"] and found["whole_cut_matches"]
    assert found["lag_error"] <= reading.LAGGED and found["closest_parts"] >= 0.25
    formation, read = found["words"]["formation"], found["words"]["read"]
    assert set(read) == {"emission", "take", "rise", "settle", "fall"}
    assert all(asked == passed for asked, passed, _refused in read.values())
    assert formation["break"][0] == found["breaks"] == 2
    assert formation["raise"][2] == {"U4b": 63}
    # The reading is one history for every unit, from the start of the run.
    assert formation["emission"][0] + read["emission"][0] == pytest.approx(
        12 * 1500 * 0.955, rel=0.02
    )


def _found(kind, **changes):
    words = {"emission": [4, 4, {}], "take": [4, 4, {}], "rise": [2, 2, {}]}
    base = {
        "kind": kind,
        "lowest_inside": 1.0,
        "highest_between": 0.0,
        "above_half": 0,
        "coherence": 0.6,
        "share_inside": 0.6,
        "half_cut_matches": True,
        "whole_cut_matches": True,
        "lag_error": 0.0,
        "closest_parts": 0.3,
        "words": {"formation": dict(words), "read": dict(words)},
        "breaks": 0,
        "seconds": 1.0,
    }
    base.update(changes)
    return ("task", base)


def test_the_criteria_are_read_from_the_runs():
    met = [_found("settled") for _ in range(9)] + [_found("one") for _ in range(9)]
    read = reading.regularities(met + [_found("moving", lowest_inside=0.4)])
    assert read["kinds"] == {"one": 9, "settled": 9, "moving": 1}
    assert all(read["criteria"][name] for name in read["criteria"] if name[:2] != "L4")
    # No break in these runs: the criterion on breaks says nothing.
    assert read["criteria"]["L4 a break is admitted"] is None

    # One run in ten may miss a criterion of most, and none one of every.
    half = _found("settled", highest_between=0.7, above_half=2, half_cut_matches=False)
    one_in_ten = reading.regularities(met[:9] + [half])
    assert one_in_ten["criteria"]["K2 between parts no pair holds a half"] is True
    two_in_ten = reading.regularities(met[:8] + [half, half])
    assert two_in_ten["criteria"]["K2 between parts no pair holds a half"] is False
    assert two_in_ten["shares"]["K2"] == [8, 10]
    assert two_in_ten["between"]["settled pairs above a half"] == 4
    loose = reading.regularities(met + [_found("one", lowest_inside=0.99)])
    assert loose["criteria"]["K1 inside a part every pair is full"] is False
    late = reading.regularities(met + [_found("settled", lag_error=1e-3)])
    assert (
        late["criteria"]["K1 between parts a pair holds the weight of its lag"] is False
    )
    apart = reading.regularities(met[:9] + [_found("one", whole_cut_matches=False)] * 2)
    assert apart["criteria"]["K3 the whole pairs give the cut"] is False
    far = reading.regularities([_found("settled", coherence=0.75)] * 2 + met[:9])
    assert far["criteria"]["K4 the coherence is the share inside the parts"] is False

    refused = {"formation": {"rise": [5, 4, {"U2": 1}]}, "read": {}}
    stage = reading.regularities(met + [_found("one", words=refused)] * 2)
    assert stage["criteria"]["L3 the grammar refuses no executed stage"] is True
    assert stage["shares"]["L3"] == [18, 20]
    quiet = {"formation": {}, "read": {"raise": [3, 1, {"U4b": 2}]}}
    noisy = reading.regularities(met + [_found("settled", words=quiet)])
    assert noisy["criteria"]["L2 at rest the grammar refuses nothing"] is False
    assert noisy["words"]["read, at rest"]["raise"] == [3, 1, {"U4b": 2}]
    broke = {"formation": {"break": [10, 9, {"U2": 1}]}, "read": {}}
    kept = reading.regularities([_found("moving", words=broke, breaks=10)])
    assert kept["criteria"]["L4 a break is admitted"] is True
    assert kept["shares"]["L4"] == [9, 10] and kept["breaks"] == 10

    # A run that failed is missing, and a criterion with no run says nothing.
    lost = reading.regularities([("task", {"error": "ValueError: x", "seconds": 0.1})])
    assert (lost["runs"], lost["missing"]) == (1, 1)
    assert set(lost["criteria"].values()) == {None}


def test_the_readers_of_the_engine_give_the_coherence_of_the_reading():
    """The share inside the parts and the coherence of a medium at rest."""
    kernel, stretch = _at_rest()
    graph = nx.Graph()
    graph.add_nodes_from(range(4))
    for (left, right), value in zip(PAIRS, kernel.relations):
        if value > 0.0:
            graph.add_edge(left, right, weight=value)
    parts = readers.parts_of(stretch)
    coherence = readers.relational_coherence(graph, PAIRS, FULL, parts=parts)
    assert coherence.inside == (1.0, 1.0)
    between = kernel.relations[1] / FULL
    assert coherence.between == pytest.approx(between, abs=1e-15)
    # Two of the three pairs lie inside the parts.
    assert coherence.value == pytest.approx((2.0 + between) / 3.0, abs=1e-15)
