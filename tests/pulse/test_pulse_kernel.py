"""The exact kernel of the pulse law.

``tnfr.pulse.kernel`` runs the set as it stands in closed form, with no
registered stage and no step of the flow. It is held here to expectations
that owe nothing to it: the period of a unit alone, the nodal row integrated
apart with a matrix exponential, a dense sampling of the margins before the
first crossing that it finds, and the exact model of the set, which is a
test module and runs no engine code. It is then held to the staged law,
record by record, on media that the two executions run from one
preparation, and each is made to continue the other.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest
from scipy.linalg import expm

import tnfr.pulse as pulse
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_proportions as prop
from tests.operators import _floor_supplied_numbers as numbers
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.pulse import readers
from tnfr.pulse.kernel import PulseKernel, run_pulse_exact
from tnfr.pulse.record import AGAIN, FIRST, KEEP, OUTCOMES, TAKE, PulseRun

RISE = pulse.REGISTERED_RISE
# The chart of the exact models: their sink, with a turn of one.
MODEL_SINK = model.RAISED - model.BOOST / RATIO
# Three units, each related to the other two at three times its sink
# conductance: at one time each of them emits twice.
STRONG = {
    "rates": (1.110331674945548, 1.0651364440894597, 1.7889332709189103),
    "stages": (0.4732038965877109, 0.6469763547831904, 0.2863799732685618),
    "full": 3.0,
}
# Five units at the same conductance. At a time of 2.0849, after the write
# of units 2 and 4, a unit that has not emitted at that instant, 1, and one
# that has, 2, both stand at their level.
MIXED = {
    "pairs": [(0, 1), (0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (2, 4), (3, 4)],
    "rates": (
        0.6396486353018653,
        1.4540590417289296,
        0.9829267168382808,
        0.5428203932949217,
        1.4686052747348535,
    ),
    "stages": (
        0.6340353030164015,
        0.2125428482441124,
        0.6445980849275532,
        0.5025491662748356,
        0.5588848721812999,
    ),
    "full": 3.0,
}


def _model(support, forms, rates, full, share, instants):
    """The exact model of the set, which is a test module, on one medium."""
    medium = support.copy()
    nx.set_edge_attributes(medium, 0.0, "weight")
    exact = prop.ProportionExchangeModel(
        medium,
        full=full,
        step=share,
        intrinsic=list(rates),
        ratio=RATIO,
        band=pulse.QUARTER_TURN,
        rhythm=True,
        reading="pairs",
    )
    record, _state = exact.run(
        [MODEL_SINK + model.BOOST * form for form in forms], instants
    )
    return exact, record


def _kernel(forms, rates, pairs, full=0.1, share=1.0, **options):
    return PulseKernel(
        forms=forms,
        rates=rates,
        pairs=pairs,
        full=full,
        share=share,
        rise=RISE,
        **options,
    )


def _staged(medium, horizon, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return pulse.run_pulse(medium, horizon=horizon, step=0.02, **options)


def _same_record(staged, exact, *, clock=1e-6, relation=5e-6):
    """Whether two records hold the same occurrences, to the error of a flow."""
    assert staged.instants == exact.instants
    assert len(staged.record) == len(exact.record) == len(set(exact.instants))
    for one, other in zip(staged.record, exact.record):
        assert one.number == other.number
        assert one.time == pytest.approx(other.time, abs=clock)
        assert one.emitters == other.emitters
        assert one.outcomes == other.outcomes
        assert one.steps == other.steps
        assert [write[:2] for write in one.writes] == [
            write[:2] for write in other.writes
        ]
        for first, second in zip(one.writes, other.writes):
            assert first[2:] == pytest.approx(second[2:], abs=relation)
    for one, other in zip(staged.events, exact.events):
        assert one.targets == other.targets
        assert one.forms_before == pytest.approx(other.forms_before, abs=relation)
        assert one.forms_after == pytest.approx(other.forms_after, abs=relation)
    assert staged.exchanges == exact.exchanges
    assert (staged.refusals, staged.breaks) == (exact.refusals, exact.breaks)
    return True


def _same_end(staged, exact, *, form=5e-6):
    assert staged.end_time == exact.end_time
    assert staged.forms == pytest.approx(exact.forms, abs=form)
    assert staged.rates == pytest.approx(exact.rates, rel=1e-9)
    assert [pair[:2] for pair in staged.relations] == [
        pair[:2] for pair in exact.relations
    ]
    assert [pair[2] for pair in staged.relations] == pytest.approx(
        [pair[2] for pair in exact.relations], abs=form
    )
    for (since, period), (other_since, other_period) in zip(
        staged.memory, exact.memory
    ):
        assert (since is None) == (other_since is None)
        if since is not None:
            assert since == pytest.approx(other_since, abs=form)
        assert period == pytest.approx(other_period, abs=form)
    return True


def _medium(rates, stages, pairs, full=0.1, share=1.0):
    forms = {unit: pulse.form_at_stage(stage) for unit, stage in stages.items()}
    numbers = pulse.PulseNumbers(full=full, share=share)
    return pulse.prepare_medium(rates, forms, pairs, numbers), forms


# ---------------------------------------------------------------------------
# Expectations that owe nothing to the kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rate, stage", [(0.8, 0.0), (1.25, 0.4), (3.0, 0.999)])
def test_a_unit_alone_emits_at_its_rate(rate, stage):
    """Its period is one over its rate, with no step of a flow in between."""
    kernel = _kernel([pulse.form_at_stage(stage)], [rate], [])
    run = kernel.run(40.5 / rate)
    times = [event.time for event in run.events]
    assert len(times) in (40, 41)
    assert times == pytest.approx(
        [(1.0 - stage + count) / rate for count in range(len(times))], abs=1e-10
    )
    assert [instant.outcomes for instant in run.record] == [(FIRST,)] + [(TAKE,)] * (
        len(times) - 1
    )
    since, period = run.memory[0]
    assert since == times[-1] and period == pytest.approx(1.0 / rate, abs=1e-11)
    assert run.relations == () and run.exchanges == () and run.rates == (rate,)
    assert run.end_time == 40.5 / rate
    # Every form of the record lies between the floor and the raised form.
    for event in run.events:
        assert event.forms_before[0] == pytest.approx(pulse.FLOOR, abs=1e-10)
        assert event.forms_after[0] == pytest.approx(pulse.RAISED, abs=1e-10)


def test_between_two_instants_every_form_follows_the_nodal_row():
    """The flow of the record, integrated apart by a matrix exponential."""
    rates = np.array([1.0, 0.82, 1.21, 0.95])
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    stages = (0.05, 0.4, 0.7, 0.85)
    kernel = _kernel(
        [pulse.form_at_stage(stage) for stage in stages], rates, pairs, full=0.3
    )
    run = kernel.run(6.0)
    assert len(run.record) >= 12 and run.exchanges
    held = dict.fromkeys(pairs, 0.0)
    speed = rates.copy()
    checked = 0
    for instant, following in zip(run.record, run.record[1:]):
        for left, right, _weight, before, after in instant.writes:
            assert held[(left, right)] == before
            held[(left, right)] = after
        for unit, steps in instant.steps:
            speed[unit] *= RISE**steps
        elapsed = following.time - instant.time
        if elapsed <= 0.0:
            continue
        outflow = np.eye(4)
        for (left, right), value in held.items():
            outflow[left, left] += value
            outflow[right, right] += value
            outflow[left, right] -= value
            outflow[right, left] -= value
        last = [event for event in run.events if event.time == instant.time][-1]
        first = [event for event in run.events if event.time == following.time][0]
        flowed = expm(-speed[:, None] * outflow * elapsed) @ np.array(last.forms_after)
        assert first.forms_before == pytest.approx(flowed.tolist(), abs=1e-11)
        # The first unit of the instant stands at its level, and none below it.
        margin = outflow @ flowed - pulse.FLOOR
        assert margin.min() == pytest.approx(0.0, abs=1e-11)
        checked += 1
    assert checked >= 10


def test_the_search_does_not_step_over_the_first_crossing():
    """Dense samples of the margins, taken apart, stay positive before it."""
    rng = np.random.default_rng(20261210)
    checked = 0
    for _trial in range(90):
        size = int(rng.integers(2, 7))
        support = nx.gnp_random_graph(size, 0.7, seed=int(rng.integers(1 << 30)))
        pairs = list(support.edges)
        full = float(rng.choice([0.1, 0.3, 1.0]))
        relations = rng.uniform(0.0, full, len(pairs))
        rates = rng.uniform(0.3, 3.0, size)
        forms = rng.uniform(1.05 * pulse.FLOOR, 2.5, size)
        kernel = _kernel(forms, rates, pairs, full=full, relations=relations)
        if min(kernel.margins()) <= 1e-6:
            continue
        outflow = np.eye(size)
        for (left, right), value in zip(pairs, relations):
            outflow[left, left] += value
            outflow[right, right] += value
            outflow[left, right] -= value
            outflow[right, left] -= value
        run = kernel.run(20.0, max_instants=1)
        (instant,) = run.record
        generator = -rates[:, None] * outflow
        for share in np.linspace(0.0, 1.0, 400, endpoint=False):
            sampled = outflow @ (expm(generator * share * instant.time) @ forms)
            assert (sampled - pulse.FLOOR).min() > 0.0
        arrived = outflow @ (expm(generator * instant.time) @ forms) - pulse.FLOOR
        assert arrived.min() == pytest.approx(0.0, abs=1e-10)
        # The unit at its level emits, with those that its rise opens.
        assert int(np.argmin(arrived)) in instant.emitters
        # A Newton step from the safe side: a handful of flows for a search.
        assert run.searches == 1 and run.flows <= 40
        checked += 1
    assert checked >= 40


@pytest.mark.parametrize(
    "name, full, share, instants",
    [
        ("pair", 0.1, 1.0, 14),
        ("three", 0.1, 1.0, 30),
        ("complete six", 0.1, 1.0, 400),
        ("complete six", 0.3, 0.3, 400),
        ("ring eight", 0.3, 1.0, 400),
        ("path five", 0.1, 0.3, 400),
        ("complete twelve", 0.3, 1.0, 400),
    ],
)
def test_the_kernel_follows_the_exact_model_of_the_set(name, full, share, instants):
    rng = np.random.default_rng(len(name) + int(100 * full) + instants)
    support = {
        "pair": nx.path_graph(2),
        "three": nx.complete_graph(3),
        "complete six": nx.complete_graph(6),
        "ring eight": nx.cycle_graph(8),
        "path five": nx.path_graph(5),
        "complete twelve": nx.complete_graph(12),
    }[name]
    size = support.number_of_nodes()
    if size <= 3:
        stages = (0.0, 0.1, 0.2)[:size]
        speeds = [1.0 / period for period in (1.0, 2.05, 4.2)[:size]]
    else:
        stages = rng.uniform(0.0, 1.0, size).tolist()
        speeds = rng.uniform(0.9, 1.1, size).tolist()
    forms = [pulse.form_at_stage(stage) for stage in stages]
    medium = support.copy()
    nx.set_edge_attributes(medium, 0.0, "weight")
    exact = prop.ProportionExchangeModel(
        medium,
        full=full,
        step=share,
        intrinsic=speeds,
        ratio=RATIO,
        band=pulse.QUARTER_TURN,
        rhythm=True,
        reading="pairs",
    )
    record, _state = exact.run(
        [MODEL_SINK + model.BOOST * form for form in forms], instants
    )
    kernel = _kernel(forms, speeds, list(support.edges), full=full, share=share)
    run = kernel.run(record[-1][0] + 1e-6)

    assert len(run.record) == len(record) == instants
    for instant, (clock, targets) in zip(run.record, record):
        assert instant.time == pytest.approx(clock, abs=1e-8)
        assert tuple(sorted(instant.emitters)) == targets
    between = np.zeros((size, size))
    for left, right, value in run.relations:
        between[left, right] = between[right, left] = value
    assert between == pytest.approx(exact.relations[-1], abs=1e-9)
    assert run.rates == pytest.approx(exact.intrinsic.tolist(), rel=1e-12)
    for (since, period), last, held in zip(run.memory, exact.last, exact.period):
        assert since == pytest.approx(last, abs=1e-8)
        assert period == pytest.approx(held, abs=1e-8)
    assert (run.refusals, run.breaks) == (exact.refusals, exact.breaks)
    if instants == 400:
        # Both rules act in the stretch: the write and the exchange.
        assert max(relation.max() for relation in exact.relations) > 0.2 * full
        assert run.exchanges


@pytest.mark.parametrize("name", ["complete six", "ring eight"])
@pytest.mark.parametrize(
    "power, quarter, full, share",
    [
        (0.5, 0.25, 0.1, 1.0),
        (2.0, 0.25, 0.1, 1.0),
        (1.0, 0.2105, 0.1, 1.0),
        (1.0, 0.375, 0.3, 0.1),
        (1.0, 0.125, 0.03, 1.0),
        (4.0, 0.5, 0.3, 0.3),
    ],
)
def test_the_kernel_follows_the_law_at_other_points_of_its_four_numbers(
    name, power, quarter, full, share
):
    """The rise, the quarter turn, the full conductance and the share, moved.

    The expected side is the law of the reading of the numbers, a test
    module that reads the quarter turn in the gate of the memory and in
    the two weights of the write, as the kernel reads its ``gate``.
    """
    support = {"complete six": nx.complete_graph(6), "ring eight": nx.cycle_graph(8)}[
        name
    ]
    size = support.number_of_nodes()
    rng = np.random.default_rng(17)
    stages = rng.uniform(0.0, 1.0, size).tolist()
    rates = rng.uniform(0.85, 1.15, size).tolist()
    forms = [pulse.form_at_stage(stage) for stage in stages]
    point = {"power": power, "quarter": quarter, "full": full, "share": share}
    exact = numbers.units_at(support, rates, point)
    record, _state = exact.run([MODEL_SINK + model.BOOST * form for form in forms], 300)
    kernel = PulseKernel(
        forms=forms,
        rates=rates,
        pairs=list(support.edges),
        full=full,
        share=share,
        rise=RISE**power,
        gate=quarter,
    )
    run = kernel.run(1e9, max_instants=300)

    assert len(run.record) == len(record) == 300
    for instant, (clock, targets) in zip(run.record, record):
        assert instant.time == pytest.approx(clock, abs=1e-8)
        assert tuple(sorted(instant.emitters)) == targets
    between = np.zeros((size, size))
    for left, right, value in run.relations:
        between[left, right] = between[right, left] = value
    assert between == pytest.approx(exact.between, abs=1e-9)
    assert run.rates == pytest.approx(exact.intrinsic.tolist(), rel=1e-12)
    assert (run.refusals, run.breaks) == (exact.refusals, exact.breaks)
    assert run.exchanges and run.relations


# ---------------------------------------------------------------------------
# The two executions of one law
# ---------------------------------------------------------------------------


def test_the_kernel_and_the_staged_law_write_the_same_record(apart):
    """Three unequal units over a time of four, from one preparation."""
    numbers = apart.medium.numbers
    medium = pulse.prepare_medium(
        apart.rates, apart.forms, list(apart.medium.pairs), numbers
    )
    exact = run_pulse_exact(medium, horizon=4.0)
    staged = apart.result

    assert isinstance(exact, PulseRun) and exact.start_time == 0.0
    # Twelve events in eleven instants: a rewritten relation opens a unit.
    assert len(exact.events) == 12 and len(exact.record) == 11
    assert _same_record(staged, exact) and _same_end(staged, exact)
    assert {outcome for one in exact.record for outcome in one.outcomes} <= set(
        OUTCOMES
    )

    # The readers read either record.
    assert readers.parts_of(exact, since=2.0) == readers.parts_of(staged, since=2.0)
    assert readers.words_of(exact) == readers.words_of(staged)
    for unit, balance in readers.nodal_balance(exact, apart.forms, 0.0).items():
        twin = readers.nodal_balance(staged, apart.forms, 0.0)[unit]
        assert balance.emissions == twin.emissions
        assert balance.by_events == pytest.approx(twin.by_events, abs=1e-9)
        assert balance.by_flow == pytest.approx(twin.by_flow, abs=5e-6)

    # The graph is left as the staged law leaves it, but for what a stage
    # alone writes: the history of operators of a node.
    for unit in exact.units:
        mine, other = medium.graph.nodes[unit], apart.medium.graph.nodes[unit]
        for alias in (ALIAS_EPI, ALIAS_VF, ALIAS_DNFR):
            assert get_attr(mine, alias, None) == pytest.approx(
                get_attr(other, alias, None), abs=5e-6
            )
        # Both leave the stage of the unit at the end as its stored phase.
        turned = get_attr(mine, ALIAS_THETA, None) - get_attr(other, ALIAS_THETA, None)
        assert abs((turned + math.pi) % math.tau - math.pi) < 5e-5
        assert get_attr(other, ALIAS_THETA, None) == pytest.approx(
            math.tau * (readers.stages(staged)[unit] % 1.0), abs=1e-12
        )
        assert not mine.get("glyph_history") and other.get("glyph_history")
    assert {frozenset(edge) for edge in medium.graph.edges} == {
        frozenset(edge) for edge in apart.medium.graph.edges
    }
    assert medium.graph.graph["_t"] == apart.medium.graph.graph["_t"] == 4.0
    coherence = readers.relational_coherence(medium.graph, medium.pairs, numbers.full)
    twin = readers.relational_coherence(
        apart.medium.graph, apart.medium.pairs, numbers.full
    )
    assert coherence.value == pytest.approx(twin.value, abs=5e-5)


def test_the_kernel_writes_the_stored_phase_from_the_stage():
    medium, _forms = _medium(
        {0: 1.0, 1: 0.9}, {0: 0.0, 1: 0.5}, [(0, 1)], full=0.1, share=1.0
    )
    run = run_pulse_exact(medium, horizon=2.6)
    read = readers.stages(run)
    for unit in run.units:
        phase = get_attr(medium.graph.nodes[unit], ALIAS_THETA, None)
        assert phase == pytest.approx(math.tau * (read[unit] % 1.0), abs=1e-12)
        held = get_attr(medium.graph.nodes[("sink", unit)], ALIAS_THETA, None)
        assert held == pytest.approx((phase + math.pi) % math.tau, abs=1e-12)


@pytest.mark.slow
def test_either_execution_continues_the_other(apart):
    """The staged law after the kernel, and the kernel after the staged law."""
    numbers = apart.medium.numbers
    pairs = list(apart.medium.pairs)

    def prepared():
        return pulse.prepare_medium(apart.rates, apart.forms, pairs, numbers)

    whole = run_pulse_exact(prepared(), horizon=4.0)

    first = prepared()
    begun = run_pulse_exact(first, horizon=2.0)
    ended = _staged(first, 2.0, memory=pulse.memory_of(begun))
    assert begun.end_time == 2.0 and ended.end_time == 4.0
    assert len(begun.record) + len(ended.record) == len(whole.record)
    assert _same_end(ended, whole)

    second = prepared()
    begun = _staged(second, 2.0)
    ended = run_pulse_exact(second, horizon=2.0, memory=pulse.memory_of(begun))
    assert ended.start_time == 2.0 and ended.end_time == 4.0
    assert len(begun.record) + len(ended.record) == len(whole.record)
    assert _same_end(ended, whole)
    for one, other in zip(ended.record, whole.record[len(begun.record) :]):
        assert one.time == pytest.approx(other.time, abs=1e-6)
        assert (one.emitters, one.outcomes, one.steps) == (
            other.emitters,
            other.outcomes,
            other.steps,
        )


def test_an_instant_holds_each_unit_once():
    """Three units that each emit twice at one time, in two instants."""
    forms = [pulse.form_at_stage(stage) for stage in STRONG["stages"]]
    kernel = _kernel(forms, STRONG["rates"], [(0, 1), (0, 2), (1, 2)], full=3.0)
    run = kernel.run(2.6)
    assert [instant.emitters for instant in run.record] == [
        (1, 0),
        (2,),
        (0, 1, 2),
        (2, 0, 1),
        (0, 1, 2),
        (2,),
    ]
    third, again = run.record[3], run.record[4]
    assert third.time == again.time
    assert again.outcomes == (AGAIN, AGAIN, AGAIN) and KEEP in third.outcomes
    for instant in run.record:
        assert len(set(instant.emitters)) == len(instant.emitters)
    # The three emit at both instants, so neither moves capacity.
    assert third.steps == again.steps == ()
    assert readers.emission_times(run)[2].count(third.time) == 2


def test_the_two_executions_write_one_record_at_the_full_conductance_of_the_set():
    """Three unequal units at the full conductance adopted on 2026-12-15."""
    rates = {0: 1.0, 1: 0.9, 2: 1.15}
    stages = {0: 0.0, 1: 0.3, 2: 0.55}
    pairs = [(0, 1), (1, 2), (0, 2)]
    full = pulse.FULL_CONDUCTANCE
    staged_medium, _forms = _medium(rates, stages, pairs, full=full)
    exact_medium, _forms = _medium(rates, stages, pairs, full=full)
    assert staged_medium.numbers.rise == pulse.REGISTERED_RISE
    with warnings.catch_warnings():
        # The registered Silence marks its node latent, and the engine warns
        # of a latent node that emits at once: the law holds no such stretch.
        warnings.simplefilter("ignore", UserWarning)
        staged = pulse.run_pulse(staged_medium, horizon=3.0, step=0.02)
    exact = run_pulse_exact(exact_medium, horizon=3.0)
    assert len(exact.events) == 8 and len(exact.record) == 7
    assert len(exact.exchanges) == 7
    assert _same_record(staged, exact) and _same_end(staged, exact)


@pytest.mark.slow
def test_the_staged_law_holds_each_unit_once_in_an_instant_as_well():
    stages = dict(enumerate(STRONG["stages"]))
    rates = dict(enumerate(STRONG["rates"]))
    pairs = [(0, 1), (0, 2), (1, 2)]
    staged_medium, _forms = _medium(rates, stages, pairs, full=3.0)
    exact_medium, _forms = _medium(rates, stages, pairs, full=3.0)
    with warnings.catch_warnings():
        # The registered Silence marks its node latent, and the engine warns
        # of a latent node that emits at once: the law holds no such stretch.
        warnings.simplefilter("ignore", UserWarning)
        staged = pulse.run_pulse(staged_medium, horizon=2.6, step=0.02)
    exact = run_pulse_exact(exact_medium, horizon=2.6)
    # Relations thirty times those of the other cases: the step of the flow
    # of the staged law, which carries no certificate, errs by as much more.
    assert _same_record(staged, exact, clock=1e-5, relation=2e-4)
    assert _same_end(staged, exact, form=2e-4)
    assert staged.record[3].time == staged.record[4].time


def test_a_unit_that_has_not_emitted_joins_the_instant_and_one_that_has_waits():
    """Both stand at their level after a write: the exact model says who emits."""
    support = nx.Graph(MIXED["pairs"])
    forms = [pulse.form_at_stage(stage) for stage in MIXED["stages"]]
    exact, record = _model(support, forms, MIXED["rates"], MIXED["full"], 1.0, 40)
    kernel = _kernel(forms, MIXED["rates"], list(support.edges), full=MIXED["full"])
    run = kernel.run(1e9, max_instants=40)

    assert len(run.record) == len(record) == 40
    for instant, (clock, targets) in zip(run.record, record):
        assert instant.time == pytest.approx(clock, abs=1e-8)
        assert tuple(sorted(instant.emitters)) == targets
    assert run.rates == pytest.approx(exact.intrinsic.tolist(), rel=1e-12)
    # Unit 1 emits in the instant of units 2 and 4, which the exchange
    # therefore reads with three emitters, and unit 2 waits for the next.
    joined, following = run.record[7], run.record[8]
    assert joined.emitters == (2, 4, 1) and joined.time == following.time
    assert sorted(following.emitters) == [0, 1, 2, 4]
    assert AGAIN in following.outcomes
    assert {unit for unit, _steps in joined.steps} == {0, 1, 2, 3, 4}


def test_a_large_medium_follows_the_exact_model_where_units_emit_again():
    """Sixty-four units of which every pair can relate, at a declared conductance."""
    size = 64
    rng = np.random.default_rng(0)
    forms = (pulse.FLOOR + 0.02 + 0.96 * rng.random(size)).tolist()
    rates = np.linspace(1.0, 0.7, size).tolist()
    support = nx.complete_graph(size)
    exact, record = _model(support, forms, rates, 0.3, 1.0, 8)
    kernel = _kernel(forms, rates, list(support.edges), full=0.3)
    run = kernel.run(1e9, max_instants=8)

    for instant, (clock, targets) in zip(run.record, record):
        assert instant.time == pytest.approx(clock, abs=1e-8)
        assert tuple(sorted(instant.emitters)) == targets
    assert run.rates == pytest.approx(exact.intrinsic.tolist(), rel=1e-12)
    # At its first time the whole medium emits, five times over: every pair
    # has two emitters, so no capacity moves.
    first = run.record[0]
    assert all(len(instant.emitters) == size for instant in run.record[:5])
    assert all(instant.time == first.time for instant in run.record[:6])
    assert all(instant.steps == () for instant in run.record[:5])
    assert run.rates[0] == pytest.approx(exact.intrinsic[0], rel=1e-12)


@pytest.mark.slow
def test_the_staged_law_takes_the_same_units_into_that_instant():
    stages = dict(enumerate(MIXED["stages"]))
    rates = dict(enumerate(MIXED["rates"]))
    staged_medium, _forms = _medium(rates, stages, MIXED["pairs"], full=MIXED["full"])
    exact_medium, _forms = _medium(rates, stages, MIXED["pairs"], full=MIXED["full"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        staged = pulse.run_pulse(staged_medium, horizon=2.3, step=0.02)
    exact = run_pulse_exact(exact_medium, horizon=2.3)
    assert _same_record(staged, exact, clock=1e-5, relation=2e-4)
    assert _same_end(staged, exact, form=2e-4)
    assert staged.record[7].emitters == (2, 4, 1)
    assert staged.record[7].time == staged.record[8].time


@pytest.mark.slow
def test_a_medium_of_domains_runs_on_the_kernel():
    """The remesh of two pairs of units, with the steps of its exchange."""
    rates = {0: 1.0, 1: 1.0, 2: 0.9, 3: 0.9}
    stages = {0: 0.0, 1: 0.0, 2: 0.4, 3: 0.4}
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    forms = {unit: pulse.form_at_stage(stage) for unit, stage in stages.items()}
    numbers = pulse.PulseNumbers(full=0.1, share=1.0)

    def domains():
        medium = pulse.prepare_medium(
            rates, forms, pairs, numbers, relations={(0, 1): 0.1, (2, 3): 0.1}
        )
        return pulse.remesh_floor_domains(
            medium.graph,
            [(0, 1), (2, 3)],
            medium=pairs,
            full=0.1,
            floor=pulse.FLOOR,
            boost=pulse.BOOST,
            exchange=True,
        )

    first, second = domains(), domains()
    assert first.steps == {(0, 1): 2.0, (1, 0): 2.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        staged = pulse.run_floor_resonance(
            first.graph,
            medium=first.medium,
            full=first.full,
            share=1.0,
            floor=first.floors,
            boost=pulse.BOOST,
            horizon=3.2,
            step=0.02,
            stage=True,
            gate=pulse.QUARTER_TURN,
            rhythm=True,
            proportion=True,
            exchange=RISE,
            exchange_steps=first.steps,
            memory=first.memory,
        )
    kernel = PulseKernel.from_graph(
        second.graph,
        pairs=second.medium,
        full=second.full,
        share=1.0,
        rise=RISE,
        floor=second.floors,
        memory=second.memory,
        steps=second.steps,
    )
    exact = kernel.run(3.2)
    assert len(exact.record) >= 4 and exact.exchanges
    assert {
        abs(steps) for _number, moved in exact.exchanges for _u, steps in moved
    } == {2.0}
    assert _same_record(staged, exact) and _same_end(staged, exact)


# ---------------------------------------------------------------------------
# Admission
# ---------------------------------------------------------------------------


def test_a_run_ends_at_its_horizon_and_a_further_run_continues_it():
    forms = [pulse.form_at_stage(stage) for stage in (0.0, 0.3, 0.55)]
    pairs = [(0, 1), (0, 2), (1, 2)]
    whole = _kernel(forms, [1.0, 0.9, 1.15], pairs).run(4.0)
    kernel = _kernel(forms, [1.0, 0.9, 1.15], pairs)
    first, second = kernel.run(1.7), kernel.run(2.3)
    assert first.end_time == second.start_time == 1.7 and second.end_time == 4.0
    assert [one.number for one in first.record + second.record] == [
        one.number for one in whole.record
    ]
    assert second.forms == pytest.approx(whole.forms, abs=1e-12)
    for mine, other in zip(second.memory, whole.memory):
        assert mine == pytest.approx(other, abs=1e-12)
    assert first.refusals + second.refusals == whole.refusals
    # A count of instants stops a run where they have closed.
    stopped = _kernel(forms, [1.0, 0.9, 1.15], pairs).run(4.0, max_instants=3)
    assert len(stopped.record) == 3 and stopped.end_time == whole.record[2].time
    assert stopped.record == whole.record[:3]


def test_the_kernel_refuses_an_exchange_across_a_rail_of_capacity():
    forms = [pulse.form_at_stage(0.0), pulse.form_at_stage(0.5)]
    with pytest.raises(ValueError, match="across a configured rail"):
        _kernel(forms, [1.0, 1.0], [(0, 1)], rails=(0.0, 1.05)).run(3.0)
    assert (
        _kernel(forms, [1.0, 1.0], [(0, 1)], rails=(0.0, math.inf)).run(3.0).exchanges
    )


def test_the_kernel_refuses_a_clock_that_does_not_tell_a_crossing():
    forms = [pulse.form_at_stage(stage) for stage in (0.0, 0.5, 0.3)]
    rates, pairs = [1.0, 0.9, 1.2], [(0, 1), (1, 2), (0, 2)]
    base = _kernel(forms, rates, pairs, full=0.3).run(8.0)
    # At a clock of a billion an instant is told within a few of its steps.
    late = _kernel(forms, rates, pairs, full=0.3, clock=1e9).run(8.0)
    assert len(base.record) >= 15
    assert [one.emitters for one in late.record] == [
        one.emitters for one in base.record
    ]
    assert [one.outcomes for one in late.record] == [
        one.outcomes for one in base.record
    ]
    for one, other in zip(late.record, base.record):
        assert one.time - 1e9 == pytest.approx(other.time, abs=8 * math.ulp(1e9))
    # At 1e16 the clock moves in steps of two: it tells no crossing.
    kernel = _kernel(forms, rates, pairs, full=0.3, clock=1e16)
    with pytest.raises(ValueError, match="does not resolve the first crossing"):
        kernel.run(8.0)
    assert kernel.clock == 1e16 and kernel.forms == pytest.approx(forms, abs=0.0)


def test_the_kernel_admits_its_arguments():
    form = pulse.form_at_stage(0.2)
    good = dict(
        forms=[form, form],
        rates=[1.0, 1.0],
        pairs=[(0, 1)],
        full=0.1,
        share=1.0,
        rise=RISE,
    )
    cases = [
        (dict(forms=[]), ValueError, "needs a unit"),
        (dict(forms=[form, 0.0]), ValueError, "above the sink"),
        (dict(forms=[form, True]), TypeError, "Boolean"),
        (dict(forms=[form, math.nan]), ValueError, "finite"),
        (dict(rates=[1.0, 0.0]), ValueError, "positive"),
        (dict(rates=[1.0]), ValueError, "one value per unit"),
        (dict(pairs=[(0, 0)]), ValueError, "two different units"),
        (dict(pairs=[(0, 2)]), ValueError, "names a unit that is none"),
        (dict(pairs=[(0, 1), (1, 0)]), ValueError, "given twice"),
        (dict(pairs=[(0, 1.0)]), TypeError, "by their numbers"),
        (dict(full=0.0), ValueError, "positive"),
        (dict(full=[0.1, 0.1]), ValueError, "one for each item"),
        (dict(share=1.5), ValueError, r"\(0, 1\]"),
        (dict(rise=1.0), ValueError, "greater than one"),
        (dict(gate=0.6), ValueError, r"\(0, 1/2\]"),
        (dict(relations=[0.2]), ValueError, "between zero and the full"),
        (dict(sinks=[1.0, -1.0]), ValueError, "positive"),
        (dict(floors=-1.0), ValueError, "above the sink"),
        (dict(last=[0.5, None]), ValueError, "after the start"),
        (dict(periods=[1.0, 0.0]), ValueError, "positive"),
        (dict(steps=[(1.0,)]), ValueError, "two values per pair"),
        (dict(units=["a", "a"]), ValueError, "each given once"),
        (dict(tolerance=0.0), ValueError, "positive"),
    ]
    for change, kind, message in cases:
        with pytest.raises(kind, match=message):
            PulseKernel(**{**good, **change})
    kernel = PulseKernel(**good)
    with pytest.raises(ValueError, match="horizon"):
        kernel.run(0.0)
    with pytest.raises(ValueError, match="max_instants"):
        kernel.run(1.0, max_instants=0)
    with pytest.raises(TypeError, match="PulseMedium"):
        run_pulse_exact(None, horizon=1.0)


def test_the_kernel_leaves_the_pressure_of_its_form_row_and_refuses_another():
    """The stored pressure at the end, against the form row read by hand."""
    rates = {0: 1.0, 1: 0.9, 2: 1.2}
    stages = {0: 0.0, 1: 0.5, 2: 0.3}
    pairs = [(0, 1), (1, 2), (0, 2)]
    medium, _forms = _medium(rates, stages, pairs, full=0.3)
    run = run_pulse_exact(medium, horizon=2.6)
    graph = medium.graph
    assert run.relations and run.exchanges
    for unit, rate in zip(run.units, run.rates):
        form = get_attr(graph.nodes[unit], ALIAS_EPI, None)
        row = sum(
            data["weight"] * (get_attr(graph.nodes[other], ALIAS_EPI, 0.0) - form)
            for other, data in graph[unit].items()
        )
        stored = get_attr(graph.nodes[unit], ALIAS_VF, None) * get_attr(
            graph.nodes[unit], ALIAS_DNFR, None
        )
        assert row < 0.0 and stored == pytest.approx(rate * row, rel=1e-12)

    # A graph whose pressure is not the form term alone is not that of
    # the law: the kernel refuses to leave its state on it.
    other, forms = _medium(rates, stages, pairs, full=0.3)
    other.graph.graph["DNFR_WEIGHTS"] = {
        "phase": 0.5,
        "epi": 0.5,
        "vf": 0.0,
        "topo": 0.0,
    }
    with pytest.raises(ValueError, match="form term alone"):
        run_pulse_exact(other, horizon=2.6)
    assert other.graph.graph.get("_t", 0.0) == 0.0
    assert not [edge for edge in other.graph.edges if edge in other.pairs]
    for unit, form in forms.items():
        assert get_attr(other.graph.nodes[unit], ALIAS_EPI, None) == form


def test_a_failed_run_leaves_the_graph_of_its_medium_as_it_was():
    medium, forms = _medium({0: 1.0, 1: 1.0}, {0: 0.0, 1: 0.5}, [(0, 1)])
    medium.graph.graph["VF_MAX"] = 1.05
    with pytest.raises(ValueError, match="across a configured rail"):
        run_pulse_exact(medium, horizon=3.0)
    assert medium.graph.graph.get("_t", 0.0) == 0.0
    assert not [edge for edge in medium.graph.edges if edge in medium.pairs]
    for unit, form in forms.items():
        assert get_attr(medium.graph.nodes[unit], ALIAS_EPI, None) == form
