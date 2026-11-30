"""Local IL crossings retained to an ordinary joint RA on an enrolled edge."""

import json
import math
from fractions import Fraction

from tests.operators import test_initially_unequal_silent_return as unequal
from tests.operators import test_post_return_opportunity as prior
from tests.operators import test_reciprocal_dissonance_renewal as pair
from tests.operators.test_recurrent_pooled_return import _new_magnitude
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DISSONANCE_AMPLIFICATION as GAIN
from tnfr.operators import Coherence, Contraction, Coupling, Resonance
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.grammar_dynamics import validate_candidate
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.operators.preconditions.dissonance import validate_dissonance_strict
from tnfr.operators.pressure_crossing import (
    install_pressure_crossing_policy,
    last_consumed_pressure_crossing,
    pending_pressure_crossing,
)
from tnfr.research.directed_receipt_clock import retained_directed_silent_return

CUT = 0.4


def _double(value):
    return (value, value)


def _tokens(graph):
    return tuple(
        (pending_pressure_crossing(graph, n), last_consumed_pressure_crossing(graph, n))
        for n in pair.PAIR
    )


def _bare_ra(graph):
    pair._stage(
        execute_neighbor_stage(
            graph, Resonance(), pair.PAIR, require_exact_operator=True
        ),
        "RA",
    )


def _cursors(graph):
    return tuple(len(graph.nodes[n].get("_oz_propagation", ())) for n in pair.PAIR)


def _read_inbox(graph, cursors):
    return tuple(
        _new_magnitude(graph.nodes[n], cursor, peer)
        for n, cursor, peer in zip(pair.PAIR, cursors, reversed(pair.PAIR), strict=True)
    )


def _il(graph):
    pair._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)


def _view(graph):
    return dict(
        form=pair._forms(graph),
        pressure=pair._values(graph, ALIAS_DNFR),
        capacity=pair._values(graph, ALIAS_VF),
        phase=pair._values(graph, ALIAS_THETA),
        clock=graph.graph["_t"],
        debts=tuple(read_grammar_state(graph.nodes[n]).u2_debt for n in pair.PAIR),
        recent=tuple(read_grammar_state(graph.nodes[n]).history[-1] for n in pair.PAIR),
    )


def test_centered_return_arms_on_coherence_and_spends_at_ordinary_resonance(
    record_property,
):
    graph, word, records, _, first_pressures, _ = prior._first_return()
    before_enrollment = _view(graph)
    install_pressure_crossing_policy(graph, pair.PAIR, request_below=CUT)
    assert _view(graph) == before_enrollment and _tokens(graph) == _double((None, None))
    cursors = _cursors(graph)
    _bare_ra(graph)
    word += ("RA",)
    pair._context(graph, word, 0)
    assert all(p >= CUT for p in first_pressures)
    assert _read_inbox(graph, cursors) == (None, None)
    pair._pointwise(graph, Contraction())
    pair._stage(
        execute_coupling_stage(graph, Coupling(), pair.PAIR, preserve_relations=True),
        "UM",
    )
    pre_il = pair._values(graph, ALIAS_DNFR)
    _il(graph)
    word += ("NUL", "UM", "IL")
    pair._context(graph, word, 0)
    source = len(word)
    pressures = pair._values(graph, ALIAS_DNFR)
    assert min(pre_il) >= CUT > max(pressures)
    entries = pair._forms(graph)
    assert entries == _double(5 / 32)
    assert _tokens(graph) == _double((source, None))
    origin = graph.graph["_t"]
    choices = tuple(
        retained_directed_silent_return(
            memory=memory,
            completed_duration=origin - memory.origin,
            pre_decision_pressure=before,
            returned_pressure=after,
            entry_form=entry,
            origin=origin,
        )
        for memory, before, after, entry in zip(
            records, first_pressures, pressures, entries, strict=True
        )
    )
    assert all(choice.duration == unequal.SECOND for choice in choices)
    endpoints = unequal._emit(graph, word, choices)
    word += ("AL",)
    assert min(endpoints) > 0.2 and _tokens(graph) == _double((source, None))
    now = graph.graph["_t"]
    _bare_ra(graph)
    word += ("RA", "OZ")
    pair._context(graph, word, 1)
    assert _tokens(graph) == _double((None, source))
    incoming = _read_inbox(graph, cursors)
    assert incoming == tuple(GAIN * p - p for p in reversed(pressures))
    assert pair._values(graph, ALIAS_DNFR) == tuple(
        math.fsum((GAIN * p, signal))
        for p, signal in zip(pressures, incoming, strict=True)
    )
    assert now == graph.graph["_t"] == 1.5841141823931852
    assert pair._forms(graph) == _double(unequal.TARGET)
    record_property(
        "centered",
        json.dumps(
            dict(
                word=word,
                source=source,
                clock=now,
                pre_il=pre_il,
                post_il=pressures,
                first_pressures=first_pressures,
                forms_after_al=endpoints,
                consumed=_tokens(graph),
                incoming=incoming,
                final=_view(graph),
            )
        ),
    )


def _prepare_symmetric(entry, before_il, capacity, clock):
    # The preparation IL occurs before enrollment. Its telemetry must not arm the edge.
    graph = pair._prepare(
        _double(entry), _double(before_il), capacity, initial_clock=clock
    )
    del graph.graph["GLYPH_FACTORS"]["OZ_dnfr_factor"]
    install_pressure_crossing_policy(graph, pair.PAIR, request_below=CUT)
    assert _tokens(graph) == _double((None, None))
    _il(graph)
    assert _tokens(graph) == _double((2, None))
    return graph


def test_equal_pressure_after_real_consumption_and_after_a_fresh_crossing(
    record_property,
):
    x = 7 / 32
    signal = GAIN * x - x
    y = math.fsum((GAIN * x, signal))
    assert 2 * x >= CUT > x and 2 * y >= CUT > y and signal > 0.05
    spent = _prepare_symmetric(5 / 32, 2 * x, 0.25, 0.0)
    start_word = ("IL", "IL")
    cursors = _cursors(spent)
    _bare_ra(spent)
    pair._context(spent, start_word + ("RA",), 0)
    assert pair._forms(spent) == _double(5 / 32)
    assert _tokens(spent) == _double((2, None)) and _read_inbox(spent, cursors) == (
        None,
        None,
    )
    assert pair._values(spent, ALIAS_VF) == _double(0.5)
    episode = execute_emission_episode(
        spent, pair.PAIR, duration=0.5, method="euler", n_jobs=1
    )
    assert episode.exact_rates == _double(Fraction(7, 64))
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    assert episode.final_time == 0.5 and _tokens(spent) == _double((2, None))
    assert pair._forms(spent) == _double(27 / 128)
    _bare_ra(spent)
    spent_word = start_word + ("RA", "AL", "RA", "OZ")
    pair._context(spent, spent_word, 1)
    assert _read_inbox(spent, cursors) == _double(signal)
    assert _tokens(spent) == _double((None, 2))
    assert pair._values(spent, ALIAS_DNFR) == _double(y)
    assert pair._values(spent, ALIAS_VF) == _double(1.0)

    fresh = _prepare_symmetric(27 / 128, 2 * y, 1.0, 0.5)
    assert pair._values(fresh, ALIAS_DNFR) == _double(y)
    # This non-crossing IL resolves the prior OZ under the same law in both arms.
    for graph, word in ((spent, spent_word), (fresh, start_word)):
        _il(graph)
        pair._context(graph, word + ("IL",), 0)
    before = _view(spent)
    assert before == _view(fresh) and before["pressure"] == _double(y / 2)
    fresh_status, spent_status = _tokens(fresh), _tokens(spent)
    assert fresh_status == _double((2, None)) and spent_status == _double((None, 2))
    spent_cursors, fresh_cursors = _cursors(spent), _cursors(fresh)
    _bare_ra(spent)
    _bare_ra(fresh)
    spent_word += ("IL", "RA")
    fresh_word = start_word + ("IL", "RA", "OZ")
    pair._context(spent, spent_word, 0)
    pair._context(fresh, fresh_word, 1)
    assert _tokens(spent) == _tokens(fresh) == _double((None, 2))
    assert pair._forms(spent) == pair._forms(fresh) == before["form"]
    assert spent.graph["_t"] == fresh.graph["_t"] == before["clock"]
    assert pair._values(spent, ALIAS_DNFR) == before["pressure"]
    assert _read_inbox(spent, spent_cursors) == (None, None)
    for n in pair.PAIR:
        validate_dissonance_strict(spent, n)
        assert validate_candidate(spent, n, "OZ").allowed
    new_signal = GAIN * (y / 2) - y / 2
    assert new_signal > 0.05 and _read_inbox(fresh, fresh_cursors) == _double(
        new_signal
    )
    assert pair._values(fresh, ALIAS_DNFR) == _double(
        math.fsum((GAIN * (y / 2), new_signal))
    )
    record_property(
        "matched",
        json.dumps(
            dict(
                first_crossing=x,
                held_below_floor=5 / 32,
                after_spending=y,
                pending_before=fresh_status,
                spent_before=spent_status,
                matched_before=before,
                fresh_word=fresh_word,
                spent_word=spent_word,
                fresh_incoming=_read_inbox(fresh, fresh_cursors),
                spent_incoming=_read_inbox(spent, spent_cursors),
                fresh_after=_view(fresh),
                spent_after=_view(spent),
            )
        ),
    )
