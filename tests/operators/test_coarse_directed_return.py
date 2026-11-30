"""Coarse pre-OZ memory at two exact pooled-return decisions, without graph replay."""

import json
import math
from dataclasses import asdict
from fractions import Fraction

import pytest

from tnfr.constants.canonical import DISSONANCE_AMPLIFICATION as GAIN
from tnfr.research.coarse_directed_return import (
    coarse_silent_histories,
    saved_pressure_cell,
)
from tnfr.research.directed_receipt_clock import directed_receipt_pooled_return

LOW, HIGH = 23 / 64, 25 / 64
Q = 2**-54
ENTRY = 5 / 32
BASE_TIME = float.fromhex("0x1.5b9993d594272p-1")
CORNER_TIME = float.fromhex("0x1.5b9993d594278p-1")
BASE_NEXT = float.fromhex("0x1.cf776fc770344p-1")
W = float.fromhex("0x1.cf776fc77034ap-1")
U = math.ulp(W)


def _vote(own, peer):
    settled = math.fsum((GAIN * own, GAIN * peer - peer))
    return (settled * 2 * 0.75) * 0.5


def _key(own, peer):
    return saved_pressure_cell(own), _vote(own, peer)


def _lifts(view, elapsed):
    cell, vote = view
    return coarse_silent_histories(
        cell=cell,
        pressure_at_vote=vote,
        returned_pressure=(vote * 2 * 0.75) * 0.5,
        gain=GAIN,
        entry_form=ENTRY,
        origin=0.0,
        executed_duration=elapsed,
    )


def test_centered_coarse_views_still_agree(record_property):
    # Closure lets each receiver compute the same policy from its own view.
    todo = [_key(LOW, HIGH)]
    observed = {}
    histories = set()
    while todo:
        view = todo.pop()
        if view in observed:
            continue
        assert len(observed) < 5
        lifts = _lifts(view, BASE_TIME)
        assert lifts
        observed[view] = lifts
        assert len({h.incoming_magnitude for h in lifts}) == 1
        for h in lifts:
            assert BASE_NEXT in h.durations
            histories.add(tuple(sorted((h.own_pre_oz, h.peer_pre_oz))))
            todo.append((saved_pressure_cell(h.peer_pre_oz), h.peer_at_vote))
    assert len(observed) == 5 and len(histories) == 9
    assert len(observed[_key(LOW, HIGH)]) == 3 and len(observed[_key(HIGH, LOW)]) == 6
    all_menus = [set(h.durations) for lifts in observed.values() for h in lifts]
    assert set.intersection(*all_menus) == {BASE_NEXT}
    record_property(
        "views",
        json.dumps(
            [
                {
                    "cell": cell,
                    "pressure_at_vote": vote,
                    "histories": [asdict(h) for h in lifts],
                }
                for (cell, vote), lifts in observed.items()
            ]
        ),
    )


def _independent_menu(a, b):
    # AL uses two separately rounded held rows and RA stores a half blend.
    # Strict inequalities at the bracket ends and monotonicity enclose all
    # exact returns, even before checking the native clock.
    pressures = (_vote(a, b), _vote(b, a))
    assert all(0.4 <= p <= 0.5 for p in pressures)
    rates = tuple(((p * 2 * 0.75) * 0.5) / 2 for p in pressures)
    grid = [W + k * U for k in range(-8, 9)]
    pooled = []
    result = []
    for d in grid:
        left, right = (ENTRY + d * rate for rate in rates)
        pooled.append(0.5 * left + 0.5 * right)
        if pooled[-1] == 2 * ENTRY and Fraction(CORNER_TIME + d) == Fraction(
            CORNER_TIME
        ) + Fraction(d):
            assert max(left, right) < 0.5
            result.append(d)
    assert pooled[0] < 2 * ENTRY < pooled[-1]
    return tuple(result)


def test_ambiguous_receipts_have_incompatible_actions(record_property):
    low, high = LOW - 8 * Q, HIGH - 8 * Q
    low_lifts = _lifts(_key(low, high), CORNER_TIME)
    high_lifts = _lifts(_key(high, low), CORNER_TIME)
    assert (len(low_lifts), len(high_lifts)) == (8, 10)
    assert len({h.incoming_magnitude for h in low_lifts}) == 1
    assert len({h.incoming_magnitude for h in high_lifts}) == 2
    assert set.intersection(*(set(h.durations) for h in low_lifts)) == {W, W + 2 * U}
    assert not set.intersection(*(set(h.durations) for h in high_lifts))
    menus = {-9: (W + 2 * U, W + 4 * U), -8: (W, W + 2 * U), -5: (W,)}
    magnitudes = {}
    for offset, expected in menus.items():
        candidate = LOW + offset * Q
        (row,) = (
            h for h in high_lifts if h.own_pre_oz == high and h.peer_pre_oz == candidate
        )
        assert _key(high, candidate) == _key(high, low)
        assert row.durations == _independent_menu(candidate, high) == expected
        magnitudes[offset] = row.incoming_magnitude
        first_endpoints = []
        for own, peer in ((candidate, high), (high, candidate)):
            vote = _vote(own, peer)
            plan = directed_receipt_pooled_return(
                pre_oz_pressure=own,
                incoming_magnitude=GAIN * peer - peer,
                gain=GAIN,
                returned_pressure=vote,
                entry_form=ENTRY,
                origin=0.0,
            )
            assert own < 0.4 and GAIN * own - own > 0.05
            assert plan.duration == CORNER_TIME and 0.4 <= vote <= 0.5
            first_endpoints.append(ENTRY + CORNER_TIME * (vote / 2))
        assert 0.5 * first_endpoints[0] + 0.5 * first_endpoints[1] == 2 * ENTRY
    assert magnitudes[-9] != magnitudes[-5] and set(menus[-9]).isdisjoint(menus[-5])
    record_property(
        "corner",
        json.dumps(
            {
                "first_duration": CORNER_TIME,
                "low_view": _key(low, high),
                "high_view": _key(high, low),
                "low_lifts": [asdict(h) for h in low_lifts],
                "high_lifts": [asdict(h) for h in high_lifts],
                "witness_menus": menus,
                "witness_magnitudes": magnitudes,
            }
        ),
    )


def test_pressure_cells_intersect_the_open_request_chart_at_its_ends():
    # These cells admit only their in-chart ranks. The chosen silent record is
    # deliberately unrelated to any compatible first dispatch at either edge.
    for pressure in (0.3, math.nextafter(0.4, 0.0)):
        assert _lifts((saved_pressure_cell(pressure), 0.5), BASE_TIME) == ()
    with pytest.raises(ValueError, match="does not intersect"):
        _lifts((float.fromhex("0x1.fffffffffffffp+1023"), 0.5), BASE_TIME)
