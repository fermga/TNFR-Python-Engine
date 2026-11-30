"""Read the two detached UM proposals independently of the engine and producer."""

import json
import math
from hashlib import sha256
from xml.etree import ElementTree

import pytest

from tests.operators.test_acquired_triangle_evidence import (
    EVIDENCE,
    A,
    B,
    C,
    _authenticated,
    _separation,
)

DIRECTIONAL = EVIDENCE.parent / "acquired-triangle-direction-admission-20261130"
RESULT_SHA = "a0a14983e40b8aff874b7f228808b49f2a34a1d38be801fee1e8884619396034"
TOL = 2e-13


def _properties(xml):
    (case,) = ElementTree.fromstring(xml).findall(".//testcase")
    assert all(case.find(tag) is None for tag in ("error", "failure", "skipped"))
    rows = case.findall("./properties/property")
    props = {p.attrib["name"]: json.loads(p.attrib["value"]) for p in rows}
    assert len(props) == len(rows)
    return props


def _mean_phase(phases):
    return math.atan2(
        math.fsum(map(math.sin, phases)), math.fsum(map(math.cos, phases))
    )


def _senses(state, neighbors):
    capacity_max = max(s["capacity"] for s in state.values())
    pressure_max = max(abs(s["pressure"]) for s in state.values())
    push = 1 / (math.pi + 1)
    alpha, beta, gamma = math.pi * push, math.pi * push**2, push**2
    result = {}
    for node, s in state.items():
        mean = _mean_phase([state[n]["phase"] for n in neighbors[node]])
        alignment = 1 - _separation(s["phase"], mean) / math.pi
        result[node] = (
            alpha * s["capacity"] / capacity_max
            + beta * alignment
            + gamma * (1 - abs(s["pressure"]) / pressure_max)
        )
    return result


def test_retained_directional_eligibility():
    origin = _properties(_authenticated("result.xml"))["loss_ac"]
    path = DIRECTIONAL / "result.xml"
    if not path.is_file():
        pytest.skip("Local directional proposal evidence is unavailable")
    data = path.read_bytes()
    assert sha256(data).hexdigest() == RESULT_SHA
    report = _properties(data)
    assert origin["response"]["requests"] == [A, C]
    assert (
        origin["response"]["status"] == "ambiguous_requests" and not origin["um_calls"]
    )
    cut = origin["native_cuts"][-1]
    assert cut["cut"] == "post_dispatch" and cut["node"] == C
    assert (
        cut["state"] == origin["exit"]["nodal"]
        and cut["support"] == origin["exit_support"]
    )
    assert report["cut_matches_exit"] is True
    state = cut["state"]["state"]
    neighbors = cut["support"]["neighbors"]
    assert neighbors[A] == neighbors[C] == [B] and set(neighbors[B]) == {A, C}
    phases = {n: s["phase"] for n, s in state.items()}
    senses = _senses(state, neighbors)
    push = 1 / (1 + math.pi)
    limit = math.pi / 2
    threshold = math.pi / (1 + math.pi)
    x, y = state[A]["epi"], state[C]["epi"]
    form_similarity = 1 - abs(x - y) / (abs(x) + abs(y) + 1e-9)
    sense_similarity = 1 - abs(senses[A] - senses[C])
    weights, gaps, eligible = [], [], []
    for key, source, target in (("a_to_c", A, C), ("c_to_a", C, A)):
        row = report[key]
        assert (row["source"], row["target"]) == (source, target)
        assert row["phases_before"] == phases
        assert row["senses"] == pytest.approx(senses, abs=TOL, rel=0)
        assert abs(state[source]["epi"]) >= 0.05 and state[source]["capacity"] >= 0.01
        assert state[source]["history"][-1] == "RA" and state[source]["debt"] == 0
        (grammar,) = row["grammar"]
        assert (
            grammar["allowed"]
            and grammar["selected"] == "UM"
            and not grammar["violations"]
        )
        (local,) = row["proposal"]["target_proposals"]
        assert (
            local["compatible_neighbors"] == [B] and local["potential_partner"] is None
        )
        assert _separation(phases[source], phases[B]) <= limit
        assert _separation(phases[source], phases[target]) <= limit
        assert row["phase_limit"] == local["effective_phase_limit"] == limit
        assert row["threshold"] == local["compatibility_threshold"] == threshold
        assert row["flags"]["bidirectional"] and row["factors"]["UM_theta_push"] == push
        consensus = _mean_phase([phases[source], phases[B]])
        proposed = phases.copy()
        for n in (source, B):
            proposed[n] = (
                phases[n] + push * math.remainder(consensus - phases[n], math.tau)
            ) % math.tau
        assert row["phases_after"] == pytest.approx(proposed, abs=TOL, rel=0)
        gap = _separation(proposed[source], proposed[target])
        assert row["separation_after"] == pytest.approx(gap, abs=TOL, rel=0)
        assert gap <= limit
        (score,) = row["scores"]
        (candidate,) = local["link_candidates"]
        assert score["candidate"] == candidate and (
            candidate["source"],
            candidate["target"],
        ) == (source, target)
        assert (candidate["epi_source"], candidate["epi_target"]) == (
            state[source]["epi"],
            state[target]["epi"],
        )
        assert (candidate["si_source"], candidate["si_target"]) == pytest.approx(
            (senses[source], senses[target]), abs=TOL, rel=0
        )
        weight = 0.5 * (1 - gap / math.pi) + 0.25 * (form_similarity + sense_similarity)
        assert score["weight"] == pytest.approx(weight, abs=TOL, rel=0)
        assert row["score_margin"] == pytest.approx(weight - threshold, abs=TOL, rel=0)
        assert (
            row["eligible"] is (weight >= threshold)
            and row["outcome"] == "edge_proposed"
        )
        (edge,) = row["proposal"]["edges"]
        assert {edge["left"], edge["right"]} == {A, C} and edge["weight"] == score[
            "weight"
        ]
        weights.append(score["weight"])
        gaps.append(gap)
        if row["eligible"]:
            eligible.append(source)
    assert report["eligible_sources"] == eligible == [A, C]
    assert weights[0] - weights[1] == pytest.approx(
        (gaps[1] - gaps[0]) / math.tau, abs=TOL, rel=0
    )
