"""Controls of the arithmetic model of a ring that loses one relation.

The model executes no engine code. It is tied here to the configured defaults,
which are read as constants, and to the retained joint repair record, which it
replays. The other controls state what the same rules predict on a ring. Those
predictions are prior information for a later evaluation: no operator, batch
or stage runs on a ring here.
"""

import itertools
import math

import pytest

from tests.operators import _ring_loss_executed_model as model
from tests.operators.test_triangle_joint_repair_evidence import _case, _retained
from tnfr.config.defaults_core import CORE_DEFAULTS, SELECTOR_THRESHOLD_DEFAULTS
from tnfr.config.operator_names import U2_DEBT_CAPACITY
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.operators import _coupling_stage_kernel as kernel
from tnfr.operators import grammar_types
from tnfr.operators._resonance_identity import RA_RUNTIME_AMPLIFICATION_TRIGGER
from tnfr.operators.preconditions import _coupling_activity_policy

TOL = 2e-14
EDGE = 1e-6
RHO = 0.1
SIZES = {6: model.alternating(6), 7: model.graded(7)}


def _ring(n, u, **options):
    options.setdefault("forms", SIZES.get(n))
    return model.prepare(n, u, options.pop("rho", RHO), **options)


def _middle(n, rho=RHO):
    lower, upper = model.band(n, rho)
    return 0.5 * (lower + upper)


def _pair_row(run, lost):
    pair = frozenset(lost)
    rows = run["answer"]["report"]
    return next(r for r in rows if frozenset((r["target"], r["candidate"])) == pair)


def test_model_literals_are_the_configured_defaults():
    factors = CORE_DEFAULTS["GLYPH_FACTORS"]
    weights = CORE_DEFAULTS["SI_WEIGHTS"]
    total = math.fsum(weights.values())
    assert (model.ALPHA, model.BETA, model.GAMMA) == pytest.approx(
        tuple(weights[key] / total for key in ("alpha", "beta", "gamma")), abs=2e-16
    )
    cuts = SELECTOR_THRESHOLD_DEFAULTS
    assert (cuts["si_hi"], cuts["si_lo"], cuts["dnfr_hi"]) == (
        model.SI_HI,
        model.SI_LO,
        model.DNFR_HI,
    )
    assert factors["IL_dnfr_factor"] == model.IL_DNFR
    assert factors["RA_epi_diff"] == model.RA_EPI
    assert factors["RA_vf_amplification"] == model.RA_VF
    assert factors["RA_phase_coupling"] == model.RA_PHASE
    assert factors["UM_theta_push"] == model.UM_PUSH
    assert factors["UM_vf_sync"] == model.UM_VF
    assert factors["UM_dnfr_reduction"] == model.UM_DNFR
    assert CORE_DEFAULTS["UM_COMPAT_THRESHOLD"] == model.THRESHOLD
    assert DELTA_PHI_MAX == model.LIMIT
    assert (CORE_DEFAULTS["AL_MAX_LAG"], CORE_DEFAULTS["EN_MAX_LAG"]) == (
        model.AL_MAX_LAG,
        model.EN_MAX_LAG,
    )
    assert CORE_DEFAULTS["GLYPH_HYSTERESIS_WINDOW"] == model.WINDOW
    assert CORE_DEFAULTS["UM_CANDIDATE_COUNT"] == 0
    assert (CORE_DEFAULTS["EPI_MIN"], CORE_DEFAULTS["EPI_MAX"]) == (-1.0, 1.0)
    assert CORE_DEFAULTS["CLIP_MODE"] == "hard"
    assert U2_DEBT_CAPACITY == model.U2_CAPACITY
    assert RA_RUNTIME_AMPLIFICATION_TRIGGER == model.RA_TRIGGER
    assert kernel._EPI_SIMILARITY_EPSILON == model.EPI_EPSILON
    assert _coupling_activity_policy({}) == (model.UM_MIN_EPI, model.UM_MIN_VF)
    codes = grammar_types.FUNCTION_TO_GLYPH
    for names, expected in (
        (grammar_types.GENERATORS, model.GENERATORS),
        (grammar_types.STABILIZERS, model.STABILIZERS),
        (grammar_types.DESTABILIZERS, model.DESTABILIZERS),
    ):
        assert {codes[name].value for name in names} == expected


def test_model_replays_the_retained_joint_repair_record(monkeypatch):
    """Four arms of the triangle: every visit, request, write, score and weight."""
    record, failed = _case(_retained("result.xml"))
    assert not failed
    # The triangle preparation halves pressure under Coherence and forces
    # Emission after two batches. Both values are read from the record.
    entry = record["intact"]["entry"]["nodal"]["state"]["peer"]["pressure"]
    after = record["intact"]["exit"]["nodal"]["state"]["peer"]["pressure"]
    monkeypatch.setattr(model, "IL_DNFR", after / entry)
    monkeypatch.setattr(model, "AL_MAX_LAG", record["intact"]["decisions"][0]["al_max"])
    assert (model.IL_DNFR, model.AL_MAX_LAG) == (0.5, 2)
    statuses = {}
    for name in ("intact", "loss_ab", "loss_bc", "loss_ac"):
        arm = record[name]
        support, nodal = arm["entry_support"], arm["entry"]["nodal"]
        net = model.Net(rule="degree", joint=True)
        for node in support["nodes"]:
            row = nodal["state"][node]
            net.add(
                node,
                row["phase"],
                row["capacity"],
                row["pressure"],
                row["epi"],
                kind=row["kind"],
                hist=row["history"],
                debt=row["debt"],
            )
        net.adj = {node: list(peers) for node, peers in support["neighbors"].items()}
        net.weight = {frozenset((u, v)): w for u, v, w in support["edges"]}
        net.since_al = dict(nodal["waits"]["since_AL"])
        net.since_en = dict(nodal["waits"]["since_EN"])

        result = net.respond()

        response = arm["response"]
        statuses[name] = result["status"]
        assert result["status"] == response["status"]
        assert [list(visit) for visit in result["visits"]] == response["visits"]
        assert result["requests"] == response["requests"]
        for node, row in arm["exit"]["nodal"]["state"].items():
            assert net.epi[node] == pytest.approx(row["epi"], abs=TOL, rel=0)
            assert net.vf[node] == pytest.approx(row["capacity"], abs=TOL, rel=0)
            assert net.dnfr[node] == pytest.approx(row["pressure"], abs=TOL, rel=0)
            assert abs(math.remainder(net.theta[node] - row["phase"], math.tau)) <= TOL
            assert (net.hist[node], net.debt[node], net.kind[node]) == (
                row["history"],
                row["debt"],
                row["kind"],
            )
        waits = arm["exit"]["nodal"]["waits"]
        assert (net.since_al, net.since_en) == (waits["since_AL"], waits["since_EN"])
        exit_support = arm["exit_support"]
        assert net.adj == exit_support["neighbors"]
        recorded = {frozenset((u, v)): w for u, v, w in exit_support["edges"]}
        assert net.weight == pytest.approx(recorded, abs=TOL, rel=0)
        assert net.si == pytest.approx(arm["exit"]["senses"], abs=TOL, rel=0)
        scores = [
            (s["candidate"]["source"], s["candidate"]["target"], s["weight"])
            for s in arm["scores"]
        ]
        assert [(r["target"], r["candidate"]) for r in result["report"]] == [
            score[:2] for score in scores
        ]
        assert [r["score"] for r in result["report"]] == pytest.approx(
            [score[2] for score in scores], abs=TOL, rel=0
        )
    assert statuses == {
        "intact": "no_request",
        "loss_ab": "executed",
        "loss_bc": "executed",
        "loss_ac": "executed",
    }


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("rho", [0.0, 0.1, 0.13])
def test_the_four_conditions_hold_together_inside_the_closed_form_band(n, rho):
    lower, upper = model.band(n, rho)
    assert model.intact_floor(rho) < lower < upper
    lost = (0, n - 1)
    for u in (lower + EDGE, 0.5 * (lower + upper), upper - EDGE):
        flags, run = model.four_conditions(_ring(n, u, rho=rho), lost)
        assert flags == (True, True, True, True)
        row = _pair_row(run, lost)
        assert row["final_gap"] == pytest.approx(model.joint_gap(n), abs=1e-12)
        assert run["index_at_stage"][0] == pytest.approx(
            run["index_at_stage"][n - 1], abs=1e-15, rel=0
        )
        # The cycle keeps one turn and every relation stays inside the limit.
        assert math.fsum(run["gaps"]) == pytest.approx(math.tau, abs=1e-12)
        assert max(run["gaps"]) == pytest.approx(model.joint_gap(n), abs=1e-12)
    # Below: the endpoints' other neighbors answer in the following batch.
    flags, run = model.four_conditions(_ring(n, lower - EDGE, rho=rho), lost)
    assert flags == (True, True, True, False)
    assert run["following"]["visits"][1] == (1, "RA")
    # Above: nobody answers and the relation stays absent.
    flags, run = model.four_conditions(_ring(n, upper + EDGE, rho=rho), lost)
    assert flags == (True, False, False, True)
    assert run["answer"]["status"] == "no_request" and not run["regained"]


def test_relative_pressure_above_the_cut_turns_the_answer_into_transition():
    flags, stop = model.four_conditions(_ring(6, _middle(6), rho=0.134), (0, 5))
    assert flags == (False, False, False, False)
    assert (stop.node, stop.glyph, stop.origin) == (0, "NAV", "selector")


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("phase", [0.0, 1.3, 4.0])
def test_every_relation_is_regained_with_the_maxima_held_outside(n, phase):
    for k in range(n):
        lost = (k, (k + 1) % n)
        net = _ring(n, _middle(n), holder_phase=phase)
        assert model.four_conditions(net, lost)[0] == (True, True, True, True)


def test_the_visit_order_enters_below_the_band_and_not_inside_it():
    inside = _ring(6, _middle(6))
    inside.respond()
    inside.cut(0, 5)
    below = _ring(6, model.intact_floor(RHO) - 0.02)
    below.cut(0, 5)
    states = {"inside": set(), "below": set()}
    for order in itertools.permutations(inside.order):
        for name, start in (("inside", inside), ("below", below)):
            net = start.copy()
            assert net.respond(list(order))["status"] == "executed"
            states[name].add(net.state())
    assert len(states["inside"]) == 1
    assert len(states["below"]) > 1


def test_an_outside_holder_links_unless_its_form_excludes_it():
    linked = {0.3: [], -0.3: [], 0.0: []}
    best = dict.fromkeys(linked, 0.0)
    for form in linked:
        for degrees in range(0, 360, 15):
            net = _ring(6, _middle(6), holder_form=form)
            net.theta[model.HOLDER] = math.radians(degrees)
            # A zero form needs a history, or Coherence fails the U1a check.
            net.hist[model.HOLDER] = ["IL"]
            run = model.protocol(net, (0, 5))
            for row in run["answer"]["report"]:
                if row["candidate"] == model.HOLDER:
                    best[form] = max(best[form], row["score"])
            if any(model.HOLDER in pair for pair in run["answer"]["edges"]):
                linked[form].append(degrees)
    assert linked[0.3] and not linked[-0.3] and not linked[0.0]
    # Opposite or zero form: the form term vanishes and the index term is low.
    assert max(best[-0.3], best[0.0]) < 0.65 < model.THRESHOLD < best[0.3]


@pytest.mark.parametrize("n", SIZES)
def test_a_member_holding_both_maxima_does_not_regain_its_own_relations(n):
    for k in range(n):
        lost = (k, (k + 1) % n)
        net = _ring(n, _middle(n), outside=False, capacity_holder=0, pressure_holder=0)
        run = model.protocol(net, lost)
        assert all(glyph == "IL" for _, glyph in run["intact"]["visits"])
        assert all(glyph == "IL" for _, glyph in run["following"]["visits"])
        if 0 in lost:
            (requester,) = run["answer"]["requests"]
            assert requester != 0 and not run["regained"]
            row = _pair_row(run, lost)
            gap = (
                math.tau
                / n
                * (1 + model.RA_PHASE + 0.5 * model.UM_PUSH * (1 - model.RA_PHASE))
            )
            assert row["final_gap"] == pytest.approx(gap, abs=1e-12)
            assert row["final_gap"] < model.LIMIT and row["score"] < model.THRESHOLD
        else:
            assert sorted(run["answer"]["requests"]) == sorted(lost)
            assert run["regained"] and run["only_lost_pair"]


def test_a_member_holding_only_the_pressure_maximum_chooses_transition():
    cut = (model.SI_HI - model.BETA) / model.ALPHA
    assert cut == pytest.approx(0.417702, abs=1e-6)
    # Seven members: the whole band lies below that cut at this pressure.
    assert model.band(7, RHO)[1] < cut < model.band(6, RHO)[1]
    for n in SIZES:
        net = _ring(n, min(_middle(n), cut - 0.01), pressure_holder=0)
        with pytest.raises(model.Outside) as stop:
            net.respond()
        assert (stop.value.node, stop.value.glyph) == (0, "NAV")
    # Six members above the cut: silent while intact, Transition at a loss
    # of its own relation and after a stage that moves its phase.
    for lost, silent in (((0, 1), False), ((1, 2), False), ((2, 3), True)):
        net = _ring(6, cut + 0.006, pressure_holder=0)
        flags, outcome = model.four_conditions(net, lost)
        assert flags[0] is silent or isinstance(outcome, model.Outside)
        assert (flags == (True, True, True, True)) is silent


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (dict(kinds=["a", "b"] * 3), "identity: kind would become"),
        (dict(forms=[0.3, 0.3, 0.3, 0.3, -2.0, 0.3]), "identity: form sign would flip"),
        (dict(forms=model.alternating(6, mean=0.04)), "form below the floor"),
        (dict(forms=[0.0] * 6), "U1a"),
    ],
)
def test_gates_that_stop_the_answer(options, reason):
    net = model.prepare(6, _middle(6), RHO, **options)
    with pytest.raises(model.Rejected, match=reason):
        model.protocol(net, (0, 5))


def test_labels_and_equal_forms_that_do_not_stop_it():
    shared = _ring(6, _middle(6), kinds=["form"] * 6)
    assert model.four_conditions(shared, (0, 5))[0] == (True, True, True, True)
    assert set(shared.kind.values()) == {"form", ""}
    unlabeled = _ring(6, _middle(6))
    assert model.four_conditions(unlabeled, (0, 5))[0] == (True, True, True, True)
    assert [unlabeled.kind[k] for k in range(6)] == ["RA", "", "", "", "", "RA"]
    equal = _ring(6, _middle(6), forms=[0.3] * 6)
    run = model.protocol(equal, (0, 5))
    assert run["answer"]["visits"][0] == (0, "RA")
    assert run["answer"]["status"] == "no_request" and not run["regained"]
    # Equality does not withhold a request reliably: in binary64 the blend of
    # two equal forms can differ from them in the last place.
    third = 1.0 / 3.0
    assert (1.0 - model.RA_EPI) * third + model.RA_EPI * third != third
    rounded = model.protocol(_ring(6, _middle(6), forms=[third] * 6), (0, 5))
    assert rounded["answer"]["requests"] == [0, 5] and rounded["regained"]


def test_default_lag_limits_leave_the_selector_three_batches():
    net = _ring(6, _middle(6))
    for _ in range(3):
        assert all(glyph == "IL" for _, glyph in net.respond()["visits"])
    with pytest.raises(model.Outside) as stop:
        net.respond()
    assert (stop.value.glyph, stop.value.origin) == ("EN", "lag")


def test_one_request_also_regains_the_pair_for_six_and_seven_members():
    for n, regained in ((5, False), (6, True), (7, True)):
        forms = [0.3] * n
        forms[1] = 0.31  # member 0 differs from its remaining neighbor only
        for joint in (True, False):
            net = model.prepare(n, _middle(n), RHO, forms=forms, joint=joint)
            run = model.protocol(net, (0, n - 1))
            assert run["answer"]["requests"] == [0]
            assert run["regained"] is regained
            row = _pair_row(run, (0, n - 1))
            assert row["final_gap"] == pytest.approx(model.single_gap(n), abs=1e-12)
            assert (row["final_gap"] <= model.LIMIT) is regained
    assert model.allowance(model.single_gap(6)) == pytest.approx(0.118962, abs=1e-6)
    assert model.allowance(model.joint_gap(6)) == pytest.approx(0.044883, abs=1e-6)
    assert model.allowance(model.joint_gap(7)) == pytest.approx(0.176444, abs=1e-6)


def test_five_members_execute_the_stage_and_leave_the_pair_absent():
    assert model.single_gap(5) > model.LIMIT and model.joint_gap(5) > model.LIMIT
    net = model.prepare(5, _middle(5), RHO, forms=model.graded(5))
    flags, run = model.four_conditions(net, (0, 4))
    assert flags[:3] == (True, True, False)
    assert run["answer"]["status"] == "executed" and not run["answer"]["edges"]
    row = _pair_row(run, (0, 4))
    assert row["snapshot_gap"] <= model.LIMIT < row["final_gap"]


def test_request_rules_differ_only_outside_the_band():
    below = model.intact_floor(RHO) - 0.02
    free = _ring(6, below, rule="any", joint=False).respond()
    assert free["status"] == "ambiguous_requests" and free["requests"] == list(range(6))
    assert all(glyph == "RA" for _, glyph in free["visits"][:6])
    assert _ring(6, below, rule="degree", joint=False).respond()["requests"] == []
    for rule in ("any", "degree"):
        net = _ring(6, _middle(6), rule=rule)
        assert model.four_conditions(net, (0, 5))[0] == (True, True, True, True)


def test_a_second_loss_of_the_same_relation():
    def second(n, u):
        net = _ring(n, u)
        assert model.protocol(net, (0, n - 1))["regained"]
        # A fresh lag window: the selector decides the batch of this loss.
        net.since_al = dict.fromkeys(net.order, 0)
        net.since_en = dict.fromkeys(net.order, 0)
        net.cut(0, n - 1)
        return net.respond(), net

    answer, _ = second(6, 0.38)
    row = next(r for r in answer["report"] if (r["target"], r["candidate"]) == (0, 5))
    assert answer["requests"] == [0, 5] and not answer["edges"]
    assert row["snapshot_gap"] == pytest.approx(1.5630, abs=5e-5)
    assert row["final_gap"] == pytest.approx(1.7254, abs=5e-5)
    assert row["snapshot_gap"] < model.LIMIT < row["final_gap"]
    assert second(6, 0.40)[0]["status"] == "no_request"
    answer, net = second(7, 0.38)
    assert frozenset((0, 6)) in answer["edges"]
    assert max(net.gaps(list(range(7)))) == pytest.approx(1.4790, abs=5e-5)
    assert second(7, 0.39)[0]["status"] == "no_request"


def test_eight_members_admit_chords():
    net = model.prepare(8, _middle(8), RHO)
    run = model.protocol(net, (0, 7))
    assert run["regained"] and not run["only_lost_pair"]
    assert set(run["answer"]["edges"]) == {
        frozenset(pair) for pair in ((0, 7), (0, 2), (5, 7))
    }
