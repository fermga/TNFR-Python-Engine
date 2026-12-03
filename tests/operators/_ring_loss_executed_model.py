"""Arithmetic model of the leaf-response law on a ring that loses a relation.

Plain arithmetic on declared values, with no engine, producer or file access.
The rules restate a reading of the executed path: the index refresh, the lag
counters, the default selector's base choice, strict grammar, native Coherence
(IL) and Resonance (RA), the request rule, and one Coupling (UM) stage with its
preconditions, merge and link score. Defaults are written as literals; the
controls compare them with the configured ones and replay a retained record.

Scope: default thresholds, weights, factors, limits and flags, an undirected
simple support and hard clipping of the form on [-1, 1]. An operator other
than Coherence, Resonance or Coupling is reported and not executed.
"""

import math
from statistics import fmean

PI, TAU = math.pi, math.tau
ALPHA = PI / (PI + 1.0)
BETA = PI / (PI + 1.0) ** 2
GAMMA = 1.0 / (PI + 1.0) ** 2
SI_HI, SI_LO, DNFR_HI = 0.5, 0.25, 0.133
RA_PHASE = 1.0 / (4.0 * PI)
RA_EPI = 1.0 / (2.0 * PI)
RA_VF = 1.0 / (8.0 * PI)
RA_TRIGGER = 1e-9
UM_PUSH = 1.0 / (PI + 1.0)
UM_VF = 1.0 / (4.0 * PI)
UM_DNFR = 1.0 / (2.0 * PI)
IL_DNFR = PI / (PI + 1.0)
LIMIT = PI / 2.0
THRESHOLD = PI / (PI + 1.0)
EPI_EPSILON = 1e-9
AL_MAX_LAG, EN_MAX_LAG = 5, 3
U2_CAPACITY = 2
UM_MIN_EPI, UM_MIN_VF = 0.05, 0.01
WINDOW = 7
GENERATORS = frozenset({"AL", "NAV", "REMESH"})
STABILIZERS = frozenset({"IL", "THOL"})
DESTABILIZERS = frozenset({"OZ", "ZHIR", "VAL"})
HOLDER = "holder"


class Rejected(Exception):
    """The path raises: grammar, hard phase gate, identity or precondition."""

    def __init__(self, stage, node, reason):
        super().__init__(f"{stage} at {node!r}: {reason}")
        self.stage, self.node, self.reason = stage, node, reason


class Outside(Exception):
    """A requested operator that this model reports and does not execute."""

    def __init__(self, node, glyph, origin):
        super().__init__(f"{glyph} at {node!r} ({origin})")
        self.node, self.glyph, self.origin = node, glyph, origin


def wrap(angle):
    """Signed shortest difference in [-pi, pi)."""
    return (angle + PI) % TAU - PI


def mean_direction(phases):
    """Direction of the unweighted resultant, or None when it vanishes."""
    cosine = math.fsum(map(math.cos, phases))
    sine = math.fsum(map(math.sin, phases))
    if cosine == 0.0 and sine == 0.0:
        return None
    return math.atan2(sine, cosine)


class Net:
    """Nodal state, support and bookkeeping that the law reads and writes.

    ``rule`` is ``"degree"`` for the retained degree-one request rule and
    ``"any"`` for the same rule without that condition. ``joint`` selects one
    stage on all requesters instead of abstention on several requests.
    """

    def __init__(self, *, rule="any", joint=True):
        self.rule, self.joint = rule, joint
        # Declared overrides: the nodes that can request under ``"any"`` and
        # the (Emission, Reception) lag limits. ``None`` keeps the defaults.
        self.monitored, self.lag_limits = None, None
        self.order, self.adj, self.weight = [], {}, {}
        self.theta, self.vf, self.dnfr, self.epi = {}, {}, {}, {}
        self.kind, self.hist, self.debt = {}, {}, {}
        self.since_al, self.since_en = {}, {}
        self.si, self.base = {}, {}

    def add(self, node, theta, vf, dnfr, epi, kind="", hist=(), debt=0):
        self.order.append(node)
        self.adj[node] = []
        self.theta[node] = theta % TAU
        self.vf[node], self.dnfr[node], self.epi[node] = vf, dnfr, epi
        self.kind[node], self.hist[node], self.debt[node] = kind, list(hist), debt
        self.since_al[node] = self.since_en[node] = 0

    def link(self, left, right, weight=1.0):
        self.adj[left].append(right)
        self.adj[right].append(left)
        self.weight[frozenset((left, right))] = weight

    def cut(self, left, right):
        self.adj[left].remove(right)
        self.adj[right].remove(left)
        del self.weight[frozenset((left, right))]

    def copy(self):
        other = Net(rule=self.rule, joint=self.joint)
        other.monitored, other.lag_limits = self.monitored, self.lag_limits
        other.order = list(self.order)
        other.adj = {node: list(peers) for node, peers in self.adj.items()}
        other.hist = {node: list(codes) for node, codes in self.hist.items()}
        other.weight = dict(self.weight)
        for name in ("theta", "vf", "dnfr", "epi", "kind", "debt", "si"):
            setattr(other, name, dict(getattr(self, name)))
        other.since_al, other.since_en = dict(self.since_al), dict(self.since_en)
        return other

    def state(self):
        """Nodal state and support, without the order of the visits."""
        rows = sorted(
            (
                repr(n),
                self.theta[n],
                self.vf[n],
                self.dnfr[n],
                self.epi[n],
                self.kind[n],
            )
            for n in self.order
        )
        edges = sorted(
            (tuple(sorted(map(repr, pair))), weight)
            for pair, weight in self.weight.items()
        )
        return tuple(rows), tuple(edges)

    # Observations --------------------------------------------------------
    def maxima(self):
        capacity = max(abs(value) for value in self.vf.values()) or 1.0
        pressure = max(abs(value) for value in self.dnfr.values()) or 1.0
        return capacity, pressure

    def dispersion(self, node):
        peers = self.adj[node]
        mean = mean_direction([self.theta[peer] for peer in peers]) if peers else None
        return 0.0 if mean is None else abs(wrap(self.theta[node] - mean)) / PI

    def sense(self):
        capacity, pressure = self.maxima()
        return {
            node: min(
                1.0,
                max(
                    0.0,
                    ALPHA * min(1.0, abs(self.vf[node]) / capacity)
                    + BETA * (1.0 - self.dispersion(node))
                    + GAMMA * (1.0 - min(1.0, abs(self.dnfr[node]) / pressure)),
                ),
            )
            for node in self.order
        }

    def choices(self, index):
        _, pressure = self.maxima()
        out = {}
        for node in self.order:
            relative = abs(self.dnfr[node]) / pressure
            if index[node] >= SI_HI:
                out[node] = "IL"
            elif index[node] <= SI_LO:
                out[node] = "OZ" if relative > DNFR_HI else "ZHIR"
            else:
                out[node] = "NAV" if relative > DNFR_HI else "RA"
        return out

    def compatible(self, node, phases=None):
        phases = self.theta if phases is None else phases
        return [
            peer
            for peer in self.adj[node]
            if abs(wrap(phases[node] - phases[peer])) <= LIMIT
        ]

    # Strict grammar and bookkeeping --------------------------------------
    def grammar(self, node, code, stage):
        if not self.hist[node] and self.epi[node] == 0.0 and code not in GENERATORS:
            raise Rejected(stage, node, f"U1a: {code} on zero form, empty history")
        before = self.debt[node]
        if code in DESTABILIZERS:
            after = before + 1
        else:
            after = max(0, before - 1) if code in STABILIZERS else before
        if after > U2_CAPACITY and after >= before:
            raise Rejected(stage, node, f"U2: debt {before} -> {after}")
        if code in ("UM", "RA") and self.adj[node] and not self.compatible(node):
            raise Rejected(stage, node, "U3: no compatible neighbor")

    def record(self, node, code):
        self.hist[node] = (self.hist[node] + [code])[-WINDOW:]
        if code in DESTABILIZERS:
            self.debt[node] += 1
        elif code in STABILIZERS:
            self.debt[node] = max(0, self.debt[node] - 1)

    # Native glyphs -------------------------------------------------------
    def coherence(self, node):
        self.dnfr[node] = self.dnfr[node] * IL_DNFR

    def resonance(self, node):
        peers = self.compatible(node)
        if not peers:
            raise Rejected("dispatch", node, "hard U3 gate: no compatible neighbor")
        before = self.epi[node]
        mean = fmean(self.epi[peer] for peer in peers)
        proposed = max(-1.0, min(1.0, (1.0 - RA_EPI) * before + RA_EPI * mean))
        label, largest = "", 0.0
        for peer in peers:
            if abs(self.epi[peer]) > largest:
                largest, label = abs(self.epi[peer]), self.kind[peer]
        dominant = label or "RA"
        kind = (dominant if largest > abs(proposed) else self.kind[node]) or "RA"
        if before * proposed < 0.0:
            raise Rejected("dispatch", node, "identity: form sign would flip")
        if self.kind[node] and kind != self.kind[node]:
            raise Rejected("dispatch", node, f"identity: kind would become {kind!r}")
        direction = mean_direction([self.theta[peer] for peer in peers])
        theta = self.theta[node]
        if direction is not None:
            theta = (theta + RA_PHASE * wrap(direction - theta)) % TAU
        self.epi[node], self.kind[node], self.theta[node] = proposed, kind, theta
        if abs(mean) > RA_TRIGGER:
            self.vf[node] = self.vf[node] * (1.0 + RA_VF)
        return self.epi[node] != before

    # One native batch ----------------------------------------------------
    def batch(self, order=None):
        self.si = self.sense()
        self.selection_index = dict(self.si)
        al_max, en_max = self.lag_limits or (AL_MAX_LAG, EN_MAX_LAG)
        forced = {}
        for node in self.order:
            self.since_al[node] += 1
            self.since_en[node] += 1
            if self.since_al[node] > al_max:
                forced[node] = "AL"
            elif self.since_en[node] > en_max:
                forced[node] = "EN"
        decided = self.base = self.choices(self.si)
        if self.rule == "any":
            changes = dict.fromkeys(self.monitored or self.order, False)
        else:
            leaves = (node for node in self.order if len(self.adj[node]) == 1)
            changes = dict.fromkeys(leaves, False)
        visits = []
        for node in order or self.order:
            glyph = forced.get(node, decided[node])
            if glyph not in ("IL", "RA"):
                raise Outside(node, glyph, "lag" if node in forced else "selector")
            self.grammar(node, glyph, "batch grammar")
            if glyph == "IL":
                self.coherence(node)
            elif self.resonance(node) and node in changes:
                changes[node] = True
            self.record(node, glyph)
            visits.append((node, glyph))
        return visits, [node for node in self.order if changes.get(node)]

    # One Coupling stage on the requesters --------------------------------
    def stage(self, targets):
        self.si = self.sense()
        before = dict(self.theta)
        self.stage_index, self.stage_phases = dict(self.si), dict(before)
        if len(self.order) <= 1:
            raise Rejected("stage precondition", None, "no other node")
        for node in targets:
            if abs(self.epi[node]) < UM_MIN_EPI:
                raise Rejected("stage precondition", node, "form below the floor")
            if self.vf[node] < UM_MIN_VF:
                raise Rejected("stage precondition", node, "capacity below the floor")
            if not self.compatible(node):
                raise Rejected("stage precondition", node, "U3: no neighbor")
            self.grammar(node, "UM", "stage grammar")
        moves, plans = {}, []
        for node in targets:
            peers = self.compatible(node, before)
            consensus = math.atan2(
                math.fsum(math.sin(before[m]) for m in (node, *peers)),
                math.fsum(math.cos(before[m]) for m in (node, *peers)),
            )
            for member in (node, *peers):
                pushed = (
                    before[member] + UM_PUSH * wrap(consensus - before[member])
                ) % TAU
                moves.setdefault(member, []).append(wrap(pushed - before[member]))
            candidates = [
                other
                for other in self.order
                if other != node
                and other not in self.adj[node]
                and abs(wrap(before[node] - before[other])) <= LIMIT
            ]
            plans.append((node, peers, candidates))
        final = dict(before)
        for member, steps in moves.items():
            final[member] = (before[member] + math.fsum(steps) / len(steps)) % TAU
        for node, peers, _ in plans:
            if any(abs(wrap(final[node] - final[peer])) > LIMIT for peer in peers):
                raise Rejected("stage", node, "merged phase violates the U3 gate")
        capacity, pressure, edges, report = {}, {}, {}, []
        for node, peers, candidates in plans:
            capacity[node] = self.vf[node]
            if any(self.vf[peer] != self.vf[node] for peer in peers):
                mean = math.fsum(self.vf[peer] for peer in peers) / len(peers)
                capacity[node] = self.vf[node] + UM_VF * (mean - self.vf[node])
            alignment = math.fsum(
                1.0 - abs(wrap(final[peer] - final[node])) / PI for peer in peers
            ) / len(peers)
            pressure[node] = self.dnfr[node] * (1.0 - UM_DNFR * alignment)
            for other in candidates:
                gap = abs(wrap(final[node] - final[other]))
                score = self.link_score(node, other, gap)
                linked = gap <= LIMIT and score >= THRESHOLD
                report.append(
                    dict(
                        target=node,
                        candidate=other,
                        snapshot_gap=abs(wrap(before[node] - before[other])),
                        final_gap=gap,
                        score=score,
                        linked=linked,
                    )
                )
                if linked:
                    pair = frozenset((node, other))
                    edges[pair] = max(edges.get(pair, 0.0), score)
        self.theta = final
        self.vf.update(capacity)
        self.dnfr.update(pressure)
        # New relations enter the support in the order of the nodes.
        rank = {node: position for position, node in enumerate(self.order)}
        for pair in sorted(edges, key=lambda pair: sorted(map(rank.get, pair))):
            self.link(*sorted(pair, key=rank.get), edges[pair])
        for node in targets:
            self.record(node, "UM")
        return report, edges

    def link_score(self, node, other, gap):
        scale = max(abs(self.epi[node]), abs(self.epi[other]), EPI_EPSILON)
        distance = abs(self.epi[node] / scale - self.epi[other] / scale)
        normalizer = (
            abs(self.epi[node]) / scale
            + abs(self.epi[other]) / scale
            + EPI_EPSILON / scale
        )
        return (
            0.5 * (1.0 - gap / PI)
            + 0.25 * (1.0 - distance / normalizer)
            + 0.25 * (1.0 - abs(self.si[node] - self.si[other]))
        )

    # The response law ----------------------------------------------------
    def respond(self, order=None):
        visits, requests = self.batch(order)
        out = dict(visits=visits, requests=requests, report=[], edges={})
        out["index"] = self.selection_index
        if not requests:
            return out | {"status": "no_request"}
        if len(requests) > 1 and not self.joint:
            return out | {"status": "ambiguous_requests"}
        out["report"], out["edges"] = self.stage(requests)
        return out | {"status": "executed"}

    def gaps(self, cycle):
        pairs = zip(cycle, cycle[1:] + cycle[:1])
        return [abs(wrap(self.theta[b] - self.theta[a])) for a, b in pairs]


def alternating(n, mean=0.3, contrast=0.02):
    """Forms that differ between neighbors by a relative ``2 * contrast``."""
    return [mean * (1.0 + contrast * (-1) ** k) for k in range(n)]


def graded(n, mean=0.3, amplitude=0.012, shift=0.3):
    """Forms with a gentle cosine variation, for rings of odd size."""
    return [mean + amplitude * math.cos(TAU * k / n + shift) for k in range(n)]


def prepare(
    n,
    u,
    rho,
    *,
    forms=None,
    kinds=None,
    outside=True,
    holder_form=-0.3,
    holder_phase=0.0,
    capacity_holder=None,
    pressure_holder=None,
    rule="any",
    joint=True,
):
    """Ring of ``n`` members with unit winding, against maxima of one.

    Members share relative capacity ``u`` and relative stored pressure ``rho``.
    ``outside`` adds one isolated node. It holds each maximum that no member
    is named to hold through ``capacity_holder`` or ``pressure_holder``.
    """
    net = Net(rule=rule, joint=joint)
    forms = alternating(n) if forms is None else forms
    for k in range(n):
        kind = "" if kinds is None else kinds[k]
        net.add(k, TAU * k / n, u, rho, forms[k], kind=kind)
    for k in range(n):
        net.link(k, (k + 1) % n)
    if capacity_holder is not None:
        net.vf[capacity_holder] = 1.0
    if pressure_holder is not None:
        net.dnfr[pressure_holder] = 1.0
    if outside:
        capacity = 1.0 if capacity_holder is None else u
        pressure = 1.0 if pressure_holder is None else rho
        net.add(HOLDER, holder_phase, capacity, pressure, holder_form)
    return net


def protocol(net, lost):
    """Intact batch, loss of ``lost``, answer with its stage, next batch."""
    members = [node for node in net.order if node != HOLDER]
    intact = net.respond()
    net.cut(*lost)
    answer = net.respond()
    at_stage = dict(net.si)
    regained = frozenset(lost) in net.weight
    following = net.respond()
    return dict(
        intact=intact,
        answer=answer,
        following=following,
        index_at_stage=at_stage,
        regained=regained,
        only_lost_pair=set(answer["edges"]) == {frozenset(lost)},
        gaps=net.gaps(members) if regained else None,
    )


def four_conditions(net, lost):
    """(a) silence, (b) both endpoints answer, (c) only that pair, (d) silence."""
    try:
        run = protocol(net, lost)
    except (Outside, Rejected) as stop:
        return (False, False, False, False), stop
    intact, answer, following = run["intact"], run["answer"], run["following"]
    expected = [(n, "RA" if n in lost else "IL") for n in net.order]
    return (
        all(glyph == "IL" for _, glyph in intact["visits"]) and not intact["requests"],
        answer["visits"] == expected and sorted(answer["requests"]) == sorted(lost),
        answer["status"] == "executed" and run["only_lost_pair"],
        all(glyph == "IL" for _, glyph in following["visits"])
        and not following["requests"],
    ), run


# Closed forms of the derivation ------------------------------------------
def intact_floor(rho):
    """Relative capacity at which an aligned member reaches the Coherence cut."""
    return (SI_HI - BETA - GAMMA * (1.0 - rho)) / ALPHA


def band(n, rho):
    """Relative capacities for which the four conditions hold together.

    Closed form for six and seven members with the maxima held outside the
    ring. The lower edge is the Coherence cut of an endpoint's other neighbor
    in the batch after the stage.
    """
    retained = 1.0 - (1.0 - RA_PHASE) * (1.0 - 1.5 * UM_PUSH)
    unit = 1.0 / (n * (PI + 1.0))
    return intact_floor(rho) + retained * unit, intact_floor(rho) + 2.0 * unit


def joint_gap(n):
    """Separation of the pair after both endpoints requested."""
    return TAU / n * (1.0 + 2.0 * RA_PHASE + UM_PUSH * (1.0 - RA_PHASE))


def single_gap(n):
    """Separation of the pair after only one endpoint requested."""
    return TAU / n * (1.0 + 2.0 * RA_PHASE + 0.5 * UM_PUSH * (1.0 - RA_PHASE))


def allowance(gap):
    """Combined form and index difference that a final gap leaves to a link."""
    return 4.0 * (0.5 * (1.0 - gap / PI) + 0.5 - THRESHOLD)
