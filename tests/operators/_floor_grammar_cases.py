"""The words of the research law, in the engine, against their exact reading.

``run_floor_resonance`` with ``words`` executes the registered Coherence and
Dissonance as context, and puts the Mutation and the Self-organization of
its contracts to the live grammar. A *case* runs it and sets every decision
of the grammar, and the words of every unit, against the independent
reading of :mod:`tests.operators._floor_grammar_words` on the exact model.

A *formation* starts twelve units of the grid with no relation. A *settled*
case takes the state at which the grid opened its stretch, runs the law on
its units, remeshes them with a Recursivity of depth two and runs the law
on the domains. The registered word rule U5 then reads the first
operations of every domain.

``python -m tests.operators._floor_grammar_cases --out cases.jsonl`` runs the
declared cases once. With ``--gated`` it runs instead the two declared
formations of the law in which the grammar decides, against the gated
exact model of :mod:`tests.operators._floor_gated_words`.
"""

import argparse
import json
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_remesh as cases
from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_gated_words as gate
from tests.operators import _floor_grammar_words as grammar
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tests.operators._floor_pressure_sweep import start
from tests.operators._floor_resonant_relation_sweep import rates_of
from tnfr.operators.coherence import Coherence
from tnfr.operators.dissonance import Dissonance
from tnfr.operators.emission import Emission
from tnfr.operators.grammar_core import GrammarValidator
from tnfr.operators.mutation import Mutation
from tnfr.operators.recursivity import Recursivity
from tnfr.operators.self_organization import SelfOrganization
from tnfr.research.floor_domains import remesh_floor_domains
from tnfr.research.floor_resonance import run_floor_resonance

GATE = grammar.GATE
# Time of a formation in the engine: thirty periods of a unit of rate one.
FORMATION = 30.0
# The declared formations: the starts of the settled cases A and C.
FORMATIONS = (cases.CASES[0], cases.CASES[2])
# Media of twelve units that are not complete, for the declared cases.
SPARSE = {
    "ring12": lambda: nx.cycle_graph(12),
    "regular12": lambda: nx.random_regular_graph(3, 12, seed=5),
}
SAME = 1e-6
# The registered operators that the words of the law name, by glyph code.
OPERATORS = {
    str(operator.glyph.value): operator
    for operator in (Emission, Coherence, Dissonance, Mutation, SelfOrganization)
}


def law(
    graph,
    medium,
    full,
    share,
    floor,
    horizon,
    memory=None,
    words=True,
    gated=False,
    rest=False,
):
    """The research law with the memory, its gate, the write and its words."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_resonance(
            graph,
            medium=medium,
            full=full,
            share=share,
            floor=floor,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            stage=True,
            gate=GATE,
            rhythm=True,
            memory=memory,
            words=words,
            gated=gated,
            rest=rest,
        )


def decided(result):
    """The decisions of a run of the law, as the reading lists them."""
    return sorted(
        (
            decision.instant,
            decision.unit,
            decision.code,
            decision.allowed,
            decision.rules,
            decision.kind,
        )
        for decision in result.decisions
    )


def against(result, system, state, words):
    """A run of the law set against ``system``, which reads into ``words``."""
    found = cases.instants(result)
    record, clock, state = [], 0.0, np.array(state, float)
    for _ in found:
        elapsed, targets, state = system.event(state)
        clock += elapsed
        record.append((clock, tuple(targets)))
    tally = Counter(
        (decision.code, decision.kind, decision.allowed, decision.rules)
        for decision in result.decisions
    )
    kept = np.zeros_like(system.between)
    for left, right, value in result.relations:
        kept[left, right] = kept[right, left] = value
    return {
        "relations": float(np.abs(kept - system.between).max()),
        "writes": [
            list(result.writes),
            [getattr(system, name, 0) for name in ("raised", "lowered", "kept")],
        ],
        "taken": [result.taken, getattr(system, "taken", 0)],
        "instants": len(found),
        "same_instants": all(
            mine[1] == theirs[1] and abs(mine[0] - theirs[0]) < SAME
            for mine, theirs in zip(found, record)
        ),
        "same_decisions": decided(result) == sorted(words.decisions),
        "same_words": [list(word) for word in result.words] == words.spoken,
        "decisions": len(result.decisions),
        "tally": [
            [*key[:3], list(key[3]), count] for key, count in sorted(tally.items())
        ],
        "breaks": [result.breaks, system.breaks],
    }


def _exact(intrinsic, between, full, step, words, gated=False, medium=None, **memory):
    support = nx.empty_graph(len(intrinsic))
    if medium is None:
        medium = nx.complete_graph(len(intrinsic)).edges
    for left, right in medium:
        support.add_edge(left, right, weight=float(between[left][right]))
    kind = gate.GatedRelationModel if gated else stage.StageRelationModel
    return kind(
        support,
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        words=words,
        **memory,
    )


def formation(
    intrinsic,
    state,
    full,
    step,
    horizon=FORMATION,
    gated=False,
    rest=False,
    medium=None,
):
    """The law from ``state`` with no relation, and the reading of its words.

    With ``gated`` the grammar decides, in the law and in the exact model.
    With ``rest`` a unit executes Coherence after each of its emissions.
    ``medium`` lists the pairs that can relate, and every pair can when it
    is not given.
    """
    size = len(intrinsic)
    none = np.zeros((size, size))
    graph = cases.engine_units(intrinsic, state, none)
    pairs = list(nx.complete_graph(size).edges)
    if medium is not None:
        pairs = sorted(tuple(sorted(pair)) for pair in medium)
    result = law(
        graph,
        pairs,
        full,
        step,
        model.FLOOR,
        horizon,
        gated=gated,
        rest=rest,
    )
    words = grammar.Words(size, rest=rest)
    exact = _exact(intrinsic, none, full, step, words, gated=gated, medium=pairs)
    return against(result, exact, state, words)


def settled(found, full, step, horizon=cases.HORIZON, depth=2):
    """The words of the units of ``found``, then those of its domains."""
    intrinsic = np.asarray(found["intrinsic"], float)
    parts = tuple(tuple(int(unit) for unit in part) for part in found["parts"])
    state, between = found["opening"]
    last, period = found["memory"]
    size, count = len(intrinsic), len(parts)
    medium = list(nx.complete_graph(size).edges)
    memory = cases.memory_of(last, period)
    graph = cases.engine_units(intrinsic, state, between)
    remesh = remesh_floor_domains(
        graph,
        parts,
        medium=medium,
        full=full,
        floor=model.FLOOR,
        boost=model.BOOST,
        memory=memory,
        gate=GATE,
        depth=depth,
    )
    opened = [
        [
            str(getattr(code, "value", code))
            for code in remesh.graph.nodes[domain]["glyph_history"]
        ]
        for domain in range(count)
    ]
    whole = law(graph, medium, full, step, model.FLOOR, horizon, memory)
    small = law(
        remesh.graph,
        remesh.medium,
        remesh.full,
        step,
        remesh.floors,
        horizon,
        remesh.memory,
    )

    words = grammar.Words(size)
    exact = _exact(intrinsic, between, full, step, words, last=last, period=period)
    read = {"units": against(whole, exact, state, words)}

    above = grammar.Words(count)
    for domain in range(count):
        above.say(domain, "REMESH")
    first = [part[0] for part in parts]
    reduced = stage.StageUnitsModel(
        parts,
        intrinsic,
        full=full,
        step=step,
        relations=units.reduce(parts, intrinsic, state, between)[3],
        levels=[stage.level_of(intrinsic[list(part)], full, GATE) for part in parts],
        last=last[first],
        period=period[first],
        band=GATE,
        rhythm=True,
        words=above,
    )
    form = units.reduce(parts, intrinsic, state, between)[2]
    read["domains"] = against(small, reduced, form, above)
    read["domains"]["same_words"] = [
        ["REMESH", *word] for word in small.words
    ] == above.spoken
    read["parts"] = [list(part) for part in parts]
    read["opened"] = opened
    read["first"] = [list(word[: grammar.NEAR]) for word in small.words]
    # The registered word rule on the word that the Recursivity opens.
    read["u5"] = [
        bool(
            GrammarValidator.validate_multiscale_coherence(
                [
                    Recursivity(depth=depth),
                    *(OPERATORS[code]() for code in word[: grammar.NEAR]),
                ]
            )[0]
        )
        for word in small.words
    ]
    read["near"] = [
        grammar.near_a_recursivity(["REMESH", *word], depth) for word in small.words
    ]
    return read


def declared(task):
    """One declared case: settled, a formation or a gated formation.

    A third entry names a medium of twelve units that is not complete. On
    it a formation takes the pairs of the medium, and a case named
    ``remesh`` runs the law on the units and on their domains.
    """
    name, (full, step, kind, begin), *where = task
    medium = SPARSE[where[0]]() if where else None
    if name in ("formation", "gated", "rest"):
        intrinsic = rates_of(12, tuple(kind))
        return formation(
            intrinsic,
            start(12, begin[1]),
            full,
            step,
            gated=name != "formation",
            rest=name == "rest",
            medium=None if medium is None else list(medium.edges),
        )
    if name == "remesh":
        return cases.declared((full, step, kind, begin), where[0])
    found = stage.exact("complete12", full, step, kind, begin, band=GATE, rhythm=True)
    return settled(found, full, step)


def tasks(gated=False, rest=False, sparse=False):
    """The declared cases: four settled ones and two formations.

    With ``gated``, the two formations under the gate of the grammar, and
    with ``rest`` those two under the gate with Coherence at each emission.
    With ``sparse``, the cases on media that are not complete: the two
    formations on each, without the gate and under it with Coherence at
    each emission, and the remesh of two settled cases on the ring.
    """
    if sparse:
        return [
            (name, case, medium)
            for medium in SPARSE
            for case in FORMATIONS
            for name in ("formation", "rest")
        ] + [("remesh", case, "ring12") for case in FORMATIONS]
    if rest:
        return [("rest", case) for case in FORMATIONS]
    if gated:
        return [("gated", case) for case in FORMATIONS]
    return [("settled", case) for case in cases.CASES] + [
        ("formation", case) for case in FORMATIONS
    ]


def _cell(task):
    try:
        return task, declared(task)
    except Exception as error:  # a case that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--gated", action="store_true")
    parser.add_argument("--rest", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        declared_tasks = tasks(arguments.gated, arguments.rest, arguments.sparse)
        for task, outcome in pool.map(_cell, declared_tasks, chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
