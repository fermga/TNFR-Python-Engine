"""The remesh of a medium into its domains, set against the exact models.

A *case* takes a medium of units that the exact model of the stage rule has
run, with the gate of a quarter turn and the reading of the held periods.
From that state the research law of the engine runs twice over one horizon:
on the units, and on the medium of their domains that
``remesh_floor_domains`` returns. The exact models give two references and
run no engine code: the model of the units, and the shaped law of the parts
as units.

A *formation* remeshes the first parts of a run of units, while they still
form, and runs the shaped law on them: it reads whether the domains group
as the units do. It uses exact models only.

``python -m tests.operators._floor_domain_remesh --out cases.jsonl`` runs the
declared cases once, and with ``--formation`` the declared formations. The
tests run smaller ones.
"""

import argparse
import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tests.operators._floor_pressure_sweep import MEDIA, start, weighted
from tests.operators._floor_resonant_relation_sweep import rates_of
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI
from tnfr.research.floor_domains import remesh_floor_domains
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)
from tnfr.research.floor_resonance import run_floor_resonance

GATE = 0.25
# Time of a case in the engine: twenty periods of a unit of rate one.
HORIZON = 20.0
# Instants this close to the horizon are left out of a comparison.
EDGE = 1e-3
# The declared cases: full conductance, share, rates and start of a run of
# the grid of the stage rule with the gate and the held periods, on the
# complete medium of twelve units.
CASES = (
    (0.3, 1.0, ("step", 0.6), ("none", 0)),
    (0.1, 0.01, ("step", 0.3), ("none", 0)),
    (0.1, 0.1, ("draw", 0.3, 72), ("none", 0)),
    (0.1, 0.1, ("draw", 0.15, 72), ("none", 0)),
)


def engine_units(intrinsic, state, between):
    """Units of the research law at ``state`` with the relations ``between``."""
    size = len(intrinsic)
    support = nx.empty_graph(size)
    for left in range(size):
        for right in range(left + 1, size):
            if between[left][right] > 0.0:
                support.add_edge(left, right)
    graph = prepare_floor_units(
        support,
        coupling=1.0,
        sink=units.SINK,
        forms=[float(form) for form in state],
        boost=model.BOOST,
    )
    for left, right in support.edges:
        graph[left][right]["weight"] = float(between[left][right])
    set_capacity_by_total_conductance(
        graph, {unit: float(rate) for unit, rate in enumerate(intrinsic)}
    )
    return graph


def memory_of(last, period):
    """The memory of the exact model as the law of the engine takes it."""
    return {
        unit: (None if math.isnan(since) else float(since), float(kept))
        for unit, (since, kept) in enumerate(zip(last, period))
    }


def law(graph, medium, full, share, floor, horizon, memory=None):
    """The research law with the memory, its gate and the held periods."""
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
        )


def instants(result):
    """Time and units of every instant of a run of the law."""
    record = []
    for event, instant in zip(result.events, result.instants):
        if instant == len(record):
            record.append((event.time, tuple(sorted(event.targets))))
        else:
            joined = set(record[instant][1]).union(event.targets)
            record[instant] = (record[instant][0], tuple(sorted(joined)))
    return record


def exact_record(system, state, horizon):
    """Instants of an exact model from ``state`` up to ``horizon``."""
    record, clock, state = [], 0.0, np.array(state, float)
    while True:
        elapsed, targets, state = system.event(state)
        if clock + elapsed > horizon + 1e-9:
            return record
        clock += elapsed
        units._note(record, clock, elapsed, targets)


def settle(intrinsic, full, step, seed, events):
    """A run of the exact model of the units, and its parts at the end.

    ``events`` counts the instants of the run for every unit. The parts are
    the sets of units that share every emission of its last third.
    """
    size = len(intrinsic)
    support = nx.complete_graph(size)
    nx.set_edge_attributes(support, 0.0, "weight")
    system = stage.StageRelationModel(
        support,
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=RATIO,
        record=False,
        band=GATE,
        rhythm=True,
    )
    state, record, clock = start(size, seed), [], 0.0
    for place in range(events * size):
        elapsed, targets, state = system.event(state)
        if 3 * place >= 2 * events * size:
            clock += elapsed
            units._note(record, clock, elapsed, targets)
    return {
        "intrinsic": np.asarray(intrinsic, float),
        "parts": units.together(record, size),
        "opening": (state.copy(), system.between.copy()),
        "memory": (system.last - system.clock, system.period.copy()),
    }


def _apart(first, second, horizon):
    """Whether two records hold the same instants, and how far in time."""
    first = [entry for entry in first if entry[0] < horizon - EDGE]
    second = [entry for entry in second if entry[0] < horizon - EDGE]
    same = len(first) == len(second) and all(
        tuple(mine[1]) == tuple(theirs[1]) for mine, theirs in zip(first, second)
    )
    widest = max(
        (abs(mine[0] - theirs[0]) for mine, theirs in zip(first, second)),
        default=0.0,
    )
    return {"instants": len(first), "same": same, "apart": float(widest)}


def _same_medium(first, second):
    """Widest difference between two media of domains."""
    size = len(first.members)
    widest = max(abs(first.floors[at] - second.floors[at]) for at in range(size))
    for at in range(size):
        mine = float(get_attr(first.graph.nodes[at], ALIAS_EPI, 0.0))
        theirs = float(get_attr(second.graph.nodes[at], ALIAS_EPI, 0.0))
        widest = max(widest, abs(mine - theirs))
        if first.memory is not None and second.memory is not None:
            for mine, theirs in zip(first.memory[at], second.memory[at]):
                if mine is not None and theirs is not None:
                    widest = max(widest, abs(mine - theirs))
    for pair in set(first.full).union(second.full):
        widest = max(
            widest, abs(first.full.get(pair, 0.0) - second.full.get(pair, 0.0))
        )
        mine = first.graph.get_edge_data(*pair, default={}).get("weight", 0.0)
        theirs = second.graph.get_edge_data(*pair, default={}).get("weight", 0.0)
        widest = max(widest, abs(mine - theirs))
    return float(widest)


def readings(found, full, step, horizon=HORIZON, pairs=None):
    """The law on the units and on their domains from the state ``found``.

    ``found`` holds the rates, the parts, the forms with the relations and
    the memory of a run of the exact model of the units. ``pairs`` lists the
    pairs of the medium when it is not complete.
    """
    intrinsic = np.asarray(found["intrinsic"], float)
    parts = tuple(tuple(int(unit) for unit in part) for part in found["parts"])
    state, between = found["opening"]
    last, period = found["memory"]
    size, count = len(intrinsic), len(parts)
    alone = tuple((place,) for place in range(count))
    medium = list(nx.complete_graph(size).edges)
    near = inside = None
    if pairs is not None:
        medium = sorted(tuple(sorted(pair)) for pair in pairs)
        near = np.zeros((size, size))
        for left, right in medium:
            near[left, right] = near[right, left] = 1.0
        inside = [near[np.ix_(list(part), list(part))] for part in parts]
        # Pairs of the medium between every two parts.
        near = [
            [
                (
                    float(near[np.ix_(list(left), list(right))].sum())
                    if left != right
                    else 0.0
                )
                for right in parts
            ]
            for left in parts
        ]
    memory = memory_of(last, period)

    graph = engine_units(intrinsic, state, between)
    remesh = remesh_floor_domains(
        graph,
        parts,
        medium=medium,
        full=full,
        floor=model.FLOOR,
        boost=model.BOOST,
        memory=memory,
        gate=GATE,
    )
    again = remesh_floor_domains(
        remesh.graph,
        alone,
        medium=remesh.medium,
        full=remesh.full,
        floor=remesh.floors,
        boost=model.BOOST,
        memory=remesh.memory,
        gate=GATE,
    )
    unchanged = _same_medium(remesh, again)
    clocks = [time.perf_counter()]
    whole = law(graph, medium, full, step, model.FLOOR, horizon, memory)
    clocks.append(time.perf_counter())
    small = law(
        remesh.graph,
        remesh.medium,
        remesh.full,
        step,
        remesh.floors,
        horizon,
        remesh.memory,
    )
    clocks.append(time.perf_counter())
    of_units, of_domains = instants(whole), instants(small)

    support = nx.empty_graph(size)
    for left, right in medium:
        support.add_edge(left, right, weight=float(between[left][right]))
    exact = stage.StageRelationModel(
        support,
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        last=last,
        period=period,
    )
    levels = [
        stage.level_of(
            intrinsic[list(part)], full, GATE, None if inside is None else inside[at]
        )
        for at, part in enumerate(parts)
    ]
    shaped, _mean = stage.reduced(
        parts,
        intrinsic,
        (state, between),
        (last, period),
        full=full,
        step=step,
        horizon=horizon,
        levels=levels,
        band=GATE,
        rhythm=True,
        pairs=near,
    )

    times, emitted_whole = units.emissions(of_units, parts)
    rhythm_units = [units.rhythm(found_) for found_ in times]
    rhythm_domains = [
        units.rhythm(found_) for found_ in units.emissions(of_domains, alone)[0]
    ]
    apart = [
        None if mine is None or theirs is None else abs(mine - theirs) / theirs
        for mine, theirs in zip(rhythm_domains, rhythm_units)
    ]
    summed = np.zeros((count, count))
    owner = {unit: place for place, part in enumerate(parts) for unit in part}
    for left, right, value in whole.relations:
        if owner[left] != owner[right]:
            summed[owner[left], owner[right]] += value
            summed[owner[right], owner[left]] += value
    kept = np.zeros((count, count))
    for left, right, value in small.relations:
        kept[left, right] = kept[right, left] = value
    relation = max(
        (abs(kept[pair] - summed[pair]) / remesh.full[pair] for pair in remesh.full),
        default=0.0,
    )
    return {
        "parts": [list(part) for part in parts],
        "levels": [floor - units.SINK for floor in remesh.floors.values()],
        "alone": list(remesh.periods),
        "whole": all(emitted_whole),
        "rhythm_units": rhythm_units,
        "rhythm_domains": rhythm_domains,
        "apart": apart,
        "relation": float(relation),
        "model_units": _apart(of_units, exact_record(exact, state, horizon), horizon),
        "model_parts": _apart(of_domains, shaped, horizon),
        "grouped": [
            list(group) for group in units.together(of_domains, count) if len(group) > 1
        ],
        "again": unchanged,
        "events": [len(whole.events), len(small.events)],
        "seconds": [clocks[1] - clocks[0], clocks[2] - clocks[1]],
        "refusals": [whole.refusals, small.refusals],
    }


def declared(case, medium="complete12"):
    """One declared case, from the state at which the grid opened its stretch.

    On a ``medium`` of twelve units that is not complete the law, the remesh
    and the exact models take its pairs.
    """
    full, step, kind, begin = case
    found = stage.exact(medium, full, step, kind, begin, band=GATE, rhythm=True)
    if medium == "complete12":
        return readings(found, full, step)
    return readings(found, full, step, pairs=list(MEDIA[medium]().edges))


def formation(medium, full, step, kind, begin):
    """A run of units, its first parts, and the law on them as domains.

    The exact model of the units runs the windows of the grid. The parts of
    the first window that holds a part of several units are remeshed at its
    end, and the shaped law runs on them for the time that the units still
    run. Its domains *group* when they share every emission of the time of
    the last window of the units. No engine code runs.
    """
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    intrinsic = rates_of(size, tuple(kind))
    system = stage.StageRelationModel(
        weighted(graph, 0.0),
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=RATIO,
        record=False,
        band=GATE,
        rhythm=True,
    )
    state, early = start(size, begin[1]), None
    for window in range(units.WINDOWS):
        record, clock = [], 0.0
        for _ in range(units.WINDOW * size):
            elapsed, targets, state = system.event(state)
            clock += elapsed
            units._note(record, clock, elapsed, targets)
        parts = units.together(record, size)
        if early is None and any(len(part) > 1 for part in parts):
            early = (
                window,
                parts,
                (state.copy(), system.between.copy()),
                (system.last - system.clock, system.period.copy()),
                system.clock,
            )
    outcome = {"final": [list(part) for part in parts], "window": None}
    if early is None:
        return outcome
    window, first, opening, memory, began = early
    owner = {unit: place for place, part in enumerate(parts) for unit in part}
    outcome.update(
        window=window,
        early=[list(part) for part in first],
        nested=all(len({owner[unit] for unit in part}) == 1 for part in first),
        merged=parts != first,
    )
    horizon = system.clock - began
    levels = [stage.level_of(intrinsic[list(part)], full, GATE) for part in first]
    if horizon <= 0.0:
        outcome["refused"] = "no time after the first parts"
    elif any(level is None for level in levels):
        outcome["refused"] = "a part has no state in which it rests alone"
    elif any(
        np.ptp(memory[0][list(part)]) > 1e-9 or np.ptp(memory[1][list(part)]) > 1e-9
        for part in first
    ):
        outcome["refused"] = "the units of a part hold different memories"
    if "refused" in outcome:
        return outcome
    reduced, _mean = stage.reduced(
        first,
        intrinsic,
        opening,
        memory,
        full=full,
        step=step,
        horizon=horizon,
        levels=levels,
        band=GATE,
        rhythm=True,
    )
    tail = [entry for entry in reduced if entry[0] > horizon - clock]
    groups = units.together(tail, len(first))
    given = [
        tuple(sorted(unit for place in group for unit in first[place]))
        for group in groups
    ]
    outcome["given"] = [list(part) for part in sorted(given)]
    outcome["grouped"] = sum(len(group) > 1 for group in groups)
    outcome["same"] = tuple(sorted(given)) == parts
    if outcome["same"]:
        mine = [units.rhythm(found) for found in units.emissions(tail, groups)[0]]
        theirs = dict(
            zip(parts, (units.rhythm(f) for f in units.emissions(record, parts)[0]))
        )
        outcome["rhythm"] = [
            (
                None
                if rhythm is None or theirs[part] is None
                else abs(rhythm - theirs[part]) / theirs[part]
            )
            for rhythm, part in zip(mine, given)
        ]
    return outcome


def _cell(case):
    try:
        return case, declared(case)
    except Exception as error:  # a case that breaks is recorded and not repeated
        return case, {"error": repr(error)}


def _formed(task):
    try:
        return task, formation(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--formation", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    cell, cases = (_formed, units.tasks()) if arguments.formation else (_cell, CASES)
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for case, outcome in pool.map(cell, cases, chunksize=1):
            lines.write(json.dumps([case, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
