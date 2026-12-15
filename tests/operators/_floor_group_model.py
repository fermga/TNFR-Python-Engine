"""Exact models for groups of the floor rule set and for a nested child.

``WeightedFloorModel`` is the exact model of the set on a support whose
relations carry their own conductance, with a sink conductance and an
intrinsic rate for each unit. ``group_support`` returns the support of
groups, on which every group is one unit: the conductances between two
groups add, the sink conductances add and the inverse intrinsic rates add.
``spread_bound`` is the bound of the proposition on a held group.
``NestedPair`` is a unit on its sink with a child related to it alone.

No engine code runs: these are the independent side of the comparisons.
"""

import networkx as nx
import numpy as np

from tests.operators._floor_emission_model import (
    BOOST,
    FLOOR,
    RAISED,
    RATIO,
    FloorEmissionModel,
)


class WeightedFloorModel(FloorEmissionModel):
    """Units on ``support``, whose edges carry the conductance as ``weight``."""

    def __init__(
        self, support, *, sinks=None, intrinsic=None, mix=0.0, ratio=RATIO, window=None
    ):
        self.nodes = tuple(support)
        size = len(self.nodes)
        index = {node: place for place, node in enumerate(self.nodes)}
        self.mix, self.window = mix, window
        self.exchange = self.lowering = None
        self.adopters = self.receivers = ()
        self.related = tuple(
            tuple(sorted(index[other] for other in support[node]))
            for node in self.nodes
        )
        between = np.zeros((size, size))
        for left, right, weight in support.edges(data="weight"):
            between[index[left], index[right]] = weight
            between[index[right], index[left]] = weight
        self.between = between
        self.sinks = np.ones(size) if sinks is None else np.asarray(sinks, float)
        self.intrinsic = (
            np.ones(size) if intrinsic is None else np.asarray(intrinsic, float)
        )
        total = self.sinks + between.sum(axis=1)
        self.sink = RAISED - BOOST / ratio
        self.turn = float(np.log((RAISED - self.sink) / (FLOOR - self.sink)))
        self.rate = self.intrinsic * total
        self._pull = between / total[:, None] - np.eye(size)
        self.fixed = np.linalg.solve(self._pull, -self.sink * self.sinks / total)
        self._prepare()

    def slope(self, state):
        """Rate of change of every form at ``state``."""
        return self.rate * (self._pull @ (np.asarray(state, float) - self.fixed))


def group_support(model, groups):
    """Support, sink conductances and intrinsic rates of the groups as units."""
    support = nx.Graph()
    support.add_nodes_from(range(len(groups)))
    for first, left in enumerate(groups):
        for second, right in enumerate(groups):
            weight = float(model.between[np.ix_(left, right)].sum())
            if first < second and weight > 0.0:
                support.add_edge(first, second, weight=weight)
    sinks = [float(model.sinks[list(group)].sum()) for group in groups]
    intrinsic = [
        1.0 / float((1.0 / model.intrinsic[list(group)]).sum()) for group in groups
    ]
    return support, sinks, intrinsic


def complete_groups(sizes, inner, bridges, outer):
    """Complete groups at the conductance ``inner``, joined by single relations.

    A bridge ``((g, i), (h, j))`` relates member ``i`` of group ``g`` with
    member ``j`` of group ``h`` at the conductance ``outer``. Returns the
    support and the groups as lists of units.
    """
    support, groups = nx.Graph(), []
    for size in sizes:
        members = list(range(len(support), len(support) + size))
        groups.append(members)
        support.add_nodes_from(members)
        support.add_weighted_edges_from(
            (left, right, inner)
            for left in members
            for right in members
            if left < right
        )
    for (first, left), (second, right) in bridges:
        support.add_edge(groups[first][left], groups[second][right], weight=outer)
    return support, groups


def spread_bound(model, group):
    """Bound on the spread of a group of equal rates and sink conductances.

    The boost times the imbalance of the outside conductances, over the sink
    conductance plus the second eigenvalue of the conductances inside the
    group plus the least outside conductance of a member.
    """
    inside = model.between[np.ix_(group, group)]
    laplacian = np.diag(inside.sum(axis=1)) - inside
    second = float(np.sort(np.linalg.eigvalsh(laplacian))[1])
    others = [unit for unit in range(len(model.nodes)) if unit not in group]
    outside = model.between[np.ix_(group, others)]
    imbalance = np.abs(outside - outside.mean(axis=0)).sum(axis=1)
    damping = float(model.sinks[group[0]]) + second + float(outside.sum(axis=1).min())
    return BOOST * float(np.linalg.norm(imbalance)) / damping


class NestedPair(WeightedFloorModel):
    """A unit on its sink and a child related to it alone.

    The child has no sink and no floor. Its form follows that of the parent
    at the rate ``lag``, whatever the conductance of the relation.
    """

    def __init__(self, conductance, lag):
        pair = nx.path_graph(2)
        pair[0][1]["weight"] = conductance
        super().__init__(pair, sinks=(1.0, 0.0), intrinsic=(1.0, lag / conductance))

    def event(self, state):
        """Advance to the next floor crossing of the parent and raise it."""
        late = 0.02
        while self.flow(state, late)[0] > FLOOR:
            late *= 2.0
            if late > 1e6:
                raise RuntimeError("the parent does not reach its floor")
        early = 0.0
        for _ in range(44):
            middle = 0.5 * (early + late)
            if self.flow(state, middle)[0] > FLOOR:
                early = middle
            else:
                late = middle
        after = self.flow(state, late)
        after[0] += BOOST
        return late, (0,), after
