"""Support shared by the immediate and delayed three-node response laws."""

from numbers import Real
from typing import Any


def is_exact_unit_path(graph: Any) -> bool:
    """A simple, undirected three-node path with real unit source weights."""
    if (
        graph.is_directed()
        or graph.is_multigraph()
        or len(graph) != 3
        or graph.number_of_edges() != 2
    ):
        return False
    for u, v, data in graph.edges(data=True):
        weight = data.get("weight", 1)
        if (
            u == v
            or isinstance(weight, bool)
            or not isinstance(weight, Real)
            or weight != 1
        ):
            return False
    return True
