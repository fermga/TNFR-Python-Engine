"""Type the interval/Taylor dispatch in the archived, homogeneous flow kernels."""

from typing import Literal, overload

from ..mathematics._interval_taylor import Jet
from ..mathematics._rational_interval import I


@overload
def jet_isinstance(value: Jet, cls: type[Jet]) -> Literal[True]: ...


@overload
def jet_isinstance(value: I, cls: type[Jet]) -> Literal[False]: ...


def jet_isinstance(value: Jet | I, cls: type[Jet]) -> bool:
    """Specialize the built-in check for the two domains used by these kernels.

    A literal result lets the type checker correlate all uses of a stored
    predicate with the homogeneous scalar type of the input tuple.
    """
    if cls is not Jet:
        raise ValueError("flow dispatch requires the Jet class")
    return isinstance(value, cls)
