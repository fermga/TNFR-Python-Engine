"""Preserve the declared sizes of finite report rows assembled by iteration."""

from collections.abc import Iterable
from typing import TypeVar

_T = TypeVar("_T")


def fixed_pair(values: Iterable[_T]) -> tuple[_T, _T]:
    left, right = values
    return left, right


def fixed_triple(values: Iterable[_T]) -> tuple[_T, _T, _T]:
    first, second, third = values
    return first, second, third


def fixed_quadruple(values: Iterable[_T]) -> tuple[_T, _T, _T, _T]:
    first, second, third, fourth = values
    return first, second, third, fourth
