"""Strict finite tagged containers for detached graph-state records."""

from __future__ import annotations

from collections import deque
from fractions import Fraction
from math import isfinite
from typing import TypeAlias, TypedDict, overload

from ..mathematics.epi import BEPIElement
from ..types import require_finite_real_scalar_epi, serialize_bepi

RecordedScalar: TypeAlias = bool | int | str | Fraction | None


class _TaggedMapping(TypedDict):
    type: str
    items: list[list[object]]


TaggedRecord: TypeAlias = RecordedScalar | dict[str, object] | _TaggedMapping
GraphValue: TypeAlias = (
    RecordedScalar
    | float
    | complex
    | dict[str | int, "GraphValue"]
    | tuple["GraphValue", ...]
    | list["GraphValue"]
    | deque["GraphValue"]
)


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def decode_recorded_container(value: object) -> GraphValue:
    """Decode only finite scalar tags and declared built-in containers.

    Lists, tuples and bounded deques remain distinct. A mapping is rebuilt
    only after checking duplicate keys, including Python-equal keys. Physical
    scalars must subsequently pass their own admission; metadata booleans are
    not silently promoted into physical values here.
    """
    if (
        value is None
        or type(value) is bool
        or type(value) is int
        or type(value) is str
        or type(value) is Fraction
    ):
        return value
    if type(value) is not dict or "type" not in value:
        raise ValueError("tagged value required")
    kind = value["type"]
    if kind == "binary64":
        _require(set(value) == {"type", "hex"}, "invalid binary64 record")
        _require(type(value["hex"]) is str, "binary64 hex must be text")
        number = float.fromhex(value["hex"])
        _require(
            isfinite(number) and number.hex() == value["hex"], "invalid finite binary64"
        )
        return number
    if kind == "builtins.complex":
        _require(set(value) == {"type", "real", "imaginary"}, "invalid complex record")
        real, imaginary = (
            decode_recorded_container(value[key]) for key in ("real", "imaginary")
        )
        if type(real) is not float or type(imaginary) is not float:
            raise ValueError("complex components must be binary64")
        return complex(real, imaginary)
    _require(
        kind
        in {"builtins.dict", "builtins.list", "builtins.tuple", "collections.deque"},
        "unsupported recorded type",
    )
    expected = (
        {"type", "items", "maxlen"}
        if kind == "collections.deque"
        else {"type", "items"}
    )
    _require(set(value) == expected, "invalid container fields")
    items = value["items"]
    _require(type(items) in (tuple, list), "container items must be ordered")
    if kind == "builtins.dict":
        result: dict[int | str, GraphValue] = {}
        for row in items:
            _require(
                type(row) in (tuple, list) and len(row) == 2, "invalid mapping pair"
            )
            key, item = row
            # Study metadata and graph-state field names use primitive keys.
            _require(type(key) in (str, int), "unsupported mapping key")
            _require(key not in result, "duplicate recorded mapping key")
            result[key] = decode_recorded_container(item)
        return result
    decoded = tuple(decode_recorded_container(item) for item in items)
    if kind == "builtins.list":
        return list(decoded)
    if kind == "builtins.tuple":
        return decoded
    maxlen = value["maxlen"]
    _require(
        maxlen is None or (type(maxlen) is int and maxlen >= len(decoded)),
        "deque maxlen would discard recorded history",
    )
    return deque(decoded, maxlen=maxlen)


@overload
def encode_recorded_container(value: dict[str, object]) -> _TaggedMapping: ...


@overload
def encode_recorded_container(value: object) -> TaggedRecord: ...


def encode_recorded_container(value: object) -> TaggedRecord:
    """Project finite primitive state; admit BEPI through its signed-form owner."""
    if (
        value is None
        or type(value) is bool
        or type(value) is int
        or type(value) is str
        or type(value) is Fraction
    ):
        return value
    if type(value) is float:
        _require(isfinite(value), "nonfinite recorded scalar")
        return {"type": "binary64", "hex": value.hex()}
    if type(value) is complex:
        return {
            "type": "builtins.complex",
            "real": encode_recorded_container(value.real),
            "imaginary": encode_recorded_container(value.imag),
        }
    if type(value) is BEPIElement:
        require_finite_real_scalar_epi(value, "recorded EPI")
        return encode_recorded_container(serialize_bepi(value))
    if type(value) is dict:
        _require(
            all(type(key) in (str, int) for key in value), "unsupported mapping key"
        )
        return {
            "type": "builtins.dict",
            "items": [
                [key, encode_recorded_container(item)] for key, item in value.items()
            ],
        }
    if (
        type(value) is not tuple
        and type(value) is not list
        and type(value) is not deque
    ):
        raise ValueError("unsupported recorded value")
    result: dict[str, object] = {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        "items": [encode_recorded_container(item) for item in value],
    }
    if type(value) is deque:
        result["maxlen"] = value.maxlen
    return result
