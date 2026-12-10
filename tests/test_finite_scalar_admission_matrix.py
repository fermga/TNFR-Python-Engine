"""One admission rule for the engine's local finite-scalar helpers.

Many modules keep a private ``_finite_real`` or ``_finite_scalar`` beside the
shared owners, each with its own label and exception context.  They may differ
in wording; they may not differ in what counts as a physical scalar.  A
Boolean, a string or a 0-d array admitted by one module and refused by another
would make the same value legal in one part of the engine and an error in the
next.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import tnfr

HELPER_NAMES = ("_finite_real", "_finite_scalar")
LABEL_PARAMETERS = {
    "name",
    "label",
    "field",
    "what",
    "context",
    "key",
    "operator",
    "where",
    "role",
    "description",
    "quantity",
    "kind",
    "source",
    "path",
    "parameter",
}
ADMITTED = (
    ("float", 1.5),
    ("int", 2),
    ("numpy float64", np.float64(1.5)),
    ("numpy int64", np.int64(2)),
    ("Fraction", Fraction(3, 2)),
    ("subnormal", 5e-324),
    ("negative zero", -0.0),
)
REFUSED = (
    ("bool", True),
    ("numpy bool_", np.bool_(True)),
    ("numpy 0-d array", np.array(1.5)),
    ("Decimal", Decimal("1.5")),
    ("str", "1.5"),
    ("None", None),
    ("nan", math.nan),
    ("inf", math.inf),
    ("complex", complex(1.0, 0.0)),
    ("integer beyond binary64", 10**400),
)


def _helpers() -> list[tuple[str, str]]:
    package = Path(tnfr.__file__).resolve().parent
    found = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in HELPER_NAMES:
                parts = path.relative_to(package.parent).with_suffix("").parts
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                found.append((".".join(parts), node.name))
    return found


def _call(function, value):
    """Pass ``value`` as the scalar and a placeholder for every label."""

    positional, keywords, placed = [], {}, False
    for parameter in inspect.signature(function).parameters.values():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        is_label = parameter.name in LABEL_PARAMETERS
        if parameter.kind == parameter.KEYWORD_ONLY:
            if parameter.default is parameter.empty:
                keywords[parameter.name] = "x" if is_label or placed else value
                placed = placed or not is_label
            continue
        if not placed and not is_label:
            positional.append(value)
            placed = True
        elif parameter.default is parameter.empty:
            positional.append("x")
        else:
            break
    return function(*positional, **keywords)


def _accepts(function, value) -> bool:
    try:
        _call(function, value)
    except Exception:  # noqa: BLE001 - any refusal is the datum
        return False
    return True


HELPERS = _helpers()


def test_the_scan_finds_the_local_helpers() -> None:
    # Fewer than this means the discovery broke, not that the helpers left.
    assert len(HELPERS) >= 10


@pytest.mark.parametrize(("module", "name"), HELPERS)
def test_a_local_helper_admits_exactly_the_shared_scalar_domain(
    module: str, name: str
) -> None:
    function = getattr(importlib.import_module(module), name)

    wrongly_refused = [
        label for label, value in ADMITTED if not _accepts(function, value)
    ]
    wrongly_admitted = [label for label, value in REFUSED if _accepts(function, value)]

    assert not wrongly_refused, f"{module}.{name} refuses {wrongly_refused}"
    assert not wrongly_admitted, f"{module}.{name} admits {wrongly_admitted}"
