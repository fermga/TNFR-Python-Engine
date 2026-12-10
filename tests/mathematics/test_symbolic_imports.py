"""Symbolic facade identity and optional-dependency import boundaries."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


def _run_source_process(code, environment):
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_mathematics_uses_the_existing_symbolic_public_exports():
    pytest.importorskip("sympy")
    from tnfr import math, mathematics

    symbolic_exports = [
        name for name in math.__all__ if name not in {"symbolic", "__version__"}
    ]
    assert mathematics.__all__[-len(symbolic_exports) - 1 :] == [
        *symbolic_exports,
        "math",
    ]
    assert mathematics.math is math
    assert "symbolic" not in mathematics.__all__
    assert "__version__" not in mathematics.__all__
    for name in symbolic_exports:
        assert getattr(mathematics, name) is getattr(math, name)


def test_numerical_facade_imports_without_optional_sympy(source_tree_environment):
    _run_source_process(
        """
import importlib.abc
import sys

class WithoutSympy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'sympy' or fullname.startswith('sympy.'):
            raise ModuleNotFoundError('SymPy intentionally unavailable', name='sympy')

sys.meta_path.insert(0, WithoutSympy())
import tnfr
from tnfr import mathematics

assert not mathematics._HAS_SYMBOLIC
assert 'math' not in mathematics.__all__
for name, dependencies in tnfr.EXPORT_DEPENDENCIES.items():
    if dependencies['third_party'] == ('sympy',):
        assert name not in mathematics.__all__
        assert not hasattr(mathematics, name)
        assert getattr(tnfr, name).__tnfr_missing_dependency__['missing'] == 'sympy'
element = mathematics.BEPIElement((0.25, 0.25), (0.25,), (0, 1))
assert element.real_scalar_embedding() == 0.25
assert not any(name == 'sympy' or name.startswith('sympy.') for name in sys.modules)
""",
        source_tree_environment,
    )


@pytest.mark.parametrize(
    "exception",
    [
        "RuntimeError('broken symbolic implementation')",
        "ModuleNotFoundError('internal dependency missing', name='tnfr.math.missing')",
        "ModuleNotFoundError('incompatible SymPy installation', name='sympy.missing')",
    ],
)
def test_symbolic_import_failures_are_not_optional_absence(
    source_tree_environment, exception
):
    pytest.importorskip("sympy")
    _run_source_process(
        """
import importlib
import importlib.abc
import sys
import tnfr
from tnfr import mathematics

# The root package has completed its imports; isolate the numerical facade's
# handling of a subsequent failure in the real symbolic module import path.
sys.modules.pop('tnfr.math.symbolic', None)
sys.modules.pop('tnfr.math', None)
del tnfr.math
failure = """
        + exception
        + """

class BrokenSymbolic(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'tnfr.math.symbolic':
            raise failure

sys.meta_path.insert(0, BrokenSymbolic())
try:
    importlib.reload(mathematics)
except type(failure) as caught:
    assert caught is failure
else:
    raise AssertionError('Unexpected symbolic failure was silently hidden')
""",
        source_tree_environment,
    )


def test_sympy_is_imported_at_the_first_symbolic_use(source_tree_environment):
    """The package serves the helpers at import and loads SymPy when one runs."""
    pytest.importorskip("sympy")
    _run_source_process(
        """
import sys
import tnfr
from tnfr import math, mathematics
from tnfr.math import symbolic

def loaded():
    return any(name == 'sympy' or name.startswith('sympy.') for name in sys.modules)

# Served by the three facades, with SymPy still unloaded.
assert mathematics._HAS_SYMBOLIC and 'math' in mathematics.__all__
assert tnfr.get_nodal_equation is math.get_nodal_equation is symbolic.get_nodal_equation
assert mathematics.get_nodal_equation is symbolic.get_nodal_equation
assert not hasattr(tnfr.get_nodal_equation, '__tnfr_missing_dependency__')
assert 't' in dir(symbolic) and not loaded()

# A helper loads it.
equation = tnfr.get_nodal_equation()
assert loaded()
import sympy
assert equation == sympy.Eq(
    sympy.Derivative(symbolic.EPI(symbolic.t), symbolic.t),
    symbolic.nu_f * symbolic.DELTA_NFR,
    evaluate=False,
)
# The symbols of the module are created once.
assert symbolic.t is symbolic.t and symbolic.t == sympy.Symbol('t', real=True, positive=True)
assert symbolic.EPI is symbolic.EPI and symbolic.phi.is_real
""",
        source_tree_environment,
    )


def test_a_symbol_of_the_module_loads_sympy_as_a_helper_does(source_tree_environment):
    pytest.importorskip("sympy")
    _run_source_process(
        """
import sys
from tnfr.math import symbolic

assert 'sympy' not in sys.modules
time = symbolic.t
assert 'sympy' in sys.modules and time.is_positive
try:
    symbolic.no_such_symbol
except AttributeError:
    pass
else:
    raise AssertionError('The module served a name that it does not hold')
""",
        source_tree_environment,
    )


def test_an_installed_sympy_that_fails_to_import_raises_at_the_first_use(
    source_tree_environment,
):
    """A broken SymPy is neither an absent one nor a failure of the package."""
    _run_source_process(
        """
import importlib.abc
import importlib.machinery
import sys

failure = RuntimeError('broken SymPy installation')

class BrokenSympy(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'sympy':
            return importlib.machinery.ModuleSpec('sympy', self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise failure

sys.meta_path.insert(0, BrokenSympy())
import tnfr
from tnfr import mathematics
from tnfr.math import symbolic

# Present: the helpers are served, and nothing was imported to serve them.
assert mathematics._HAS_SYMBOLIC
assert tnfr.get_nodal_equation is symbolic.get_nodal_equation
assert not hasattr(tnfr.get_nodal_equation, '__tnfr_missing_dependency__')

for use in (tnfr.get_nodal_equation, lambda: symbolic.t, lambda: tnfr.pretty_print(1)):
    try:
        use()
    except RuntimeError as caught:
        assert caught is failure
    else:
        raise AssertionError('A broken SymPy was silently hidden')
# The numerical facade is untouched by it.
element = mathematics.BEPIElement((0.25, 0.25), (0.25,), (0, 1))
assert element.real_scalar_embedding() == 0.25
""",
        source_tree_environment,
    )
