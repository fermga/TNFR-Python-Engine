# External Python declarations

The declarations here cover the mpmath and SymPy interfaces used by TNFR. Python
imports the installed distributions. Mypy reads these declarations through the
repository configuration.

The mpmath surface includes the real and complex scalar families, their arithmetic,
precision contexts and special functions used by the Riemann and
zeta modules. A cloned context owns its scalar classes and precision. Its results
are mpmath numbers, including when an engine wrapper converts a particular result
to binary64. A real argument can produce a complex logarithm.

The SymPy surface covers scalar expressions, simple symbol names, unary symbolic
functions, equations, integrals, display and integer factorization as used by
the symbolic and arithmetic modules. Constructor simplification and output
options determine which signatures apply. Add declarations when a caller
starts using another form and check its result against the installed library.

The declarations were checked with mpmath 1.3.0 and SymPy 1.14.0. From PowerShell
at the repository root, the following check compares the declared members with
the installed libraries. The option permits external APIs outside this scope.

```powershell
python -m mypy.stubtest --mypy-config-file typings/stubtest.ini --ignore-missing-stub mpmath sympy
```

The symbolic, arithmetic and Riemann tests under `tests/mathematics` exercise
the corresponding calculations and fallback paths.
