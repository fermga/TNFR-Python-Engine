"""SymPy scalar expression, equation, and arithmetic APIs consumed by TNFR."""

from collections.abc import Callable, Iterable, Mapping
from typing import Literal, Protocol, TypeAlias, overload

from . import core as core

_Scalar: TypeAlias = Expr | float
_Limit: TypeAlias = tuple[Symbol, _Scalar, _Scalar]

class Expr:
    @property
    def is_zero(self) -> bool | None: ...
    def __int__(self) -> int: ...
    def __float__(self) -> float: ...
    def __add__(self, other: _Scalar, /) -> Expr: ...
    def __radd__(self, other: _Scalar, /) -> Expr: ...
    def __sub__(self, other: _Scalar, /) -> Expr: ...
    def __rsub__(self, other: _Scalar, /) -> Expr: ...
    def __mul__(self, other: _Scalar, /) -> Expr: ...
    def __rmul__(self, other: _Scalar, /) -> Expr: ...
    def __truediv__(self, other: _Scalar, /) -> Expr: ...
    def __rtruediv__(self, other: _Scalar, /) -> Expr: ...
    def subs(
        self,
        arg1: Iterable[tuple[_Scalar, _Scalar]] | Mapping[_Scalar, _Scalar] | _Scalar,
        arg2: _Scalar | None = ...,
        **kwargs: bool,
    ) -> Expr: ...
    def evalf(
        self,
        n: int = ...,
        subs: Mapping[Expr, _Scalar] | None = ...,
        maxn: int = ...,
        chop: bool | float = ...,
        strict: bool = ...,
        quad: str | None = ...,
        verbose: bool = ...,
    ) -> Expr: ...

class Symbol(Expr):
    def __new__(cls, name: str, **assumptions: bool) -> Symbol: ...

class Rational(Expr):
    def __new__(
        cls, p: int, q: int | None = ..., gcd: int | None = ...
    ) -> Rational: ...

class Integer(Rational):
    def __new__(cls, i: int) -> Integer: ...

class Mul(Expr):
    @overload
    def __new__(cls, product: Mul, /, *, evaluate: bool | None = ...) -> Mul: ...
    @overload
    def __new__(
        cls,
        first: _Scalar,
        second: _Scalar,
        /,
        *args: _Scalar,
        evaluate: Literal[False],
    ) -> Mul: ...

class Derivative(Expr):
    def __new__(
        cls, expr: Expr, *variables: Symbol, evaluate: bool = ...
    ) -> Derivative: ...

class Integral(Expr):
    def __new__(cls, function: Expr, *symbols: _Limit) -> Integral: ...

class Eq:
    @property
    def lhs(self) -> Expr: ...
    @property
    def rhs(self) -> Expr: ...
    def __new__(cls, lhs: Expr, rhs: Expr, *, evaluate: Literal[False]) -> Eq: ...

class _FunctionFactory(Protocol):
    def __call__(self, name: str, /) -> Callable[[Expr], Expr]: ...

Function: _FunctionFactory

def symbols(
    names: tuple[str, ...], *, cls: type[Symbol] = ..., **args: bool
) -> tuple[Symbol, ...]: ...
def sympify(
    a: _Scalar,
    locals: Mapping[str, Expr] | None = ...,
    convert_xor: bool = ...,
    strict: bool = ...,
    rational: bool = ...,
    evaluate: bool | None = ...,
) -> Expr: ...

class _Exponential(Protocol):
    def __call__(self, arg: Expr, /) -> Expr: ...

exp: _Exponential

def integrate(
    *args: Expr | _Limit,
    meijerg: bool | None = ...,
    conds: Literal["piecewise"] = ...,
    risch: bool | None = ...,
    heurisch: bool | None = ...,
    manual: bool | None = ...,
    **kwargs: object,
) -> Expr: ...
def simplify(
    expr: Expr,
    ratio: float = ...,
    measure: Callable[[Expr], _Scalar] = ...,
    rational: bool | None = ...,
    inverse: bool = ...,
    doit: bool = ...,
    **kwargs: object,
) -> Expr: ...

class _ExpressionPrinter(Protocol):
    def __call__(self, expr: Expr, /) -> str: ...

latex: _ExpressionPrinter
pretty: _ExpressionPrinter

def isprime(n: int) -> bool: ...
def divisor_count(n: int, modulus: int = ..., proper: bool = ...) -> int | Integer: ...

class _DivisorSigma(Protocol):
    def __call__(self, n: int, k: int = ...) -> Integer: ...

divisor_sigma: _DivisorSigma

def factorint(
    n: int,
    limit: int | None = ...,
    use_trial: bool = ...,
    use_rho: bool = ...,
    use_pm1: bool = ...,
    use_ecm: bool = ...,
    verbose: bool = ...,
    visual: Literal[False] | None = ...,
    multiple: Literal[False] = ...,
) -> dict[int, int]: ...
