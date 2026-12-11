"""Pythonic front end over the C core (mirrors StreamSampling.jl's API)."""

from __future__ import annotations

import itertools
import operator
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from . import _core

__all__ = [
    "AlgR",
    "AlgL",
    "AlgRSWRSKIP",
    "AlgARes",
    "AlgAExpJ",
    "AlgWRSWRSKIP",
    "AlgD",
    "AlgORDSWR",
    "ReservoirSampler",
    "itsample",
]

CHUNK = 1 << 16


# --------------------------------------------------------------------------
# algorithm markers


class _Alg:
    """Base for algorithm markers. Pass the class or an instance as `method`."""

    name: str = ""
    code: int = -1
    weighted: bool = False
    replace: bool = False
    reservoir: bool = True

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other)

    def __hash__(self) -> int:
        return hash(type(self))


class AlgR(_Alg):
    """Reservoir sampling without replacement (Vitter's algorithm R, 1985)."""

    name, code = "R", _core.ALG_R


class AlgL(_Alg):
    """Reservoir sampling without replacement (Vitter's algorithm L, 1985)."""

    name, code = "L", _core.ALG_L


class AlgRSWRSKIP(_Alg):
    """Reservoir sampling with replacement (RSWR-SKIP, Park et al. 2008)."""

    name, code, replace = "RSWRSKIP", _core.ALG_RSWRSKIP, True


class AlgARes(_Alg):
    """Weighted reservoir sampling without replacement (A-Res, Efraimidis 2006)."""

    name, code, weighted = "ARes", _core.ALG_ARES, True


class AlgAExpJ(_Alg):
    """Weighted reservoir sampling without replacement (A-ExpJ, Efraimidis 2006)."""

    name, code, weighted = "AExpJ", _core.ALG_AEXPJ, True


class AlgWRSWRSKIP(_Alg):
    """Weighted reservoir sampling with replacement (WRSWR-SKIP, Meligrana 2024)."""

    name, code, weighted, replace = "WRSWRSKIP", _core.ALG_WRSWRSKIP, True, True


class AlgD(_Alg):
    """Sequential sampling without replacement, known length (Vitter's algorithm D, 1987)."""

    name, reservoir = "D", False


class AlgORDSWR(_Alg):
    """Sequential sampling with replacement, known length (Bentley et al. 1980, alg. 4)."""

    name, reservoir, replace = "ORDSWR", False, True


_ALGS: dict[str, type[_Alg]] = {
    cls.name.upper(): cls
    for cls in (AlgR, AlgL, AlgRSWRSKIP, AlgARes, AlgAExpJ, AlgWRSWRSKIP, AlgD, AlgORDSWR)
}
_BY_CODE = {cls.code: cls for cls in _ALGS.values() if cls.reservoir}


def _resolve(method: Any) -> type[_Alg]:
    if isinstance(method, type) and issubclass(method, _Alg) and method is not _Alg:
        return method
    if isinstance(method, _Alg):
        return type(method)
    if isinstance(method, str):
        key = method.upper().removeprefix("ALG")
        if key in _ALGS:
            return _ALGS[key]
    raise ValueError(f"unknown sampling method {method!r}; choose one of {sorted(_ALGS)}")


def _as_rng(rng: Any) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, np.random.BitGenerator):
        return np.random.Generator(rng)
    if isinstance(rng, np.random.RandomState):
        raise TypeError("RandomState is not supported; pass a numpy.random.Generator or a seed")
    return np.random.default_rng(rng)


# --------------------------------------------------------------------------
# ReservoirSampler


class ReservoirSampler(_core.Sampler):
    """Online reservoir sampler.

    ReservoirSampler(n=None, method=None, *, dtype=None, ordered=False, rng=None)

    n=None collects a single element (methods RSWRSKIP, the default, or
    WRSWRSKIP); otherwise a sample of n elements (default method AlgL).
    `dtype` fixes the element type; if omitted it is inferred from the first
    fit (strings and other Python objects are kept as objects). A 2-D batch
    is read as rows: each row is one element.
    """

    def __init__(
        self,
        n: int | None = None,
        method: Any = None,
        *,
        dtype: Any = None,
        ordered: bool = False,
        rng: Any = None,
    ) -> None:
        if method is None:
            alg = AlgRSWRSKIP if n is None else AlgL
        else:
            alg = _resolve(method)
        if not alg.reservoir:
            raise ValueError(f"{alg.__name__} is a stream algorithm: use StreamSampler or itsample")
        if n is None:
            size = -1
        else:
            size = operator.index(n)
            if size < 1:
                raise ValueError("n must be a positive integer or None")
        super().__init__(alg.code, size, dtype, bool(ordered), _as_rng(rng))

    @property
    def method(self) -> type[_Alg]:
        return _BY_CODE[self._alg]

    def __repr__(self) -> str:
        return (
            f"ReservoirSampler(n={self.n}, method={self.method.__name__}, "
            f"dtype={self.dtype}, ordered={self.ordered}, nobs={self.nobs})"
        )


# --------------------------------------------------------------------------
# itsample


def _has_len(it: Any) -> bool:
    return isinstance(it, np.ndarray) or (hasattr(it, "__len__") and hasattr(it, "__getitem__"))


def _feed(s: ReservoirSampler, it: Any, weights: Any) -> None:
    """Push an iterable through `s` in chunks; weights: None, callable or iterable."""
    if isinstance(it, np.ndarray):
        if callable(weights):
            weights = np.fromiter(map(weights, it), dtype=np.float64, count=len(it))
        s.fit(it, weights)
        return
    elems = iter(it)
    wit = None if weights is None or callable(weights) else iter(weights)
    dt = s.dtype
    fast = dt is not None and dt.kind in "biufcmM" and not dt.fields
    while True:
        chunk = list(itertools.islice(elems, CHUNK))
        if not chunk:
            break
        if weights is None:
            w = None
        elif wit is None:
            w = np.fromiter(map(weights, chunk), dtype=np.float64, count=len(chunk))
        else:
            w = np.fromiter(itertools.islice(wit, len(chunk)), dtype=np.float64)
            if len(w) != len(chunk):
                raise ValueError("weights is shorter than the iterable")
        s.fit(np.asarray(chunk, dtype=dt) if fast else chunk, w)
    if wit is not None and next(wit, None) is not None:
        raise ValueError("weights is longer than the iterable")


def _new_for(it: Any, n: int | None, alg: type[_Alg], dtype: Any, ordered: bool, rng: Any):
    if dtype is None:
        # ndarrays keep their dtype; other iterables keep their Python objects
        # (Julia returns the elements themselves).
        dtype = it.dtype if isinstance(it, np.ndarray) else object
    return ReservoirSampler(n, alg, dtype=dtype, ordered=ordered, rng=rng)


def itsample(
    it: Iterable[Any],
    n: int | None = None,
    *,
    weights: Callable[[Any], float] | Iterable[float] | None = None,
    method: Any = None,
    ordered: bool = False,
    dtype: Any = None,
    rng: Any = None,
) -> Any:
    """Sample from an iterable in one pass.

    n=None returns one element (None if `it` is empty); otherwise an array of
    n elements (fewer for a short iterable without replacement). `weights` is
    a function of the element or an iterable of weights aligned with `it`.
    With ordered=True the sample keeps stream order; otherwise it is shuffled.
    """
    gen = _as_rng(rng)
    if n is None:
        if weights is None:
            alg = AlgRSWRSKIP if method is None else _resolve(method)
            if _has_len(it):
                size = len(it)
                return None if size == 0 else it[int(gen.integers(size))]
            if alg is not AlgRSWRSKIP:
                raise ValueError("unweighted single-element sampling supports only AlgRSWRSKIP")
        else:
            alg = AlgWRSWRSKIP if method is None else _resolve(method)
            if alg is not AlgWRSWRSKIP:
                raise ValueError("weighted single-element sampling supports only AlgWRSWRSKIP")
        s = _new_for(it, None, alg, dtype, False, gen)
        _feed(s, it, weights)
        return s.value()
    size = operator.index(n)
    if weights is not None:
        # Julia always uses a reservoir for weighted sampling.
        alg = AlgAExpJ if method is None else _resolve(method)
        if not alg.weighted:
            raise ValueError(f"{alg.__name__} is unweighted but weights were given")
    else:
        alg = AlgL if method is None else _resolve(method)
        if alg.weighted:
            raise ValueError(f"{alg.__name__} is weighted: pass weights")
        if not alg.reservoir:
            # TODO(step 4): known-length sequential sampling (AlgD / AlgORDSWR).
            raise NotImplementedError(f"{alg.__name__} is not implemented yet")
        # TODO(step 4): inputs of known length go to AlgD / AlgORDSWR, as in Julia.
    s = _new_for(it, size, alg, dtype, ordered, gen)
    _feed(s, it, weights)
    if ordered:
        return s.ordvalue()
    out = s.value()
    gen.shuffle(out)
    return out
