"""Pythonic front end over the C core (mirrors StreamSampling.jl's API)."""

from __future__ import annotations

import itertools
import operator
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Iterable, Iterator, Sequence, Sized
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
    "StreamSampler",
    "itsample",
    "itsample_parallel",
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

    def merge(self, *others: "ReservoirSampler") -> "ReservoirSampler":
        """Merge other samplers into this one, in place (Julia's merge!). Returns self.

        The result is a sample with replacement of the concatenated streams.
        Only RSWRSKIP / WRSWRSKIP samplers with the same n can be merged, and
        this sampler must not be ordered.
        """
        _merge_into(self, (self, *others))
        return self

    @classmethod
    def merged(cls, *samplers: "ReservoirSampler", rng: Any = None) -> "ReservoirSampler":
        """A new sampler holding the merge of `samplers` (Julia's merge).

        rng defaults to the first sampler's generator.
        """
        if not samplers:
            raise ValueError("merged() needs at least one sampler")
        first = samplers[0]
        dtype = next((s.dtype for s in samplers if s.dtype is not None), None)
        out = cls(first.n, first.method, dtype=dtype, rng=first.rng if rng is None else rng)
        _merge_into(out, samplers)
        return out

    def __repr__(self) -> str:
        return (
            f"ReservoirSampler(n={self.n}, method={self.method.__name__}, "
            f"dtype={self.dtype}, ordered={self.ordered}, nobs={self.nobs})"
        )


# --------------------------------------------------------------------------
# itsample


# --------------------------------------------------------------------------
# merging (SamplingReduction.jl)


def _merge_into(target: ReservoirSampler, samplers) -> None:
    for s in samplers:
        if not isinstance(s, ReservoirSampler):
            raise TypeError(f"can only merge ReservoirSampler objects, got {type(s).__name__}")
    method, n = target.method, target.n
    if not method.replace:
        raise NotImplementedError(
            f"merging {method.__name__} (sampling without replacement) is not supported"
        )
    for s in samplers:
        if s.method is not method or s.n != n:
            raise ValueError("merged samplers must share the method and n")
    dtypes = {s.dtype for s in samplers if s.dtype is not None}
    if len(dtypes) > 1:
        raise ValueError(f"merged samplers have different dtypes: {sorted(map(str, dtypes))}")
    gen = target.rng
    weighted = method.weighted
    seen = sum(s.nobs for s in samplers)
    total_w = float(sum(s.total_weight for s in samplers)) if weighted else 0.0
    dtype = target.dtype if target.dtype is not None else next(iter(dtypes), None)

    def stack(vals):
        if dtype is not None and dtype != np.dtype(object):
            return np.asarray(vals, dtype=dtype)
        return _object_array(list(vals))

    if n is None:  # single element: pick one sampler's value
        live = [s for s in samplers if s.nobs > 0]
        if not live:
            target.empty()
            return
        ps = np.array([s.total_weight if weighted else s.nobs for s in live], dtype=float)
        ps = ps / ps.sum() if ps.sum() > 0 else np.full(len(live), 1 / len(live))
        pick = live[int(gen.choice(len(live), p=ps))].value()
        target._load(stack([pick]), seen, total_w)
        return

    if seen < n:
        # every sampler is still filling: refit the raw elements (exact)
        states = [s._fill_state() for s in samplers if s.nobs > 0]
        target.empty()
        for vals, w in states:
            target.fit(vals, w)
        return

    ps = np.array([s.total_weight if weighted else s.nobs for s in samplers], dtype=float)
    if ps.sum() <= 0:
        ps = np.array([s.nobs for s in samplers], dtype=float)
    ns = gen.multinomial(n, ps / ps.sum())
    parts = []
    for s, k in zip(samplers, ns):
        if k:
            v = s.value()  # n elements (resampled to n if s saw fewer)
            parts.append(v[gen.choice(len(v), int(k), replace=False)])
    target._load(np.concatenate(parts), seen, total_w)


# --------------------------------------------------------------------------
# StreamSampler (AlgD / AlgORDSWR over a stream of known length)


def _indexable(it: Any) -> bool:
    """Positional access: ndarrays and Sequences (list, tuple, range, ...); not dicts/sets."""
    return isinstance(it, (np.ndarray, Sequence)) and not isinstance(it, (str, bytes))


def _known_length(it: Any) -> bool:
    """Julia's IteratorSize != SizeUnknown: anything with a length that is not a
    one-shot iterator."""
    return isinstance(it, (np.ndarray, Sized)) and not isinstance(it, Iterator)


def _object_array(items: list) -> np.ndarray:
    """1-D object array of the items themselves (tuples are not split into rows)."""
    return np.fromiter(items, dtype=object, count=len(items))


class StreamSampler:
    """Sequential sample of `n` elements from a stream of known length `N`.

    StreamSampler(iterable, n, N=None, method=AlgD, *, rng=None)

    Iterating yields the sampled elements in stream order, in one pass and
    O(1) memory. AlgD samples without replacement (min(n, N) elements),
    AlgORDSWR with replacement (n elements). `N` defaults to len(iterable).
    ndarrays and Sequences are indexed directly; other iterables are walked.
    """

    CHUNK = 1 << 16

    def __init__(self, iterable: Iterable[Any], n: int, N: int | None = None, method: Any = AlgD,
                 *, rng: Any = None) -> None:
        alg = _resolve(method)
        if alg not in (AlgD, AlgORDSWR):
            raise ValueError(f"StreamSampler supports AlgD and AlgORDSWR, got {alg.__name__}")
        if N is None:
            try:
                N = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                raise TypeError("N is required when the iterable has no len()") from None
        self.iterable = iterable
        self.method = alg
        self.N = operator.index(N)
        n = operator.index(n)
        if n < 0 or self.N < 0:
            raise ValueError("n and N must be non-negative")
        self.rng = _as_rng(rng)
        self._indices = _core.SeqIndices(self.N, n, alg is AlgORDSWR, self.rng)
        self._used = False

    def __len__(self) -> int:
        return self._indices.n

    def _start(self) -> None:
        if self._used:
            raise RuntimeError("a StreamSampler can be iterated only once")
        self._used = True

    def _index_chunks(self) -> Iterator[np.ndarray]:
        while self._indices.remaining:
            yield self._indices.take(self.CHUNK)

    def _walk(self) -> Iterator[Any]:
        """Generic iterables: skip ahead with islice, repeat on duplicate indices."""
        it = iter(self.iterable)
        pos, el = -1, None
        for chunk in self._index_chunks():
            for idx in chunk.tolist():
                if idx != pos:
                    gap = idx - pos - 1
                    if gap:
                        next(itertools.islice(it, gap, gap), None)
                    try:
                        el = next(it)
                    except StopIteration:
                        raise ValueError(
                            f"iterable has fewer than N={self.N} elements"
                        ) from None
                    pos = idx
                yield el

    def __iter__(self) -> Iterator[Any]:
        self._start()
        if _indexable(self.iterable):
            seq = self.iterable
            for chunk in self._index_chunks():
                if isinstance(seq, np.ndarray):
                    yield from seq[chunk]
                else:
                    for idx in chunk.tolist():
                        yield seq[idx]
        else:
            yield from self._walk()

    def collect(self, dtype: Any = None) -> np.ndarray:
        """All sampled elements as an array, in stream order (Julia's collect)."""
        self._start()
        it = self.iterable
        if isinstance(it, np.ndarray):
            idx = self._indices.take(self._indices.remaining)
            out = it[idx]
            return out if dtype is None else out.astype(dtype)
        if _indexable(it):
            items = [it[i] for i in self._indices.take(self._indices.remaining).tolist()]
        else:
            items = list(self._walk())
        return _object_array(items) if dtype is None else np.asarray(items, dtype=dtype)


# --------------------------------------------------------------------------
# itsample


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
    """Sample from an iterable in one pass (Julia's itsample).

    n=None returns one element (None if `it` is empty); otherwise an array of
    n elements (fewer for a short iterable without replacement). `weights` is
    a function of the element or an iterable of weights aligned with `it`.
    With ordered=True the sample keeps stream order; otherwise it is shuffled.

    Dispatch follows StreamSampling.jl: without weights, an input of known
    length (ndarray, list, range, ...) is sampled sequentially (AlgD, or
    AlgORDSWR for with-replacement methods), an iterator of unknown length
    with a reservoir (default AlgRSWRSKIP for one element, AlgL for n).
    Weighted sampling always uses a reservoir (default AlgWRSWRSKIP for one
    element, AlgAExpJ for n).
    """
    gen = _as_rng(rng)
    if n is None:
        if weights is None:
            alg = AlgRSWRSKIP if method is None else _resolve(method)
            if _known_length(it):
                size = len(it)  # type: ignore[arg-type]
                if size == 0:
                    return None
                k = int(gen.integers(size))
                if _indexable(it):
                    return it[k]  # type: ignore[index]
                return next(itertools.islice(iter(it), k, None))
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
    if size < 1:
        raise ValueError("n must be a positive integer or None")
    if weights is not None:
        alg = AlgAExpJ if method is None else _resolve(method)
        if not alg.weighted:
            raise ValueError(f"{alg.__name__} is unweighted but weights were given")
    else:
        alg = AlgL if method is None else _resolve(method)
        if alg.weighted:
            raise ValueError(f"{alg.__name__} is weighted: pass weights")
        if _known_length(it):
            seq = AlgD if alg in (AlgL, AlgR, AlgD) else AlgORDSWR
            out = StreamSampler(it, size, method=seq, rng=gen).collect(dtype)
            if not ordered:
                gen.shuffle(out)
            return out
        if not alg.reservoir:
            raise ValueError(f"{alg.__name__} needs the stream length: pass a sized iterable "
                             "or use StreamSampler(it, n, N)")
    s = _new_for(it, size, alg, dtype, ordered, gen)
    _feed(s, it, weights)
    if ordered:
        return s.ordvalue()
    out = s.value()
    gen.shuffle(out)
    return out


def itsample_parallel(
    iters: Sequence[Iterable[Any]],
    n: int,
    *,
    weights: Sequence[Callable[[Any], float] | Iterable[float]] | None = None,
    rngs: Any = None,
    max_workers: int | None = None,
    dtype: Any = None,
) -> np.ndarray:
    """Sample n elements with replacement from several iterables at once.

    Julia's itsample(rngs, iters, [wfuncs,] n): each iterable is sampled by
    its own reservoir (AlgRSWRSKIP, or AlgWRSWRSKIP with `weights`, one
    weight function or iterable per input) on a thread pool, then the
    reservoirs are merged and the result shuffled. ndarray inputs run in
    parallel (the C core releases the GIL).

    rngs: one Generator per iterable, or a seed / Generator from which
    independent generators are spawned.
    """
    iters = list(iters)
    k = len(iters)
    if k == 0:
        raise ValueError("itsample_parallel needs at least one iterable")
    size = operator.index(n)
    if size < 1:
        raise ValueError("n must be a positive integer")
    if weights is not None:
        weights = list(weights)
        if len(weights) != k:
            raise ValueError("weights must have one entry per iterable")
    if isinstance(rngs, (list, tuple)):
        if len(rngs) != k:
            raise ValueError("rngs must have one generator per iterable")
        gens = [_as_rng(g) for g in rngs]
    else:
        gens = _as_rng(rngs).spawn(k)
    if dtype is None:
        dtype = (np.result_type(*iters) if all(isinstance(it, np.ndarray) for it in iters)
                 else object)
    alg = AlgWRSWRSKIP if weights is not None else AlgRSWRSKIP

    def work(i: int) -> ReservoirSampler:
        s = ReservoirSampler(size, alg, dtype=dtype, rng=gens[i])
        _feed(s, iters[i], None if weights is None else weights[i])
        return s

    with ThreadPoolExecutor(max_workers=max_workers or min(k, 32)) as ex:
        samplers = list(ex.map(work, range(k)))
    out = ReservoirSampler.merged(*samplers, rng=gens[0]).value()
    gens[0].shuffle(out)
    return out
