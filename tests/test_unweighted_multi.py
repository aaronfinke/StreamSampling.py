"""Port of test/unweighted_sampling_multi_tests.jl (AlgL, AlgR, AlgRSWRSKIP x ordered),
plus checks of skips across batch boundaries, ordered output and inclusion probabilities."""

import itertools
import math
from collections import Counter

import numpy as np
import pytest
from scipy.stats import chisquare

from streamsampling import AlgL, AlgR, AlgRSWRSKIP, ReservoirSampler, itsample

A, B = 1, 10
METHODS = [AlgL, AlgR, AlgRSWRSKIP]
COMBS = [(m, o) for m in METHODS for o in (False, True)]
IDS = [f"{m.__name__}-{'ord' if o else 'unord'}" for m, o in COMBS]


def filtered(cond=lambda x: x != B + 1, hi=B + 1):
    """Julia's Iterators.filter over a:hi: length unknown."""
    return (x for x in range(A, hi + 1) if cond(x))


def assert_chisq(run, probs, seeds=(46, 47, 48)):
    """Chi-square over the outcome space, retried with independent seeds
    (see tests/test_single.py)."""
    keys = sorted(probs)
    ps = []
    for seed in seeds:
        counts = run(np.random.default_rng(seed))
        assert set(counts) <= set(keys), set(counts) - set(keys)
        obs = np.array([counts.get(k, 0) for k in keys], dtype=float)
        p = chisquare(obs, np.array([probs[k] for k in keys]) * obs.sum()).pvalue
        if p > 0.05:
            return
        ps.append(p)
    pytest.fail(f"chi-square rejected for every seed: p={ps}")


@pytest.mark.parametrize("method,ordered", COMBS, ids=IDS)
def test_basic(method, ordered):
    rep = method is AlgRSWRSKIP
    it = range(A, B + 1)
    s = itsample(it, 2, method=method, ordered=ordered)
    assert len(s) == 2 and all(A <= x <= B for x in s)

    s = itsample(np.arange(A, B + 1), 10**6, method=method, ordered=ordered)
    assert len(s) == (10**6 if rep else 10)
    assert len(np.unique(s)) == 10 and s.dtype == np.int64

    s = itsample(it, 100, method=method, ordered=ordered)
    assert len(s) == (100 if rep else 10) and len(set(s)) == 10

    s = itsample(filtered(lambda x: x < 5), 2, method=method, ordered=ordered)
    assert len(s) == 2 and all(A <= x <= B for x in s)
    s = itsample(filtered(lambda x: x < 5), 100, method=method, ordered=ordered)
    assert len(s) == (100 if rep else 4) and len(set(s)) == 4
    if ordered:
        assert list(s) == sorted(s)

    rs = ReservoirSampler(5, method, ordered=ordered)
    for x in filtered():
        rs.fit_one(x)
    assert len(rs.value()) == 5 and all(A <= x <= B for x in rs.value())
    assert rs.nobs == 10


@pytest.mark.parametrize("size", [2, 3])
@pytest.mark.parametrize("make", [lambda: range(A, B + 1), filtered], ids=["range", "filter"])
@pytest.mark.parametrize("method,ordered", COMBS, ids=IDS)
def test_chisq(method, ordered, make, size):
    reps = 10 ** (size + 2)

    def run(rng):
        counts = Counter()
        for _ in range(reps):
            s = itsample(make(), size, method=method, ordered=ordered, rng=rng)
            rng.shuffle(s)
            counts[tuple(int(x) for x in s)] += 1
        return counts

    if method is AlgRSWRSKIP:
        outcomes = list(itertools.product(range(A, B + 1), repeat=size))
    else:
        outcomes = list(itertools.permutations(range(A, B + 1), size))
    assert_chisq(run, {k: 1 / len(outcomes) for k in outcomes})


@pytest.mark.parametrize("method,ordered", COMBS, ids=IDS)
def test_chisq_batch_chunks(method, ordered):
    """fit() with random batch boundaries: skips that straddle a boundary."""
    data = np.arange(A, B + 1)

    def run(rng):
        counts = Counter()
        for _ in range(10**4):
            rs = ReservoirSampler(2, method, ordered=ordered, rng=rng)
            cuts = np.sort(rng.choice(np.arange(1, 10), size=rng.integers(0, 5), replace=False))
            for chunk in np.split(data, cuts):
                rs.fit(chunk)
            s = rs.ordvalue() if ordered else rs.value()
            rng.shuffle(s)
            counts[tuple(int(x) for x in s)] += 1
        return counts

    if method is AlgRSWRSKIP:
        outcomes = list(itertools.product(range(A, B + 1), repeat=2))
    else:
        outcomes = list(itertools.permutations(range(A, B + 1), 2))
    assert_chisq(run, {k: 1 / len(outcomes) for k in outcomes})


@pytest.mark.parametrize("method", METHODS)
def test_inclusion_long_stream(method):
    """n=100 of N=5000 in random batches: every element is equally likely.
    Exercises the AlgL skip and, for RSWRSKIP, choose() with k > 4."""
    N, n = 5000, 100
    data = np.arange(N)
    buckets = 50  # elements grouped by data // 100

    def run(rng):
        counts = Counter()
        for _ in range(200):
            rs = ReservoirSampler(n, method, rng=rng)
            cuts = np.sort(rng.choice(np.arange(1, N), size=20, replace=False))
            for chunk in np.split(data, cuts):
                rs.fit(chunk)
            v = rs.value()
            if method is not AlgRSWRSKIP:
                assert len(np.unique(v)) == n
            counts.update((v // (N // buckets)).tolist())
        return counts

    assert_chisq(run, {b: 1 / buckets for b in range(buckets)})


@pytest.mark.parametrize("method", METHODS)
def test_ordvalue_is_stream_order(method):
    rng = np.random.default_rng(3)
    data = np.arange(20_000)
    rs = ReservoirSampler(500, method, ordered=True, rng=rng)
    for chunk in np.array_split(data, 37):
        rs.fit(chunk)
    o = rs.ordvalue()
    d = np.diff(o)
    assert np.all(d >= 0) if method is AlgRSWRSKIP else np.all(d > 0)
    assert sorted(rs.value().tolist()) == o.tolist()


@pytest.mark.parametrize("method", METHODS)
def test_ordvalue_after_empty(method):
    """Julia's empty! leaves `ord` stale, so ordvalue() after a refit can be out of
    order there; here the fill phase rewrites it."""
    rs = ReservoirSampler(50, method, ordered=True, rng=4)
    rs.fit(np.arange(10_000))
    rs.empty()
    rs.fit(np.arange(100, 0, -1))  # descending stream
    o = rs.ordvalue()
    assert np.all(np.diff(o) <= 0)


@pytest.mark.parametrize("method,ordered", COMBS, ids=IDS)
def test_fewer_than_n(method, ordered):
    rs = ReservoirSampler(1000, method, ordered=ordered, rng=5)
    rs.fit([7, 8, 9])
    for v in [rs.value()] + ([rs.ordvalue()] if ordered else []):
        if method is AlgRSWRSKIP:
            assert len(v) == 1000 and set(v.tolist()) <= {7, 8, 9}
        else:
            assert v.tolist() == [7, 8, 9]
    if ordered:
        assert np.all(np.diff(rs.ordvalue()) >= 0)


def test_empty_multi():
    """empty_tests.jl, multi-element part."""
    for m in METHODS:
        rs = ReservoirSampler(1, m)
        rs.fit_one(1)
        rs.empty()
        assert len(rs.value()) == 0 and rs.nobs == 0
    with pytest.raises(ValueError, match="ordered"):
        ReservoirSampler(3, AlgL).ordvalue()


def test_objects_and_rows():
    objs = [{"i": i} for i in range(1000)]
    for m in METHODS:
        v = ReservoirSampler(10, m, ordered=True, rng=6).fit(objs).ordvalue()
        assert v.dtype == object and [d["i"] for d in v] == sorted(d["i"] for d in v)
    rows = np.arange(2000).reshape(1000, 2)
    v = ReservoirSampler(10, AlgL, rng=6).fit(rows).value()
    assert v.shape == (10, 2) and np.all(v[:, 1] == v[:, 0] + 1)


def test_weights_rejected():
    with pytest.raises(ValueError, match="unweighted"):
        ReservoirSampler(3, AlgR).fit([1, 2], [1.0, 1.0])
    with pytest.raises(ValueError, match="weighted"):
        itsample(range(10), 3, method="WRSWRSKIP")


def test_huge_skip_no_overflow():
    """A long AlgL stream makes skips enormous; nothing may overflow or loop."""
    rs = ReservoirSampler(2, AlgL, rng=7)
    data = np.arange(10**6)
    for _ in range(50):
        rs.fit(data)
    assert rs.nobs == 50 * 10**6
    assert math.isfinite(float(rs.value()[0]))
