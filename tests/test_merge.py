"""Port of test/merge_tests.jl and the itsample(rngs, iters, ...) parts of the multi tests,
plus fitting after a merge, merging during the fill phase, and argument checks."""

import itertools
from collections import Counter

import numpy as np
import pytest
from scipy.stats import chisquare

from streamsampling import (
    AlgL,
    AlgRSWRSKIP,
    AlgWRSWRSKIP,
    ReservoirSampler,
    itsample_parallel,
)


def assert_chisq(run, probs, seeds=(43, 44, 45)):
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


def w2(x):
    return 1.0 if x <= 5 else 2.0


def prob_replace(k):
    out = 1.0
    for x in k:
        out *= w2(x) / 15
    return out


def fit_all(s, xs, weighted):
    xs = np.asarray(list(xs))
    s.fit(xs, np.array([w2(x) for x in xs]) if weighted else None)
    return s


def shuffled_key(rng, v):
    v = np.array(v)
    rng.shuffle(v)
    return tuple(int(x) for x in v)


PAIRS = list(itertools.product(range(1, 11), repeat=2))
UNIFORM_PAIRS = {k: 1 / 100 for k in PAIRS}
WEIGHTED_PAIRS = {k: prob_replace(k) for k in PAIRS}


# ---------------------------------------------------------------- merge_tests.jl


@pytest.mark.parametrize("weighted", [False, True], ids=["RSWRSKIP", "WRSWRSKIP"])
@pytest.mark.parametrize("inplace", [False, True], ids=["merged", "merge"])
def test_merge_chisq(weighted, inplace):
    alg = AlgWRSWRSKIP if weighted else AlgRSWRSKIP

    def run(rng):
        counts = Counter()
        for _ in range(10**5 // 4):
            s1 = fit_all(ReservoirSampler(2, alg, rng=rng), range(1, 3), weighted)
            s2 = fit_all(ReservoirSampler(2, alg, rng=rng), range(3, 11), weighted)
            m = s1.merge(s2) if inplace else ReservoirSampler.merged(s1, s2)
            assert m.nobs == 10
            counts[shuffled_key(rng, m.value())] += 1
        return counts

    assert_chisq(run, WEIGHTED_PAIRS if weighted else UNIFORM_PAIRS)


def test_merge_julia_basics():
    s1 = ReservoirSampler(2, AlgRSWRSKIP).fit([1, 2])
    s2 = ReservoirSampler(2, AlgRSWRSKIP).fit(list(range(3, 11)))
    assert len(s1.merge(s2).value()) == 2
    s1 = ReservoirSampler(method=AlgRSWRSKIP).fit_one(1)
    s2 = ReservoirSampler(method=AlgRSWRSKIP).fit_one(2)
    assert s1.merge(s2).value() in (1, 2)


# ---------------------------------------------------------------- beyond Julia


@pytest.mark.parametrize("weighted", [False, True], ids=["RSWRSKIP", "WRSWRSKIP"])
def test_fit_after_merge(weighted):
    """Fresh skips after a merge: fitting the rest of the stream stays exact."""
    alg = AlgWRSWRSKIP if weighted else AlgRSWRSKIP

    def run(rng):
        counts = Counter()
        for _ in range(25_000):
            s1 = fit_all(ReservoirSampler(2, alg, rng=rng), range(1, 4), weighted)
            s2 = fit_all(ReservoirSampler(2, alg, rng=rng), range(4, 7), weighted)
            m = s1.merge(s2)
            fit_all(m, range(7, 11), weighted)
            assert m.nobs == 10
            counts[shuffled_key(rng, m.value())] += 1
        return counts

    assert_chisq(run, WEIGHTED_PAIRS if weighted else UNIFORM_PAIRS)


@pytest.mark.parametrize("weighted", [False, True], ids=["RSWRSKIP", "WRSWRSKIP"])
def test_merge_during_fill_then_fit(weighted):
    """Merged total < n: the raw fill elements are refit, so the merged sampler
    is still filling and later elements land in free slots."""
    alg = AlgWRSWRSKIP if weighted else AlgRSWRSKIP
    triples = list(itertools.product(range(1, 11), repeat=3))
    probs = {k: (np.prod([w2(x) / 15 for x in k]) if weighted else 1 / 1000) for k in triples}

    def run(rng):
        counts = Counter()
        for _ in range(30_000):
            s1 = fit_all(ReservoirSampler(3, alg, rng=rng), [1], weighted)
            s2 = fit_all(ReservoirSampler(3, alg, rng=rng), [2], weighted)
            m = ReservoirSampler.merged(s1, s2)
            assert m.nobs == 2
            fit_all(m, range(3, 11), weighted)
            counts[shuffled_key(rng, m.value())] += 1
        return counts

    assert_chisq(run, probs)


def test_merge_component_below_n():
    """One part saw fewer than n elements: each slot is still uniform over all seen."""
    def run(rng):
        counts = Counter()
        for _ in range(4000):
            s1 = ReservoirSampler(5, AlgRSWRSKIP, rng=rng).fit([1, 2])
            s2 = ReservoirSampler(5, AlgRSWRSKIP, rng=rng).fit(list(range(3, 11)))
            counts.update(ReservoirSampler.merged(s1, s2).value().tolist())
        return counts

    assert_chisq(run, {k: 0.1 for k in range(1, 11)})


@pytest.mark.parametrize("weighted", [False, True], ids=["RSWRSKIP", "WRSWRSKIP"])
def test_single_merge_chisq(weighted):
    alg = AlgWRSWRSKIP if weighted else AlgRSWRSKIP
    probs = {k: (w2(k) / 15 if weighted else 0.1) for k in range(1, 11)}

    def run(rng):
        counts = Counter()
        for _ in range(20_000):
            s1 = ReservoirSampler(method=alg, rng=rng)
            s2 = ReservoirSampler(method=alg, rng=rng)
            fit_all(s1, range(1, 4), weighted)
            fit_all(s2, range(4, 11), weighted)
            counts[int(s1.merge(s2).value())] += 1
        return counts

    assert_chisq(run, probs)


def test_merge_with_empty_samplers():
    e1 = ReservoirSampler(3, AlgRSWRSKIP, rng=0)
    e2 = ReservoirSampler(3, AlgRSWRSKIP, rng=0)
    m = ReservoirSampler.merged(e1, e2)
    assert m.nobs == 0 and len(m.value()) == 0
    full = ReservoirSampler(3, AlgRSWRSKIP, rng=0).fit(np.arange(100))
    m = ReservoirSampler.merged(e1, full)
    assert m.nobs == 100 and len(m.value()) == 3
    assert ReservoirSampler(rng=0).merge(ReservoirSampler(rng=0)).value() is None


def test_merge_objects_rows_and_ordered_inputs():
    objs = [("a", i) for i in range(50)]
    a = ReservoirSampler(4, AlgRSWRSKIP, rng=0).fit(objs[:25])
    b = ReservoirSampler(4, AlgRSWRSKIP, ordered=True, rng=0).fit(objs[25:])
    v = ReservoirSampler.merged(a, b).value()
    assert v.dtype == object and all(isinstance(t, tuple) for t in v)
    rows = np.arange(40.0).reshape(20, 2)
    a = ReservoirSampler(3, AlgWRSWRSKIP, rng=0).fit(rows[:10], np.ones(10))
    b = ReservoirSampler(3, AlgWRSWRSKIP, rng=0).fit(rows[10:], np.ones(10))
    m = a.merge(b)
    assert m.value().shape == (3, 2) and m.total_weight == 20.0


def test_merge_errors():
    with pytest.raises(NotImplementedError, match="without replacement"):
        ReservoirSampler(2, AlgL).merge(ReservoirSampler(2, AlgL))
    with pytest.raises(ValueError, match="method and n"):
        ReservoirSampler(2, AlgRSWRSKIP).merge(ReservoirSampler(3, AlgRSWRSKIP))
    with pytest.raises(ValueError, match="method and n"):
        ReservoirSampler(2, AlgRSWRSKIP).merge(ReservoirSampler(2, AlgWRSWRSKIP))
    with pytest.raises(ValueError, match="ordered"):
        o = ReservoirSampler(2, AlgRSWRSKIP, ordered=True).fit(np.arange(10))
        o.merge(ReservoirSampler(2, AlgRSWRSKIP).fit(np.arange(10)))
    with pytest.raises(ValueError, match="dtypes"):
        ReservoirSampler(2, AlgRSWRSKIP).fit(np.arange(5)).merge(
            ReservoirSampler(2, AlgRSWRSKIP).fit(np.arange(5.0)))
    with pytest.raises(TypeError):
        ReservoirSampler(2, AlgRSWRSKIP).merge([1, 2])


# ---------------------------------------------------------------- itsample_parallel


@pytest.mark.parametrize("size", [2, 3])
def test_parallel_chisq(size):
    """Julia: itsample(rngs, (1:5, 6:10), size), shuffled: uniform over 10^size."""
    outs = list(itertools.product(range(1, 11), repeat=size))

    def run(rng):
        counts = Counter()
        for _ in range(10 ** (size + 2)):
            g = rng.spawn(2)
            s = itsample_parallel([range(1, 6), range(6, 11)], size, rngs=g, max_workers=1)
            counts[shuffled_key(rng, s.astype(int))] += 1
        return counts

    assert_chisq(run, {k: 1 / len(outs) for k in outs})


def test_parallel_weighted_chisq():
    def run(rng):
        counts = Counter()
        for _ in range(2 * 10**4):
            s = itsample_parallel([range(1, 6), iter(range(6, 11))], 2,
                                  weights=[w2, w2], rngs=rng.spawn(2), max_workers=1)
            counts[shuffled_key(rng, s.astype(int))] += 1
        return counts

    assert_chisq(run, WEIGHTED_PAIRS)


def test_parallel_arrays_threads():
    arrs = [np.arange(i * 10**6, (i + 1) * 10**6) for i in range(4)]
    s = itsample_parallel(arrs, 10_000, rngs=0, max_workers=4)
    assert s.dtype == np.int64 and len(s) == 10_000
    # each quarter of the merged stream gets about a quarter of the sample
    share = np.bincount(s // 10**6, minlength=4) / 10_000
    assert np.all(np.abs(share - 0.25) < 0.03)
    w = [np.ones(10**6), np.ones(10**6) * 3, np.ones(10**6), np.ones(10**6)]
    s = itsample_parallel(arrs, 10_000, weights=w, rngs=0)
    assert abs(np.mean((s // 10**6) == 1) - 0.5) < 0.03


def test_parallel_args():
    with pytest.raises(ValueError, match="one entry per"):
        itsample_parallel([range(3), range(3)], 2, weights=[w2])
    with pytest.raises(ValueError, match="one generator per"):
        itsample_parallel([range(3), range(3)], 2, rngs=[np.random.default_rng(0)])
    g = [np.random.default_rng(1), np.random.default_rng(2)]
    a = itsample_parallel([range(10), range(10, 20)], 5, rngs=g)
    g = [np.random.default_rng(1), np.random.default_rng(2)]
    assert a.tolist() == itsample_parallel([range(10), range(10, 20)], 5, rngs=g).tolist()
    mixed = itsample_parallel([np.arange(5), ["x", "y"]], 4, rngs=0)
    assert mixed.dtype == object
