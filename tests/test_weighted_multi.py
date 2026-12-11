"""Port of test/weighted_sampling_multi_tests.jl (AlgAExpJ, AlgARes, AlgWRSWRSKIP x ordered),
plus checks of the choose() tail, heap replacement, zero weights and resample paths."""

import itertools
from collections import Counter

import numpy as np
import pytest
from scipy.stats import chisquare

from streamsampling import AlgAExpJ, AlgARes, AlgWRSWRSKIP, ReservoirSampler, itsample

A, B = 1, 10


def weight(el):
    return 1.0


def weight2(el):
    return 1.0 if el <= 5 else 2.0


def prob_replace(k):
    num = 1
    for x in k:
        num *= 1 if x <= 5 else 2
    return num / 15 ** len(k)


def prob_no_replace_shuffled(k):
    """Successive-sampling probability of tuple k, averaged over its orderings
    (the test shuffles each sample). Julia's prob_no_replace hard-codes the
    one size-2 case where the orderings differ (9/910)."""
    total = 0.0
    perms = list(itertools.permutations(k))
    for perm in perms:
        num, den, m = 1.0, 1.0, 0.0
        for x in perm:
            v = 1 if x <= 5 else 2
            num *= v
            den *= 15 - m
            m += v
        total += num / den
    return total / len(perms)


METHODS = [AlgAExpJ, AlgARes, AlgWRSWRSKIP]
COMBS = [(m, o) for m in METHODS for o in (False, True)]
IDS = [f"{m.__name__}-{'ord' if o else 'unord'}" for m, o in COMBS]


def filtered():
    return (x for x in range(A, B + 2) if x != B + 1)


def assert_chisq(run, probs, seeds=(41, 42, 43)):
    """Chi-square over the full outcome space, retried with independent seeds
    (see tests/test_single.py)."""
    keys = sorted(probs)
    ps = []
    for seed in seeds:
        counts = run(np.random.default_rng(seed))
        assert set(counts) <= set(keys)
        obs = np.array([counts.get(k, 0) for k in keys], dtype=float)
        p = chisquare(obs, np.array([probs[k] for k in keys]) * obs.sum()).pvalue
        if p > 0.05:
            return
        ps.append(p)
    pytest.fail(f"chi-square rejected for every seed: p={ps}")


@pytest.mark.parametrize("method,ordered", COMBS, ids=IDS)
def test_basic(method, ordered):
    rep = method is AlgWRSWRSKIP
    it = range(A, B + 1)
    s = itsample(it, 2, weights=weight, method=method, ordered=ordered)
    assert len(s) == 2 and all(A <= x <= B for x in s)
    s = itsample(np.arange(A, B + 1), 10**6, weights=np.ones(10), method=method, ordered=ordered)
    assert len(s) == (10**6 if rep else 10)
    assert len(np.unique(s)) == 10 and s.dtype == np.int64
    s = itsample(it, 100, weights=weight, method=method, ordered=ordered)
    assert len(s) == (100 if rep else 10) and len(set(s)) == 10

    s = itsample((x for x in it if x < 5), 2, weights=weight, method=method, ordered=ordered)
    assert len(s) == 2 and all(A <= x <= B for x in s)
    s = itsample((x for x in it if x < 5), 100, weights=weight, method=method, ordered=ordered)
    assert len(s) == (100 if rep else 4) and len(set(s)) == 4
    if ordered:
        assert list(s) == sorted(s)

    rs = ReservoirSampler(5, method, ordered=ordered)
    for x in filtered():
        rs.fit_one(x, weight(x))
    assert len(rs.value()) == 5 and all(A <= x <= B for x in rs.value())
    assert rs.nobs == 10 and rs.total_weight == 10.0


def test_default_weighted_method_is_aexpj():
    s = itsample(range(10), 3, weights=weight)
    assert len(s) == 3 and len(set(s)) == 3


@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize("make", [lambda: range(A, B + 1), filtered], ids=["range", "filter"])
@pytest.mark.parametrize("method,ordered", COMBS, ids=IDS)
def test_chisq(method, ordered, make, size):
    reps = 10 ** (size + 3)

    def run(rng):
        counts = Counter()
        for _ in range(reps):
            s = itsample(make(), size, weights=weight2, method=method, ordered=ordered, rng=rng)
            rng.shuffle(s)
            counts[tuple(int(v) for v in s)] += 1
        return counts

    if method is AlgWRSWRSKIP:
        probs = {k: prob_replace(k) for k in itertools.product(range(A, B + 1), repeat=size)}
    else:
        probs = {k: prob_no_replace_shuffled(k) for k in itertools.permutations(range(A, B + 1), size)}
    assert abs(sum(probs.values()) - 1) < 1e-12
    assert_chisq(run, probs)


def test_chisq_batch_chunks():
    """Same as above through fit() with random batch boundaries."""
    data = np.arange(A, B + 1)
    w = np.where(data <= 5, 1.0, 2.0)

    def run(rng):
        counts = Counter()
        for _ in range(10**5):
            rs = ReservoirSampler(2, AlgWRSWRSKIP, rng=rng)
            cuts = np.sort(rng.choice(np.arange(1, 10), size=rng.integers(0, 4), replace=False))
            for vc, wc in zip(np.split(data, cuts), np.split(w, cuts)):
                rs.fit(vc, wc)
            v = rs.value()
            rng.shuffle(v)
            counts[tuple(int(x) for x in v)] += 1
        return counts

    outcomes = itertools.product(range(A, B + 1), repeat=2)
    assert_chisq(run, {k: prob_replace(k) for k in outcomes})


def test_marginals_large_reservoir():
    """n=200 from 2000 elements: many replacements take k > 4 slots, so the
    pmf-recurrence tail of choose() is used. Every slot is an iid draw, so the
    pooled slot counts follow the weight distribution."""
    m, n = 2000, 200
    data = np.arange(m)
    w = 1.0 + (data % 10)  # 10 weight classes
    probs = {c: (1 + c) / 55 for c in range(10)}

    def run(rng):
        counts = Counter()
        for _ in range(300):
            v = ReservoirSampler(n, AlgWRSWRSKIP, rng=rng).fit(data, w).value()
            counts.update((v % 10).tolist())
        return counts

    assert_chisq(run, probs)


def test_heavy_element_binomial_fallback():
    """One element carrying ~all the weight: n*p ~ n, (1-p)^(n-4) underflows and
    choose() draws from the binomial directly. Expected share of slots = p."""
    n = 2000
    rng = np.random.default_rng(0)
    shares = []
    for _ in range(200):
        rs = ReservoirSampler(n, AlgWRSWRSKIP, rng=rng)
        rs.fit(np.zeros(5000), np.ones(5000))
        rs.fit(np.array([1.0]), np.array([5e6]))
        shares.append(rs.value().mean())
    p = 5e6 / (5e6 + 5000)
    se = np.sqrt(p * (1 - p) / (n * 200))
    assert abs(np.mean(shares) - p) < 5 * se


def test_fewer_than_n_resampled_by_weight():
    rng = np.random.default_rng(1)
    rs = ReservoirSampler(100_000, AlgWRSWRSKIP, rng=rng)
    rs.fit([0, 1], [1.0, 3.0])
    v = rs.value()
    assert len(v) == 100_000 and abs(v.mean() - 0.75) < 0.01
    assert len(ReservoirSampler(5, AlgWRSWRSKIP).value()) == 0


def test_rows_and_objects():
    rows = np.arange(40.0).reshape(20, 2)
    v = ReservoirSampler(7, AlgWRSWRSKIP, rng=0).fit(rows, np.ones(20)).value()
    assert v.shape == (7, 2) and np.all(v[:, 1] == v[:, 0] + 1)
    objs = [("a", i) for i in range(50)]
    v = ReservoirSampler(7, AlgWRSWRSKIP, rng=0).fit(objs, np.ones(50)).value()
    assert v.dtype == object and all(isinstance(x, tuple) for x in v)


@pytest.mark.parametrize("method", METHODS)
def test_empty_multi(method):
    """empty_tests.jl, weighted multi-element part."""
    rs = ReservoirSampler(1, method)
    rs.fit_one(1, 1.0)
    rs.empty()
    assert len(rs.value()) == 0 and rs.nobs == 0 and rs.total_weight == 0.0


def test_strided_views_read_in_place():
    """arr[:, 4:6] and arr[:, 0] are consumed without a copy, and correctly."""
    m = 5000
    block = np.zeros((m, 6))
    block[:, 0] = np.where(np.arange(m) % 2 == 0, 1.0, 3.0)  # weight
    block[:, 4] = np.arange(m)                               # id
    block[:, 5] = np.arange(m) * 10.0                        # t
    rs = ReservoirSampler(1000, AlgWRSWRSKIP, dtype=np.float64, rng=0)
    rs.fit(block[:, 4:6], block[:, 0])
    v = rs.value()
    assert v.shape == (1000, 2) and np.all(v[:, 1] == v[:, 0] * 10)
    assert rs.total_weight == block[:, 0].sum()
    assert abs(np.mean(v[:, 0] % 2 == 1) - 0.75) < 0.05  # odd ids carry 3x weight
    # negative row stride
    rs = ReservoirSampler(1000, AlgWRSWRSKIP, dtype=np.float64, rng=0)
    rs.fit(block[::-1, 4:6], block[::-1, 0])
    v = rs.value()
    assert np.all(v[:, 1] == v[:, 0] * 10)


@pytest.mark.parametrize("method,ordered", [(m, o) for m in (AlgAExpJ, AlgARes) for o in (False, True)])
def test_heap_chisq_batch_chunks(method, ordered):
    data = np.arange(A, B + 1)
    w = np.where(data <= 5, 1.0, 2.0)

    def run(rng):
        counts = Counter()
        for _ in range(10**5):
            rs = ReservoirSampler(2, method, ordered=ordered, rng=rng)
            cuts = np.sort(rng.choice(np.arange(1, 10), size=rng.integers(0, 4), replace=False))
            for vc, wc in zip(np.split(data, cuts), np.split(w, cuts)):
                rs.fit(vc, wc)
            v = rs.ordvalue() if ordered else rs.value()
            rng.shuffle(v)
            counts[tuple(int(x) for x in v)] += 1
        return counts

    probs = {k: prob_no_replace_shuffled(k) for k in itertools.permutations(range(A, B + 1), 2)}
    assert_chisq(run, probs)


@pytest.mark.parametrize("method", [AlgAExpJ, AlgARes])
def test_heap_inclusion_matches_successive_sampling(method):
    """n=50 of N=2000 with 10 weight classes, against numpy's successive sampling
    (rng.choice without replacement, p=w): a two-sample chi-square on class counts."""
    from scipy.stats import chi2_contingency

    N, n = 2000, 50
    data = np.arange(N)
    w = 1.0 + (data % 10)

    def p_value(seed):
        rng = np.random.default_rng(seed)
        ours, ref = np.zeros(10), np.zeros(10)
        for _ in range(400):
            rs = ReservoirSampler(n, method, rng=rng)
            for chunk, wc in zip(np.array_split(data, 7), np.array_split(w, 7)):
                rs.fit(chunk, wc)
            v = rs.value()
            assert len(np.unique(v)) == n
            np.add.at(ours, v % 10, 1)
            np.add.at(ref, rng.choice(N, n, replace=False, p=w / w.sum()) % 10, 1)
        return chi2_contingency(np.vstack([ours, ref])).pvalue

    ps = []
    for seed in (11, 12, 13):
        p = p_value(seed)
        if p > 0.05:
            return
        ps.append(p)
    pytest.fail(f"rejected for every seed: p={ps}")


@pytest.mark.parametrize("method", [AlgAExpJ, AlgARes, AlgWRSWRSKIP])
def test_zero_weights_never_sampled_after_fill(method):
    rng = np.random.default_rng(2)
    for _ in range(200):
        rs = ReservoirSampler(5, method, rng=rng)
        rs.fit(np.arange(5), np.ones(5))                   # fill with positives
        rs.fit(np.arange(100, 1100), np.zeros(1000))       # weight 0: never taken
        rs.fit(np.arange(5, 50), np.ones(45))
        assert np.all(rs.value() < 100)


@pytest.mark.parametrize("method", [AlgAExpJ, AlgARes])
def test_heap_ordvalue_stream_order(method):
    rng = np.random.default_rng(3)
    data = np.arange(20_000)
    rs = ReservoirSampler(300, method, ordered=True, rng=rng)
    for vc, wc in zip(np.array_split(data, 13), np.array_split(1.0 + data % 3, 13)):
        rs.fit(vc, wc)
    o = rs.ordvalue()
    assert np.all(np.diff(o) > 0)
    assert sorted(rs.value().tolist()) == o.tolist()
    rs.empty()
    rs.fit(np.arange(50, 0, -1), np.ones(50))
    assert np.all(np.diff(rs.ordvalue()) < 0)


@pytest.mark.parametrize("method", [AlgAExpJ, AlgARes])
def test_heap_fewer_than_n_and_empty(method):
    rs = ReservoirSampler(100, method, ordered=True, rng=4)
    rs.fit([7, 8, 9], [1.0, 2.0, 3.0])
    assert sorted(rs.value().tolist()) == [7, 8, 9] and rs.ordvalue().tolist() == [7, 8, 9]
    assert rs.total_weight == 6.0
    rs.empty()
    assert len(rs.value()) == 0 and rs.nobs == 0 and rs.total_weight == 0.0
