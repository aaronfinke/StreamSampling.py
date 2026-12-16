"""Ports of test/unweighted_sampling_single_tests.jl and weighted_sampling_single_tests.jl,
plus batch-path checks the Julia suite has no counterpart for."""

from collections import Counter

import numpy as np
import pytest
from scipy.stats import chisquare

from streamsampling import AlgRSWRSKIP, AlgWRSWRSKIP, ReservoirSampler, itsample

A, B = 1, 100
REPS = 10_000


def filtered(a=A, b=B):
    """Julia's Iterators.filter(x -> x != b+1, a:b+1): unknown length."""
    return (x for x in range(a, b + 2) if x != b + 1)


def chisq_p(counts: Counter, probs: dict) -> float:
    keys = sorted(probs)
    obs = np.array([counts.get(k, 0) for k in keys], dtype=float)
    exp = np.array([probs[k] for k in keys]) * obs.sum()
    return chisquare(obs, exp).pvalue


def assert_dist(sample_counts, probs, seeds=(43, 44, 45)):
    """Chi-square goodness of fit, retried with independent seeds: a correct
    sampler fails one seed 5% of the time, all three ~1e-4; a biased one fails all."""
    ps = []
    for seed in seeds:
        p = chisq_p(sample_counts(np.random.default_rng(seed)), probs)
        if p > 0.05:
            return
        ps.append(p)
    pytest.fail(f"chi-square rejected for every seed: p={ps}")


UNIFORM = {k: 1 / 100 for k in range(A, B + 1)}
WEIGHTED = {k: (1.0 if k <= 50 else 2.0) / 150 for k in range(A, B + 1)}


def wv2(el):
    return 1.0 if el <= 50 else 2.0


# ---------------------------------------------------------------- unweighted


@pytest.mark.parametrize("method", [AlgRSWRSKIP, AlgRSWRSKIP(), "RSWRSKIP", "algrswrskip"])
def test_unweighted_basic(method):
    z = itsample(range(A, B + 1), method=method)
    assert A <= z <= B
    z = itsample(filtered(), method=method)
    assert A <= z <= B

    rs = ReservoirSampler(method=method)
    for x in filtered():
        rs.fit_one(x)
    assert A <= rs.value() <= B
    assert rs.nobs == 100


@pytest.mark.parametrize("make", [lambda: range(A, B + 1), filtered], ids=["range", "filter"])
def test_unweighted_chisq(make):
    assert_dist(lambda rng: Counter(itsample(make(), rng=rng) for _ in range(REPS)), UNIFORM)


def test_unweighted_fit_one_chisq():
    def run(rng):
        counts = Counter()
        for _ in range(REPS):
            rs = ReservoirSampler(rng=rng)
            for x in range(A, B + 1):
                rs.fit_one(x)
            counts[int(rs.value())] += 1
        return counts

    assert_dist(run, UNIFORM)


def test_unweighted_random_chunking_chisq():
    """Skips that straddle batch boundaries must not bias the sample."""
    data = np.arange(A, B + 1)

    def run(rng):
        counts = Counter()
        for _ in range(REPS):
            rs = ReservoirSampler(rng=rng)
            cuts = np.sort(rng.choice(np.arange(1, 100), size=rng.integers(0, 8), replace=False))
            for chunk in np.split(data, cuts):
                rs.fit(chunk)
            assert rs.nobs == 100
            counts[int(rs.value())] += 1
        return counts

    assert_dist(run, UNIFORM)


def test_unweighted_large_batch_nogil():
    """Batches above the GIL-release threshold give a uniform pick too."""
    data = np.arange(10_000) % 10
    assert_dist(
        lambda rng: Counter(int(ReservoirSampler(rng=rng).fit(data).value()) for _ in range(5_000)),
        {k: 0.1 for k in range(10)},
    )


# ---------------------------------------------------------------- weighted


@pytest.mark.parametrize("method", [AlgWRSWRSKIP, "WRSWRSKIP"])
def test_weighted_basic(method):
    wv = lambda el: 1.0  # noqa: E731
    z = itsample(range(A, B + 1), weights=wv, method=method)
    assert A <= z <= B
    z = itsample(filtered(), weights=wv, method=method)
    assert A <= z <= B

    rs = ReservoirSampler(method=method)
    for x in filtered():
        rs.fit_one(x, wv(x))
    assert A <= rs.value() <= B
    assert rs.nobs == 100


@pytest.mark.parametrize("make", [lambda: range(A, B + 1), filtered], ids=["range", "filter"])
def test_weighted_chisq(make):
    assert_dist(
        lambda rng: Counter(itsample(make(), weights=wv2, rng=rng) for _ in range(REPS)), WEIGHTED
    )


def test_weighted_array_weights_chunking_chisq():
    data = np.arange(A, B + 1)
    w = np.where(data <= 50, 1.0, 2.0)

    def run(rng):
        counts = Counter()
        for _ in range(REPS):
            rs = ReservoirSampler(method=AlgWRSWRSKIP, rng=rng)
            cuts = np.sort(rng.choice(np.arange(1, 100), size=rng.integers(0, 8), replace=False))
            for vc, wc in zip(np.split(data, cuts), np.split(w, cuts)):
                rs.fit(vc, wc)
            counts[int(rs.value())] += 1
        return counts

    assert_dist(run, WEIGHTED)


def test_weighted_iterable_weights():
    it = lambda: iter(range(A, B + 1))  # noqa: E731
    wlist = [wv2(x) for x in range(A, B + 1)]
    assert_dist(
        lambda rng: Counter(itsample(it(), weights=iter(wlist), rng=rng) for _ in range(REPS)),
        WEIGHTED,
    )
    with pytest.raises(ValueError, match="shorter"):
        itsample(it(), weights=[1.0] * 10)
    with pytest.raises(ValueError, match="longer"):
        itsample(it(), weights=[1.0] * 101)


# ---------------------------------------------------------------- empty (empty_tests.jl)


def test_empty_single():
    rs = ReservoirSampler(method=AlgRSWRSKIP)
    rs.fit_one(1)
    assert rs.empty() is rs
    assert rs.value() is None and rs.nobs == 0
    rs = ReservoirSampler(method=AlgWRSWRSKIP)
    rs.fit_one(1, 1.0)
    rs.empty()
    assert rs.value() is None


def test_empty_stream():
    assert itsample(iter([])) is None
    assert itsample([]) is None
    assert itsample(iter([]), weights=lambda x: 1.0) is None
    assert ReservoirSampler().fit(np.array([], dtype=int)).value() is None
