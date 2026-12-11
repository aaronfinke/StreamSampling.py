"""AlgD / AlgORDSWR (SeqSampleIter / SeqSampleIterWR), StreamSampler and itsample dispatch."""

import itertools
import math
from collections import Counter

import numpy as np
import pytest
from scipy.stats import chisquare

from streamsampling import AlgD, AlgL, AlgORDSWR, AlgR, AlgRSWRSKIP, StreamSampler, itsample
from streamsampling import _core


def assert_chisq(run, probs, seeds=(31, 32, 33)):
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


# ---------------------------------------------------------------- index generators


@pytest.mark.parametrize("N,n", [(10, 3), (12, 1), (8, 7), (20, 2)])
def test_algd_uniform_subsets(N, n):
    subsets = list(itertools.combinations(range(N), n))

    def run(rng):
        counts = Counter()
        for _ in range(max(30 * len(subsets), 5000)):
            idx = _core.SeqIndices(N, n, False, rng).take(n)
            assert np.all(np.diff(idx) > 0)
            counts[tuple(idx.tolist())] += 1
        return counts

    assert_chisq(run, {s: 1 / len(subsets) for s in subsets})


def test_ordswr_sorted_iid():
    N, n = 5, 3
    outs = list(itertools.combinations_with_replacement(range(N), n))
    # P(sorted tuple) = multinomial(n; multiplicities) / N^n
    probs = {o: math.factorial(n) / math.prod(math.factorial(c) for c in Counter(o).values()) / N**n
             for o in outs}

    def run(rng):
        counts = Counter()
        for _ in range(20_000):
            idx = _core.SeqIndices(N, n, True, rng).take(n)
            assert np.all(np.diff(idx) >= 0)
            counts[tuple(idx.tolist())] += 1
        return counts

    assert_chisq(run, probs)


@pytest.mark.parametrize("replace", [False, True])
def test_large_stream_inclusion(replace):
    """N = 10^6, n = 1000: indices spread uniformly (chi-square over 100 buckets)."""
    N, n = 10**6, 1000

    def run(rng):
        counts = Counter()
        for _ in range(50):
            q = _core.SeqIndices(N, n, replace, rng)
            idx = np.concatenate([q.take(300), q.take(10**6)])  # chunked
            assert len(idx) == n and idx.min() >= 0 and idx.max() < N
            assert np.all(np.diff(idx) >= (0 if replace else 1))
            counts.update((idx // (N // 100)).tolist())
        return counts

    assert_chisq(run, {b: 0.01 for b in range(100)})


def test_index_edge_cases():
    g = np.random.default_rng(0)
    assert _core.SeqIndices(10, 10, False, g).take(99).tolist() == list(range(10))
    assert len(_core.SeqIndices(5, 9, False, g).take(99)) == 5          # AlgD caps at N
    assert len(_core.SeqIndices(5, 9, True, g).take(99)) == 9           # ORDSWR does not
    assert len(_core.SeqIndices(5, 0, False, g).take(9)) == 0
    assert len(_core.SeqIndices(0, 4, False, g).take(9)) == 0
    with pytest.raises(ValueError):
        _core.SeqIndices(0, 4, True, g)
    big = _core.SeqIndices(10**15, 4, False, g).take(9)
    assert len(big) == 4 and big.max() < 10**15


# ---------------------------------------------------------------- StreamSampler


@pytest.mark.parametrize("method", [AlgD, AlgORDSWR, "D", "ORDSWR"])
def test_stream_sampler_sources(method):
    data = list(range(1000))
    for src, N in [(np.arange(1000), None), (data, None), (tuple(data), None), (range(1000), None),
                   (iter(data), 1000), ((x for x in data), 1000)]:
        ss = StreamSampler(src, 20, N, method, rng=1)
        assert len(ss) == 20
        out = list(ss)
        assert len(out) == 20 and all(0 <= x < 1000 for x in out)
        assert out == sorted(out)
        with pytest.raises(RuntimeError, match="once"):
            list(ss)


def test_stream_sampler_same_indices_any_source():
    """Same seed, same indices, whatever the source type."""
    srcs = [np.arange(500), list(range(500)), range(500), iter(range(500))]
    outs = [StreamSampler(s, 30, 500, AlgORDSWR, rng=5).collect().tolist() for s in srcs]
    assert all(o == outs[0] for o in outs)


def test_stream_sampler_chunk_boundaries(monkeypatch):
    monkeypatch.setattr(StreamSampler, "CHUNK", 7)
    out = list(StreamSampler(iter(range(10_000)), 100, 10_000, AlgORDSWR, rng=3))
    assert len(out) == 100 and out == sorted(out)
    out = list(StreamSampler(np.arange(10_000), 100, method=AlgD, rng=3))
    assert len(set(out)) == 100


def test_stream_sampler_objects_and_errors():
    pairs = [(i, str(i)) for i in range(50)]
    out = StreamSampler(pairs, 5, rng=0).collect()
    assert out.dtype == object and out.shape == (5,) and all(isinstance(t, tuple) for t in out)
    with pytest.raises(ValueError, match="fewer than N"):
        list(StreamSampler(iter(range(5)), 3, 100, rng=0))
    with pytest.raises(TypeError, match="N is required"):
        StreamSampler(iter(range(5)), 3)
    with pytest.raises(ValueError, match="AlgD and AlgORDSWR"):
        StreamSampler(range(5), 3, method=AlgL)
    assert StreamSampler(range(5), 3, rng=0).collect(dtype=np.int32).dtype == np.int32


# ---------------------------------------------------------------- itsample dispatch


def test_itsample_known_length_is_sequential():
    """A reservoir would have to touch 10^15 elements; AlgD/AlgORDSWR only n."""
    for m in (None, AlgL, AlgR, AlgD):
        s = itsample(range(10**15), 5, method=m, ordered=True, rng=0)
        assert len(s) == 5 and np.all(np.diff(s.astype(np.int64)) > 0)
    s = itsample(range(10**15), 5, method=AlgRSWRSKIP, rng=0)
    assert len(s) == 5
    assert itsample(range(10**15), rng=0) < 10**15


def test_itsample_unknown_length_needs_reservoir():
    with pytest.raises(ValueError, match="stream length"):
        itsample(iter(range(10)), 3, method=AlgD)
    s = itsample(iter(range(10)), 3, rng=0)  # AlgL reservoir
    assert len(set(s)) == 3


def test_itsample_sized_non_sequences():
    d = {f"k{i}": i for i in range(20)}
    assert itsample(d, rng=0) in d
    s = itsample(d, 5, rng=0)
    assert len(set(s)) == 5 and all(k in d for k in s)
    st = set(range(100, 120))
    assert itsample(st, rng=1) in st
    assert set(itsample(st, 30, rng=1)) == st  # n > N without replacement: all of them


@pytest.mark.parametrize("ordered", [False, True])
def test_itsample_known_length_chisq(ordered):
    """Shuffled pairs from a list (AlgD path) are uniform over ordered pairs."""
    outs = list(itertools.permutations(range(8), 2))

    def run(rng):
        counts = Counter()
        for _ in range(20_000):
            s = itsample(list(range(8)), 2, ordered=ordered, rng=rng)
            if ordered:
                assert s[0] < s[1]
            rng.shuffle(s)
            counts[tuple(s.tolist())] += 1
        return counts

    assert_chisq(run, {o: 1 / len(outs) for o in outs})


def test_itsample_returns():
    assert itsample(np.arange(10), 3, rng=0).dtype == np.arange(1).dtype
    assert itsample(list(range(10)), 3, rng=0).dtype == object
    assert itsample(list(range(10)), 3, dtype=np.int16, rng=0).dtype == np.int16
    assert len(itsample(np.arange(4), 10, rng=0)) == 4
    assert len(itsample(np.arange(4), 10, method=AlgRSWRSKIP, rng=0)) == 10
    assert itsample([], 3, rng=0).shape == (0,)
