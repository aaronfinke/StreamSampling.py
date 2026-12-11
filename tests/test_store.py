"""Value store, dtype handling, argument errors, refcounts and threading."""

import gc
import sys
import threading

import numpy as np
import pytest

from streamsampling import AlgD, AlgL, ReservoirSampler, itsample


def test_dtype_inference_numeric():
    rs = ReservoirSampler(rng=0).fit([1, 2, 3])
    assert rs.dtype == np.int64
    assert isinstance(rs.value(), np.int64)


def test_dtype_explicit_and_same_kind_cast():
    rs = ReservoirSampler(dtype=np.float32, rng=0).fit(np.arange(5, dtype=np.float64))
    assert rs.dtype == np.float32
    with pytest.raises(TypeError, match="same_kind"):
        ReservoirSampler(dtype=np.int64).fit([1.5])
    with pytest.raises(TypeError, match="same_kind"):
        ReservoirSampler(dtype=np.int64).fit(np.array([1.5]))


def test_strings_inferred_as_objects():
    rs = ReservoirSampler(rng=0).fit(["a"])
    rs.fit(["much longer string"] * 50)
    assert rs.dtype == np.dtype(object)
    assert rs.value() in ("a", "much longer string")


def test_fixed_width_strings_when_explicit():
    rs = ReservoirSampler(dtype="U3", rng=0).fit(["abc", "def"])
    assert rs.value() in ("abc", "def")


def test_ragged_falls_back_to_object():
    rs = ReservoirSampler(rng=0).fit(["a", (1, 2), 3.0])
    assert rs.dtype == np.dtype(object)
    rs = ReservoirSampler(rng=0).fit_one((1, (2, 3)))
    assert rs.value() == (1, (2, 3))


def test_rows_as_elements():
    data = np.arange(20).reshape(10, 2)
    rs = ReservoirSampler(rng=0).fit(data)
    v = rs.value()
    assert v.shape == (2,) and v[1] == v[0] + 1
    rs.fit_one([100, 101])
    with pytest.raises(ValueError, match="shape"):
        rs.fit(np.arange(3))
    with pytest.raises(ValueError, match="shape"):
        rs.fit_one([1, 2, 3])


def test_structured_dtype():
    dt = np.dtype([("a", "i4"), ("b", "f8")])
    rs = ReservoirSampler(dtype=dt, rng=0).fit([(1, 2.0), (3, 4.0)])
    assert rs.value().dtype == dt
    rs.fit_one((5, 6.0))


def test_datetime_from_strings():
    rs = ReservoirSampler(dtype="datetime64[D]", rng=0).fit(["2024-01-01", "2024-01-02"])
    assert rs.value().dtype == np.dtype("datetime64[D]")


def test_rejected_dtypes():
    with pytest.raises(TypeError):
        ReservoirSampler(dtype=[("a", object), ("b", "i4")])
    with pytest.raises(TypeError):
        ReservoirSampler(dtype=("f8", (3,)))


def test_batch_requires_sequence():
    with pytest.raises(ValueError, match="fit_one"):
        ReservoirSampler().fit(5)


def test_argument_errors():
    with pytest.raises(ValueError, match="unweighted"):
        ReservoirSampler().fit([1], [1.0])
    with pytest.raises(TypeError, match="weighted"):
        ReservoirSampler(method="WRSWRSKIP").fit([1])
    with pytest.raises(ValueError, match="weights"):
        ReservoirSampler(method="WRSWRSKIP").fit([1, 2], [1.0])
    with pytest.raises(ValueError, match="single-element"):
        ReservoirSampler(method="ARes")
    with pytest.raises(ValueError, match="unknown sampling method"):
        ReservoirSampler(method="nope")
    with pytest.raises(ValueError, match="stream algorithm"):
        ReservoirSampler(3, AlgD)
    with pytest.raises(ValueError, match="positive"):
        ReservoirSampler(0, AlgL)
    with pytest.raises(TypeError, match="RandomState"):
        ReservoirSampler(rng=np.random.RandomState(0))


def test_rng_forms():
    for rng in (None, 1, np.random.SeedSequence(1), np.random.PCG64(1), np.random.default_rng(1)):
        ReservoirSampler(rng=rng).fit(np.arange(10))
    g = np.random.default_rng(7)
    assert ReservoirSampler(rng=g).rng is g


def test_seed_reproducible():
    a = [ReservoirSampler(rng=11).fit(np.arange(1000)).value() for _ in range(2)]
    assert a[0] == a[1]


def test_object_refcounts():
    x = object()
    before = sys.getrefcount(x)
    rs = ReservoirSampler(dtype=object, rng=0)
    for _ in range(500):
        rs.fit([x] * 30)
        rs.fit_one(x)
        rs.fit(np.array([x] * 30, dtype=object))
    assert rs.value() is x
    rs.empty()
    assert sys.getrefcount(x) == before
    rs.fit_one(x)
    del rs
    gc.collect()
    assert sys.getrefcount(x) == before


def test_gc_cycle_collected():
    class Holder:
        pass

    h = Holder()
    rs = ReservoirSampler(dtype=object, rng=0)
    rs.fit_one(h)
    h.rs = rs  # cycle: sampler -> h -> sampler
    import weakref

    ref = weakref.ref(rs)
    del rs, h
    gc.collect()
    assert ref() is None


def test_reentrant_fit_rejected():
    rs = ReservoirSampler(dtype=object, rng=0)
    errors = []

    class Evil:
        def __del__(self):
            try:
                rs.fit_one(1)
            except RuntimeError as e:
                errors.append(e)

    rs.fit_one(Evil())
    rs.fit([2] * 1000)  # replacing Evil runs __del__ inside fit
    assert errors and "in use" in str(errors[0])


def test_threads_share_generator():
    gen = np.random.default_rng(0)
    data = np.arange(200_000)
    out = []

    def work():
        for _ in range(20):
            out.append(int(ReservoirSampler(rng=gen).fit(data).value()))

    ts = [threading.Thread(target=work) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(out) == 80 and all(0 <= v < 200_000 for v in out)


def test_itsample_returns_python_objects_for_iterables():
    v = itsample(iter(["x", "y"]), rng=0)
    assert v in ("x", "y") and type(v) is str
    v = itsample(np.arange(5), rng=0)
    assert isinstance(v, np.integer)
    v = itsample(iter(range(5)), dtype=np.int32, rng=0)
    assert isinstance(v, np.int32)


@pytest.mark.parametrize("method", ["R", "L", "RSWRSKIP", "ARes", "AExpJ", "WRSWRSKIP"])
@pytest.mark.parametrize("ordered", [False, True])
def test_object_refcounts_multi(method, ordered):
    """Swap loops and fill resampling move object references between slots."""
    xs = [object() for _ in range(5)]
    batch = xs * 40
    before = [sys.getrefcount(x) for x in xs]
    rs = ReservoirSampler(50, method, ordered=ordered, dtype=object, rng=0)
    w = method in ("ARes", "AExpJ", "WRSWRSKIP")
    for _ in range(200):
        rs.fit(batch, np.ones(len(batch)) if w else None)
        rs.fit_one(xs[0], 1.0 if w else None)
    v = rs.ordvalue() if ordered else rs.value()
    assert len(v) == 50
    del v
    rs.empty()
    assert [sys.getrefcount(x) for x in xs] == before
    rs.fit(batch[:10], np.ones(10) if w else None)  # nobs < n
    rs.value()
    del rs
    gc.collect()
    assert [sys.getrefcount(x) for x in xs] == before
