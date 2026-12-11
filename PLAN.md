# Plan: `streamsampling` — Python port of StreamSampling.jl (pure C + CPython C-API)

## Context
StreamSampling.jl (src/ in this repo, v0.7.0) offers single-pass stream and reservoir sampling. Today, using it from Python means going through juliacall: a Julia runtime, JIT warm-up, and slow Python→Julia calls for each element. The goal is a pip-installable Python package with no Julia at all. It must keep the same algorithms and API surface and run about as fast as Julia. The hot paths are pure C99 behind the CPython C-API. Everything is compiled ahead of time, with no JIT (no numba, no Cython).

Decisions (user): **separate new repo** (`~/streamsampling-py`, git init, work on a `feature/initial-port` branch, never main); **pure C + CPython C-API**.

## Performance strategy (the core idea)
Calling Python once per element costs about 50–100 ns, so a per-element `fit()` can never match Julia. Speed comes from **batch ingestion in C**:
- `fit(values, weights=None)` takes a 1-D array, or a 2-D array (each row is one element), plus an optional weights array. One C loop handles the whole batch with the GIL released.
- The skip algorithms jump indices directly within a batch: **AlgL, AlgRSWRSKIP** (`skip_k`), **AlgWRSWRSKIP** (a tight scan of the weight sum until it passes `skip_w`) and **AlgAExpJ** (`state -= w` until it reaches ≤0). Skipped elements are never copied. On numpy arrays this should match or beat Julia, which still makes one `fit!` call per element.
- `fit_one(x, w=None)` stays as the slow convenience path, for parity with Julia's `fit!`.
- Generic iterables passed to `itsample` are pulled in chunks (`np.fromiter` + `islice`, chunk size 64k) when a numeric dtype is known. Otherwise they go to the object path.

## Package layout (`~/streamsampling-py`)
```
pyproject.toml          # setuptools build backend; build-req numpy>=2.0
setup.py                # Extension(link npyrandom static lib from numpy/random/lib, include numpy/_core/include)
src/streamsampling/
  __init__.py           # public API re-exports
  _api.py               # ReservoirSampler/StreamSampler factories, itsample dispatch, merge
  _core.c               # module init, PyTypeObjects, arg parsing, buffer protocol, GIL release
  ss_rng.h              # bitgen_t extraction from np.random.Generator capsule + lock handling
  ss_store.{h,c}        # value store: fixed itemsize raw bytes (any numpy dtype incl. structured / 2-D rows) or PyObject* (dtype=object, refcounted)
  ss_unweighted.c       # AlgR, AlgL, AlgRSWRSKIP (single + multi)
  ss_weighted.c         # AlgARes, AlgAExpJ (min-heap), AlgWRSWRSKIP (single + multi)
  ss_seq.c              # AlgD (Vitter D, SeqSampleIter), AlgORDSWR (SeqSampleIterWR)
  ss_util.c             # choose() binomial inverse-CDF, sample-with/without-replacement, weighted sample, heap
tests/                  # pytest ports of test/*.jl
bench/                  # bench_vs_julia.py + bench_julia.jl
.github/workflows/      # cibuildwheel (linux/mac/win) + pytest
```

## C port: mapping from the Julia sources
Each Julia `@hybrid struct` becomes one C struct plus `fit_batch` and `fit_one`. The Mut/Immut split goes away: there is a single mutable C object.

| Julia (src/) | C |
|---|---|
| `SampleSingleAlgRSWRSKIP` (UnweightedSamplingMulti.jl:1-60) | `seen_k, skip_k`; `skip_k = ceil(seen_k/U)`; in a batch, jump straight to index `skip_k` |
| `SampleMultiAlgR` | per element: `j = bounded(1..seen_k)` |
| `SampleMultiAlgL` | `state += Exp`; `skip_k = seen_k - ceil(Exp/log1p(-exp(-state/n)))` |
| `SampleMultiAlgRSWRSKIP` | fill phase, then resample `n` with replacement (ordered → sorted indices); `choose()` + swap loop; `skip_k = ceil(seen_k/exp(-Exp/n)) - 1` |
| `SampleSingleAlgWRSWRSKIP` (WeightedSamplingSingle.jl) | `total_w, skip_w = total_w/U` |
| `SampleMultiAlgARes` | binary min-heap of `(priority, slot, ord)`. Values live in slot storage; on replace, overwrite the root's slot. `priority = -Exp/w` |
| `SampleMultiAlgAExpJ` | same heap; `compute_skip_priority`, `recompute_skip!` exactly as in WeightedSamplingMulti.jl:213-221 |
| `SampleMultiAlgWRSWRSKIP` | weighted fill, then a weighted with-replacement resample (cumulative sums + sorted uniforms, so ordered comes for free); `choose()` with `p = w/state`; `skip_w = state/q` |
| `choose(n,p,c,z)` (UnweightedSamplingMulti.jl:177) | closed-form k≤4 terms, then a pmf-recurrence inverse CDF replacing `quantile(Binomial)`; expected steps ≈ n·p, bounded by the swap loop's own work |
| `SeqSampleIter` / `skip` / `SeqSampleIterWR` (SamplingUtils.jl) | ported line by line; exposed as C index generators that emit int64 index chunks |
| `reduce_samples`, `get_ps`, `merge`/`merge!` (SamplingReduction.jl) | `random_multinomial` (npyrandom) + partial Fisher–Yates without replacement |
| `ordered` / `ord` arrays, `ordvalue` | int64 `ord[]`; `ordvalue` = argsort by ord (heap variants: sort by stored seen index) |
| `value()` when `nobs < n` | same semantics: AlgR/L slice; RSWRSKIP/WRSWRSKIP resample to length n; empty → empty array; single → `None` |

RNG: users pass `np.random.Generator`, or a seed / `None` → `default_rng`. C takes `bitgen_t*` from `gen.bit_generator.capsule` and holds `bit_generator.lock` across any GIL-released loop. Distributions come from numpy's `npyrandom` (`random_standard_exponential`, `random_standard_uniform`, `random_bounded_uint64`, `random_multinomial`). Results will **not** be bit-identical to Julia's Xoshiro output. They are statistically equivalent, and the tests check that.

## Python API (pythonic, mirrors Julia names)
```python
from streamsampling import ReservoirSampler, StreamSampler, itsample, AlgL, AlgR, AlgRSWRSKIP, AlgARes, AlgAExpJ, AlgWRSWRSKIP, AlgD, AlgORDSWR
rs = ReservoirSampler(n=10**5, method="WRSWRSKIP", dtype=np.float64, ordered=False, rng=gen)  # n=None → single-element sampler
rs.fit(values, weights)      # batch (fast); also fit_one(x, w)
rs.value(); rs.ordvalue(); rs.nobs; rs.empty(); rs.merge(other, ...); ReservoirSampler.merged(a, b, ...)
StreamSampler(iterable, n, N=None, method="D", rng=gen)        # iterator; ndarray/Sequence → C indices + fancy indexing
itsample(it, n=None, *, weights=None|callable|array, method=None, ordered=False, rng=None)
itsample_parallel(iters, n, weights=None, rngs=None, max_workers=None)  # ThreadPoolExecutor; GIL released in C
```
- `method` accepts strings or the exported `Alg*` singleton classes.
- `itsample` dispatch follows SamplingInterface.jl:182-200. Known length (`__len__` + `__getitem__`, or ndarray) uses AlgD/AlgORDSWR or a single uniform index. Otherwise it uses a reservoir. The defaults match Julia (`AlgRSWRSKIP` single, `AlgL` multi, `AlgWRSWRSKIP` weighted single, `AlgAExpJ` weighted multi), and the result is shuffled unless `ordered`.
- Errors: `weights` passed to an unweighted method → `ValueError`; `merge` on a without-replacement sampler → `NotImplementedError` (matches Julia).

## Implementation order
1. Repo scaffold, build (`pip install -e .`), RNG capsule plumbing, store abstraction, single-element RSWRSKIP/WRSWRSKIP end-to-end.
2. AlgR, AlgL, AlgRSWRSKIP multi (+ordered), `choose`.
3. Heap, AlgARes, AlgAExpJ, AlgWRSWRSKIP multi.
4. AlgD / AlgORDSWR + StreamSampler + `itsample` dispatch.
5. merge/merge!, `itsample_parallel`, object dtype path.
6. Tests, benchmarks, README, cibuildwheel CI.

## Verification
- **Statistical tests (pytest)**: port test/unweighted_*_tests.jl, weighted_*_tests.jl, merge_tests.jl, empty_tests.jl. Keep the same chi-square setups (e.g. `prob_replace`/`prob_no_replace` over 1:10, weights 1 or 2), using `scipy.stats.chisquare` as a test-only dependency with p > 0.05 over 10^5 reps. Also cover edge cases: empty stream, n > N, `nobs < n`, ordered output order, `dtype` structured/2-D rows, and object dtype.
- **Memory/refcount**: run the object-dtype tests under `python -X dev` with a refcount check (`sys.getrefcount` before/after), plus ASan in a debug build.
- **Performance vs Julia**: `bench/bench_julia.jl` mirrors benchmark/benchmark_comparison_stream.jl (stream of 10^8 elements, sizes 10^4–10^7, algs L, RSWRSKIP, AExpJ, WRSWRSKIP). `bench/bench_vs_julia.py` runs the same workload on numpy input. Target: within 1.2× of Julia's `itsample` median time. Also report chunked-iterator ingestion and per-element `fit_one` overhead separately.
- `python -m build` + `cibuildwheel` locally on macOS, then a fresh-venv `pip install dist/*.whl && pytest`. This confirms that no Julia or juliacall is needed.
