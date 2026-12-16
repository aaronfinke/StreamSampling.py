# streamsampling

Single-pass stream and reservoir sampling for Python. It is a port of
[StreamSampling.jl](https://github.com/JuliaDynamics/StreamSampling.jl) (v0.7.0):
the same algorithms and API, implemented in C99 behind the CPython C API. It runs
as fast as the Julia package and does not need Julia.

```
pip install streamsampling        # needs numpy >= 2.0
```

Use it to draw a sample, uniform or weighted, with or without replacement, from
data that you see only once: a stream, a generator, chunks read from a file too
large for memory, or a numpy array too large to copy. Memory use is O(n) in the
sample size, whatever the length of the stream.

## Quick start

```python
import numpy as np
import streamsampling as ss

# one call over an iterable
ss.itsample(range(10**15), 5)                        # 5 elements without replacement
ss.itsample(iter(data), 100, weights=lambda x: x.w)  # weighted (AlgAExpJ)
ss.itsample(arr, 100, method="RSWRSKIP")             # with replacement
ss.itsample(gen, 100, ordered=True)                  # keep stream order

# a reservoir that you feed chunk by chunk
rs = ss.ReservoirSampler(100_000, ss.AlgWRSWRSKIP, rng=42)
for block in blocks:                       # e.g. h5py reads of an event list
    rs.fit(block[:, 4:6], block[:, 0])     # rows as elements, column 0 as weights
sample = rs.value()                        # (100000, 2) float64 array
rs.nobs, rs.total_weight
```

`ndarray` chunks are read in place (any row stride), with the GIL released for
large batches. Rows of 2-D arrays, structured dtypes and arbitrary Python
objects (`dtype=object`) are all valid elements.

## API

| Python | StreamSampling.jl |
|---|---|
| `ReservoirSampler(n=None, method=None, *, dtype=None, ordered=False, rng=None)` | `ReservoirSampler{T}([rng], [n], [method]; ordered)` |
| `rs.fit(values, weights=None)` (batch) / `rs.fit_one(x, w=None)` | `fit!(rs, x, [w])` |
| `rs.value()`, `rs.ordvalue()` | `value`, `ordvalue` |
| `rs.nobs`, `rs.total_weight`, `rs.empty()` | `nobs`, `empty!` |
| `rs.merge(*others)` / `ReservoirSampler.merged(*samplers)` | `merge!` / `merge` |
| `StreamSampler(iterable, n, N=None, method=AlgD, *, rng=None)` | `StreamSampler{T}([rng], iter, n, [N], [method])` |
| `itsample(it, n=None, *, weights=None, method=None, ordered=False, dtype=None, rng=None)` | `itsample([rng], iter, [wfunc], [n], [method]; ordered)` |
| `itsample_parallel(iters, n, *, weights=None, rngs=None, max_workers=None)` | `itsample(rngs, iters, [wfuncs], n)` |

`n=None` gives a single-element sampler, whose `value()` is the element itself
(`None` while it is empty). A method can be given as a class (`ss.AlgL`), an
instance, or a name (`"L"`). `rng` accepts anything that
`numpy.random.default_rng` accepts. All draws come from that generator's
bit generator under its lock, so a seed makes the result reproducible.

### Algorithms

| | without replacement | with replacement |
|---|---|---|
| unweighted, stream of unknown length | `AlgR`, `AlgL` (default) | `AlgRSWRSKIP` (default for one element) |
| weighted, stream of unknown length | `AlgARes`, `AlgAExpJ` (default) | `AlgWRSWRSKIP` (default for one element) |
| unweighted, known length `N` | `AlgD` | `AlgORDSWR` |

`itsample` dispatches as the Julia package does. An unweighted input whose
length is known (ndarray, list, range, dict, ...) is sampled sequentially with
`AlgD` or `AlgORDSWR`, touching only the sampled positions. Iterators and
weighted input use a reservoir.

Only the with-replacement reservoirs (`AlgRSWRSKIP`, `AlgWRSWRSKIP`) can be
merged.

### Notes

- `value()` returns the sample as a multiset; the order of the slots is not
  random (for example, slot 0 holds the most recent replacement). `itsample`
  shuffles the result unless `ordered=True` is given. `ordvalue()` returns the
  sample in stream order (this needs `ordered=True` on the sampler).
- Merging differs from StreamSampling.jl v0.7.0 in two places, and both changes
  make the result exact. A merged sampler draws a fresh skip, so fitting after a
  merge stays unbiased. Samplers merged before `n` elements were seen are refit
  from their raw elements. See `upstream/StreamSampling.jl-merge-issue.md`.
- The C core assumes the GIL. Free-threaded (`3.13t`) builds are not supported
  yet.

## Performance

`bench/bench_vs_julia.py` runs StreamSampling.jl's own stream benchmark
(`benchmark/benchmark_comparison_stream.jl`): a stream of 10^8 integers,
weight(x) = x. Julia streams an `Iterators.filter` (of unknown length, so it
uses a reservoir). Python feeds the same values as a numpy array through a
`ReservoirSampler`. Times are the median wall time of `itsample` in ms, on an
Apple M3 Pro, single thread, Julia 1.13 / numpy PCG64.

| algorithm | n = 10^4 | 10^5 | 10^6 | 10^7 |
|---|---|---|---|---|
| AlgL: Python / Julia | 4.6 / 85.6 | 28.7 / 106.7 | 142 / 265 | 717 / 1152 |
| AlgRSWRSKIP | 7.3 / 58.5 | 40.4 / 82.3 | 238 / 248 | 1282 / 1164 |
| AlgAExpJ | 83.4 / 85.7 | 228 / 231 | 1512 / 1575 | 11533 / 11710 |
| AlgWRSWRSKIP | 67.5 / 73.4 | 137 / 119 | 486 / 448 | 2384 / 2116 |

For the unweighted algorithms Python is faster at small n, because a numpy
batch lets the skip algorithms jump over elements without touching them. For
the weighted algorithms, which must read every weight, the two are within
0.92–1.15× of each other.

On a known-length array, `itsample` uses AlgD / AlgORDSWR and reads only the
sampled positions: 0.4 / 0.2 ms for n = 10^4 and 40 / 18 ms for n = 10^6 out of
10^8.

Python objects cost what Python iteration costs. `itsample` over
`iter(range(10**7))` takes about 12 ns per element (31 ns with a weight
function), and `fit_one` about 200 ns per call. Feed numpy chunks to `fit`
where you can.

Reading and sampling a 1.8 GB McStas event file (`bench/bench_mcstas.py`,
3.8·10^7 weighted rows, n = 10^5) takes 0.42 s from process start, against
4.9 s for StreamSampling.jl (including Julia start-up and compilation) and
9.0 s for McStasToX.

## Development

```
python -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest                       # statistical tests (chi-square, KS)
STREAMSAMPLING_ASAN=1 python setup.py build_ext --inplace --force   # AddressSanitizer build
python bench/bench_vs_julia.py --julia-project PATH   # Julia env with StreamSampling + BenchmarkTools
```

On macOS, run the ASan build with the real interpreter binary
(`Python.app/Contents/MacOS/Python`, not a venv launcher, which drops `DYLD_*`
variables) and `DYLD_INSERT_LIBRARIES=$(clang -print-file-name=libclang_rt.asan_osx_dynamic.dylib)`.
CI runs the ASan build on Linux.

The statistical tests port StreamSampling.jl's test suite. Each chi-square test
is retried with three independent seeds and fails only if all three reject.

## References
- P. S. Efraimidis and P. G. Spirakis, "Weighted random sampling with a reservoir,"
  *Info. Proc. Lett.* **97**, 181-185 (2006).
- A. Meligrana and A. Fazzone, "Weighted Reservoir Sampling with Replacement
  from Data Streams", in *Proceedings of the ACM Web Conference 2026* (WWW '26),
  pp. 8789–8792, ACM, 2026.
  [doi:10.1145/3774904.3792966](https://doi.org/10.1145/3774904.3792966).
  This paper describes the `AlgWRSWRSKIP` algorithm.
- M. Bertelsen, P. K. Willendrup, S. Yoo, A. Meligrana, D. McDonagh,
  J. Bergmann, E. Oksanen and A. D. Finke, "Simulating neutron protein
  crystallography experiments: applications to the development of the NMX
  instrument at ESS", *Acta Cryst. D* **82**(7), 751–760 (2026).
  [doi:10.1107/S205979832600584X](https://doi.org/10.1107/S205979832600584X).
  This paper applies weighted reservoir sampling to McStas event data.

```bibtex

@article{efraimidis_weighted_2006,
	title = {Weighted random sampling with a reservoir},
	volume = {97},
	issn = {00200190},
	doi = {10.1016/j.ipl.2005.11.003},
	language = {en},
	number = {5},
	journal = {Information Processing Letters},
	author = {Efraimidis, Pavlos S. and Spirakis, Paul G.},
	month = mar,
	year = {2006},
	pages = {181--185},
}

@inproceedings{meligrana_weighted_2026,
    address = {New York, NY, USA},
    series = {{WWW} '26},
    title = {Weighted {Reservoir} {Sampling} with {Replacement} from {Data} {Streams}},
    isbn = {979-8-4007-2307-0},
    url = {https://dl.acm.org/doi/10.1145/3774904.3792966},
    doi = {10.1145/3774904.3792966},
    booktitle = {Proceedings of the {ACM} {Web} {Conference} 2026},
    publisher = {Association for Computing Machinery},
    author = {Meligrana, Adriano and Fazzone, Adriano},
    month = apr,
    year = {2026},
    pages = {8789--8792},
}

@article{bertelsen_simulating_2026,
    title = {Simulating neutron protein crystallography experiments: applications to the development of the {NMX} instrument at {ESS}},
    volume = {82},
    issn = {2059-7983},
    url = {https://journals.iucr.org/d/issues/2026/07/00/he5696/},
    doi = {10.1107/S205979832600584X},
    number = {7},
    journal = {Acta Crystallographica Section D: Structural Biology},
    publisher = {International Union of Crystallography},
    author = {Bertelsen, M. and Willendrup, P. K. and Yoo, S. and Meligrana, A. and McDonagh, D. and Bergmann, J. and Oksanen, E. and Finke, A. D.},
    month = jul,
    year = {2026},
    pages = {751--760},
}
```

## License

MIT, like StreamSampling.jl (Copyright (c) Adriano Meligrana). See `LICENSE`.
