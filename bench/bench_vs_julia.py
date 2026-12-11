"""Benchmark streamsampling against StreamSampling.jl's itsample.

Workload (benchmark/benchmark_comparison_stream.jl in StreamSampling.jl):
a stream of the integers 2..10^8, weight(x) = x, sample sizes 10^4..10^7,
algorithms AlgL, AlgRSWRSKIP, AlgAExpJ, AlgWRSWRSKIP. Julia streams an
Iterators.filter of unknown length; Python feeds the same values as a numpy
array (weights as a float64 array) through a ReservoirSampler, then shuffles,
which is exactly what itsample does for an input of unknown length.

Also reported:
  * itsample on the array itself (known length -> AlgD / AlgORDSWR);
  * ingestion from a Python iterator (chunked) and per-element fit_one cost.

    python bench/bench_vs_julia.py --julia-project PATH [--julia-exe julia]
    python bench/bench_vs_julia.py --skip-julia
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

import streamsampling as ss

HERE = os.path.dirname(os.path.abspath(__file__))
ALGS = [("L", ss.AlgL, False), ("RSWRSKIP", ss.AlgRSWRSKIP, False),
        ("AExpJ", ss.AlgAExpJ, True), ("WRSWRSKIP", ss.AlgWRSWRSKIP, True)]


def median_ms(f, repeat):
    f()  # warm-up
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3


def reservoir_itsample(x, w, n, alg, gen):
    s = ss.ReservoirSampler(n, alg, dtype=x.dtype, rng=gen)
    s.fit(x, w)
    out = s.value()
    gen.shuffle(out)
    return out


def run_julia(args):
    cmd = [args.julia_exe, f"--project={args.julia_project}", "--threads=1",
           os.path.join(HERE, "bench_julia.jl"), str(args.repeat), *map(str, args.sizes)]
    print("running:", " ".join(cmd), file=sys.stderr)
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            res[(d["alg"], d["n"])] = d["ms"]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10**4, 10**5, 10**6, 10**7])
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--julia-exe", default="julia")
    ap.add_argument("--julia-project", help="Julia env with StreamSampling and BenchmarkTools")
    ap.add_argument("--skip-julia", action="store_true")
    ap.add_argument("--iter-elements", type=int, default=10**7,
                    help="stream length for the Python-iterator ingestion test")
    args = ap.parse_args()
    if not args.skip_julia and not args.julia_project:
        ap.error("--julia-project is required unless --skip-julia is given")

    gen = np.random.default_rng(42)
    x = np.arange(2, 10**8 + 1, dtype=np.int64)
    w = x.astype(np.float64)

    py = {}
    for name, alg, weighted in ALGS:
        for n in args.sizes:
            py[(name, n)] = median_ms(
                lambda: reservoir_itsample(x, w if weighted else None, n, alg, gen), args.repeat)
            print(f"python {name:9s} n={n:<9d} {py[(name, n)]:9.1f} ms", file=sys.stderr)
    jl = {} if args.skip_julia else run_julia(args)

    print("\n## Reservoir itsample, stream of 10^8 elements (median ms)\n")
    hdr = "| algorithm | n | Python | Julia | Python / Julia |"
    print(hdr + "\n|---|---|---|---|---|")
    for name, _, _ in ALGS:
        for n in args.sizes:
            p, j = py[(name, n)], jl.get((name, n))
            print(f"| {name} | {n:.0e} | {p:.1f} | {'-' if j is None else f'{j:.1f}'} | "
                  f"{'-' if j is None else f'{p / j:.2f}'} |")

    print("\n## itsample on the array (known length: AlgD / AlgORDSWR, median ms)\n")
    print("| method | n | Python |\n|---|---|---|")
    for m in ("D", "ORDSWR"):
        for n in args.sizes:
            t = median_ms(lambda: ss.itsample(x, n, method=m, rng=gen), args.repeat)
            print(f"| {m} | {n:.0e} | {t:.1f} |")

    k = args.iter_elements
    print(f"\n## Python-object ingestion ({k:.0e} elements, n = 10^4)\n")
    print("| path | ms | ns / element |\n|---|---|---|")
    for label, f in [
        ("itsample(iter(range)), AlgL", lambda: ss.itsample(iter(range(k)), 10**4, rng=gen)),
        ("itsample(iter(range), dtype=int64), AlgL",
         lambda: ss.itsample(iter(range(k)), 10**4, dtype=np.int64, rng=gen)),
        ("itsample(iter(range), weights=float), AExpJ",
         lambda: ss.itsample(iter(range(k)), 10**4, weights=float, rng=gen)),
    ]:
        t = median_ms(f, max(1, args.repeat // 2))
        print(f"| {label} | {t:.0f} | {t * 1e6 / k:.0f} |")
    m = 10**6
    for label, s, wt in [("fit_one, single RSWRSKIP", ss.ReservoirSampler(rng=gen), None),
                         ("fit_one, AlgL n=100", ss.ReservoirSampler(100, rng=gen), None),
                         ("fit_one, AExpJ n=100", ss.ReservoirSampler(100, "AExpJ", rng=gen), 1.0)]:
        vals = list(range(m))
        if wt is None:
            t = median_ms(lambda: [s.fit_one(v) for v in vals], 3)
        else:
            t = median_ms(lambda: [s.fit_one(v, wt) for v in vals], 3)
        print(f"| {label} | {t:.0f} | {t * 1e6 / m:.0f} |")


if __name__ == "__main__":
    main()
