"""Read + weighted-sample a McStas event file: streamsampling (C) vs StreamSampling.jl (juliacall)
vs McStasToX (pure-Python sampler, mcstastox.Sampling on GitHub main).

Mirrors stream_sampling_mcstas: `multifile_sample_with_weight(files, datasets, n, AlgWRSWRSKIP())`
from sampling_toNexus.jl. Each event-list row is (p, x, y, n, id, t); the sample is (id, t)
weighted by p, with replacement, n = 10^5 by default, streamed in blocks of 500k rows.

Driver (default): runs each implementation in fresh subprocesses (to include start-up and JIT)
and prints a table.

    python bench/bench_mcstas.py testdata/mccode.h5 \
        --julia-python /path/to/venv-with-juliacall/bin/python \
        --julia-script ~/stream_sampling_mcstas/sampling_toNexus.jl

McStasToX runs its own export_scipp sampling path (Read -> _iter_event_chunks -> sample_event_chunks,
100k-row chunks, zero weights dropped), without the scipp conversion that follows. Pass
`--mcstastox-src <clone>/src` (it is put on PYTHONPATH; nothing is installed).

Worker: `--impl python|julia|mcstastox` runs one implementation and prints JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

T_PROC = time.perf_counter()

CHUNK = 500_000
DATASETS = [f"entry1/data/Detector_{i}_event_signal_dat_list_p_x_y_n_id_t/events" for i in range(3)]


# ----------------------------------------------------------------------------- python


def python_sample(filename: str, n: int, rng=None):
    import h5py
    import numpy as np

    from streamsampling import AlgWRSWRSKIP, ReservoirSampler

    rs = ReservoirSampler(n, AlgWRSWRSKIP, dtype=np.float64, rng=rng)
    with h5py.File(filename, "r") as f:
        buf = None
        for name in DATASETS:
            dset = f[name]
            rows = dset.shape[0]
            for a in range(0, rows, CHUNK):
                b = min(a + CHUNK, rows)
                if buf is None or buf.shape[0] != b - a:
                    buf = np.empty((b - a, dset.shape[1]), dtype=np.float64)
                dset.read_direct(buf, np.s_[a:b])
                rs.fit(buf[:, 4:6], buf[:, 0])
    sample = rs.value().view([("f0", "f8"), ("f1", "f8")]).ravel()
    return sample, rs.total_weight


def python_read_only(filename: str):
    import h5py
    import numpy as np

    with h5py.File(filename, "r") as f:
        buf, acc = None, 0.0
        for name in DATASETS:
            dset = f[name]
            rows = dset.shape[0]
            for a in range(0, rows, CHUNK):
                b = min(a + CHUNK, rows)
                if buf is None or buf.shape[0] != b - a:
                    buf = np.empty((b - a, dset.shape[1]), dtype=np.float64)
                dset.read_direct(buf, np.s_[a:b])
                acc += buf[0, 0]
    return acc


def worker_python(args):
    t0 = time.perf_counter()
    import numpy as np  # noqa: F401

    import streamsampling  # noqa: F401

    t_import = time.perf_counter() - t0
    runs, out = [], None
    for _ in range(args.repeat):
        t = time.perf_counter()
        out = python_sample(args.file, args.n)
        runs.append(time.perf_counter() - t)
        args.first_done = getattr(args, "first_done", None) or time.perf_counter() - T_PROC
    reads = []
    for _ in range(args.repeat):
        t = time.perf_counter()
        python_read_only(args.file)
        reads.append(time.perf_counter() - t)
    return t_import, runs, reads, out


# ----------------------------------------------------------------------------- mcstastox


def _mcstastox_chunks(loaded, chunk_size=None):
    from mcstastox import LoadFile

    size = chunk_size or LoadFile._DEFAULT_SAMPLING_CHUNK_SIZE
    # exactly what LoadFile.export_scipp(..., sampling=...) feeds the sampler
    return loaded._iter_event_chunks(["p", "id", "t"], None, size, True, "p")


def mcstastox_sample(filename: str, n: int):
    import numpy as np
    import mcstastox

    settings = mcstastox.SamplingSettings(n_samples=n)
    with mcstastox.Read(os.path.dirname(filename), os.path.basename(filename)) as loaded:
        sampled = mcstastox.sample_event_chunks(_mcstastox_chunks(loaded), settings)
    out = np.empty(n, dtype=[("f0", "f8"), ("f1", "f8")])
    out["f0"], out["f1"] = sampled["id"], sampled["t"]
    return out, float(sampled.total_weight)


def worker_mcstastox(args):
    t0 = time.perf_counter()
    import mcstastox

    t_import = time.perf_counter() - t0
    runs, out = [], None
    for _ in range(args.repeat):
        t = time.perf_counter()
        out = mcstastox_sample(args.file, args.n)
        runs.append(time.perf_counter() - t)
        args.first_done = getattr(args, "first_done", None) or time.perf_counter() - T_PROC
    reads = []
    for _ in range(args.repeat):
        t = time.perf_counter()
        with mcstastox.Read(os.path.dirname(args.file), os.path.basename(args.file)) as loaded:
            for chunk in _mcstastox_chunks(loaded):
                pass
        reads.append(time.perf_counter() - t)
    return t_import, runs, reads, out


# ----------------------------------------------------------------------------- julia


READ_ONLY_JL = """
function _read_only(filename, datasets)
    acc = 0.0
    h5open(filename, "r") do file
        for dataset in datasets
            dset = file[dataset]
            totalsize = size(dset)[2]
            totalsize == 0 && continue
            for ch in chunks(1:totalsize, n=ceil(Int, totalsize/(5*10^5)))
                block = dset[:, ch]
                acc += block[1, 1]
            end
        end
    end
    return acc
end
"""


def worker_julia(args):
    t0 = time.perf_counter()
    from juliacall import Main as jl

    t_start = time.perf_counter() - t0
    t0 = time.perf_counter()
    jl.include(os.path.expanduser(args.julia_script))
    jl.seval(READ_ONLY_JL)
    t_include = time.perf_counter() - t0
    runs, out = [], None
    for _ in range(args.repeat):
        t = time.perf_counter()
        s, w = jl.multifile_sample_with_weight([args.file], [DATASETS], args.n, jl.AlgWRSWRSKIP())
        out = (s.to_numpy(), float(w))
        runs.append(time.perf_counter() - t)
        args.first_done = getattr(args, "first_done", None) or time.perf_counter() - T_PROC
    reads = []
    for _ in range(args.repeat):
        t = time.perf_counter()
        jl._read_only(args.file, DATASETS)
        reads.append(time.perf_counter() - t)
    return t_start + t_include, runs, reads, out


# ----------------------------------------------------------------------------- driver


def summarize(sample, total_weight):
    import numpy as np

    ids, t = sample["f0"], sample["f1"]
    panel = np.minimum(ids // (1280 * 1280), 2).astype(int)
    return {
        "len": int(len(sample)),
        "total_weight": total_weight,
        "panel_frac": np.bincount(panel, minlength=3).tolist(),
        "t_mean": float(t.mean()),
        "t_std": float(t.std()),
        "unique_frac": float(len(np.unique(sample)) / len(sample)),
    }


def run_worker(args):
    fn = {"python": worker_python, "julia": worker_julia, "mcstastox": worker_mcstastox}[args.impl]
    setup, runs, reads, (sample, w) = fn(args)
    if args.save_dir:
        import numpy as np

        os.makedirs(args.save_dir, exist_ok=True)
        path = os.path.join(args.save_dir, f"{args.impl}_n{args.n}_{os.getpid()}.npy")
        np.save(path, np.ascontiguousarray(sample).view(np.float64).reshape(-1, 2))
    print(
        json.dumps(
            {
                "impl": args.impl,
                "setup": setup,
                "runs": runs,
                "reads": reads,
                "proc_to_first_result": args.first_done,
                "summary": summarize(sample, w),
            }
        )
    )


def run_driver(args):
    import numpy as np

    # Warm the OS page cache so both implementations read from memory.
    with open(args.file, "rb") as fh:
        while fh.read(1 << 26):
            pass
    env_jl = dict(os.environ)
    if args.julia_project:
        env_jl.update(
            PYTHON_JULIAPKG_PROJECT=args.julia_project,
            PYTHON_JULIAPKG_OFFLINE="yes",
        )
    if args.julia_exe:
        env_jl["PYTHON_JULIAPKG_EXE"] = args.julia_exe
    impls = [("python", sys.executable, os.environ, args.procs, args.repeat)]
    if not args.skip_julia:
        impls.append(("julia", args.julia_python, env_jl, args.procs, args.repeat))
    if args.mcstastox_src:
        env_mx = dict(os.environ, PYTHONPATH=os.path.abspath(args.mcstastox_src))
        impls.append(("mcstastox", sys.executable, env_mx, args.mcstastox_procs,
                      args.mcstastox_repeat))
    results = {impl[0]: [] for impl in impls}
    for i in range(args.procs):
        for impl, py, env, procs, repeat in impls:
            if i >= procs:
                continue
            cmd = [py, __file__, args.file, "--impl", impl, "--n", str(args.n),
                   "--repeat", str(repeat), "--julia-script", args.julia_script]
            if args.save_dir:
                cmd += ["--save-dir", args.save_dir]
            t = time.perf_counter()
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            wall = time.perf_counter() - t
            if res.returncode != 0:
                sys.exit(f"{impl} worker failed:\n{res.stderr}")
            r = json.loads(res.stdout.strip().splitlines()[-1])
            r["wall"] = wall
            results[impl].append(r)
            print(f"  {impl:6s} process done in {wall:6.2f} s", file=sys.stderr)

    def med(xs):
        return float(np.median(xs))

    rows = []
    for impl in results:
        rs = results[impl]
        rows.append({
            "impl": impl,
            "setup": med([r["setup"] for r in rs]),
            "first": med([r["runs"][0] for r in rs]),
            "warm": med([x for r in rs for x in r["runs"][1:]]) if len(rs[0]["runs"]) > 1 else None,
            "read": med([x for r in rs for x in r["reads"]]),
            "to_first": med([r["proc_to_first_result"] for r in rs]),
            "summary": rs[-1]["summary"],
        })
    print(json.dumps(rows, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--impl", choices=["python", "julia", "mcstastox"])
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--procs", type=int, default=3)
    p.add_argument("--julia-python", default=sys.executable)
    p.add_argument("--julia-script", default="~/stream_sampling_mcstas/sampling_toNexus.jl")
    p.add_argument("--julia-project")
    p.add_argument("--julia-exe")
    p.add_argument("--skip-julia", action="store_true")
    p.add_argument("--save-dir", help="save each process's last sample as <impl>_n<n>_<pid>.npy "
                   "(columns id, t) for bench/compare_mcstas_samples.py")
    p.add_argument("--mcstastox-src", help="path to a McStasToX checkout's src/ directory")
    p.add_argument("--mcstastox-procs", type=int, default=1)
    p.add_argument("--mcstastox-repeat", type=int, default=2)
    args = p.parse_args()
    args.file = os.path.abspath(args.file)
    if args.impl:
        run_worker(args)
    else:
        run_driver(args)


if __name__ == "__main__":
    main()
