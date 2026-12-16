"""Check weighted samples of a McStas event file against the exact distribution.

Every sample from bench_mcstas.py --save-dir is n draws with replacement, each
row picked with probability p / sum(p). The full file gives that distribution
exactly, so each sample is tested on its own (multinomial chi-square, mean z)
and samples are tested against each other (two-sample chi-square on the same
cells).

    python bench/compare_mcstas_samples.py testdata/mccode.h5 SAVE_DIR
"""

from __future__ import annotations

import argparse
import glob
import itertools
import os

import h5py
import numpy as np
from scipy.stats import chi2_contingency, chisquare

DATASETS = [f"entry1/data/Detector_{i}_event_signal_dat_list_p_x_y_n_id_t/events" for i in range(3)]
PIX = 1280 * 1280
BLOCK = 40          # 40 x 40 pixel blocks: 32 x 32 blocks per panel
T_BINS = 100


def read_full(filename):
    ps, ids, ts = [], [], []
    with h5py.File(filename, "r") as f:
        for name in DATASETS:
            d = f[name]
            ps.append(d[:, 0]); ids.append(d[:, 4]); ts.append(d[:, 5])
    return np.concatenate(ps), np.concatenate(ids), np.concatenate(ts)


def block_of(ids):
    ids = ids.astype(np.int64)
    panel, rem = np.divmod(ids, PIX)
    y, x = np.divmod(rem, 1280)
    return (panel * 32 + y // BLOCK) * 32 + x // BLOCK


def pooled_chisq(obs, expected, min_exp=5.0):
    """Chi-square of counts vs expected counts; cells with small expectation pooled."""
    m = expected >= min_exp
    o = np.append(obs[m], obs[~m].sum())
    e = np.append(expected[m], expected[~m].sum())
    if e[-1] == 0:
        o, e = o[:-1], e[:-1]
    e = e * o.sum() / e.sum()
    return chisquare(o, e), len(o)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("save_dir")
    args = ap.parse_args()

    p, ids, t = read_full(args.file)
    W = p.sum()
    q = p / W
    live = q > 0
    print(f"file: {len(p):,} rows, {live.sum():,} with p > 0, total weight {W:.7f}")

    # exact reference
    nb = int(block_of(np.array([3 * PIX - 1]))[0]) + 1
    ref_block = np.bincount(block_of(ids), weights=q, minlength=nb)
    ref_panel = np.bincount(np.minimum(ids // PIX, 2).astype(int), weights=q, minlength=3)
    order = np.argsort(t[live], kind="stable")
    cw = np.cumsum(q[live][order])
    t_edges = np.concatenate([[-np.inf], t[live][order][np.searchsorted(cw, np.arange(1, T_BINS) / T_BINS)],
                              [np.inf]])
    ref_t = np.histogram(t[live], bins=t_edges, weights=q[live])[0]
    mu_t = float(q @ t)
    sd_t = float(np.sqrt(q @ (t - mu_t) ** 2))
    # expected number of distinct rows in n draws with replacement
    files = sorted(glob.glob(os.path.join(args.save_dir, "*.npy")))
    samples = {os.path.basename(f)[:-4]: np.load(f) for f in files}
    n = len(next(iter(samples.values())))
    exp_unique = float(np.sum(-np.expm1(n * np.log1p(-q[live]))))
    print(f"reference: panel fractions {np.round(ref_panel, 5).tolist()}, "
          f"t mean {mu_t:.6g} sd {sd_t:.6g}, E[distinct rows] / n = {exp_unique / n:.5f}\n")

    print("| sample | n | panel fractions | t mean z | t bins chi2 p | 40x40 blocks chi2 p | distinct / n |")
    print("|---|---|---|---|---|---|---|")
    cells = {}
    for name, s in samples.items():
        sid, st = s[:, 0], s[:, 1]
        k = len(s)
        panel = np.bincount(np.minimum(sid // PIX, 2).astype(int), minlength=3) / k
        z = (st.mean() - mu_t) / (sd_t / np.sqrt(k))
        ct = np.histogram(st, bins=t_edges)[0].astype(float)
        cb = np.bincount(block_of(sid), minlength=nb).astype(float)
        (rt, _), (rb, dfb) = pooled_chisq(ct, ref_t * k), pooled_chisq(cb, ref_block * k)
        distinct = len(np.unique(s, axis=0)) / k
        cells[name] = (ct, cb)
        print(f"| {name} | {k:,} | {np.round(panel, 5).tolist()} | {z:+.2f} | {rt.pvalue:.3f} | "
              f"{rb.pvalue:.3f} ({dfb} cells) | {distinct:.5f} |")

    print("\n## Two-sample chi-square (same cells)\n")
    print("| pair | t bins p | 40x40 blocks p |\n|---|---|---|")
    for a, b in itertools.combinations(samples, 2):
        ps = []
        for i in range(2):
            tab = np.vstack([cells[a][i], cells[b][i]])
            tab = tab[:, tab.sum(0) >= 10]
            ps.append(chi2_contingency(tab, correction=False).pvalue)
        print(f"| {a} vs {b} | {ps[0]:.3f} | {ps[1]:.3f} |")


if __name__ == "__main__":
    main()
