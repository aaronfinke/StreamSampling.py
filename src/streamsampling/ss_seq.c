/*
 * Sequential index generators for streams of known length N (SamplingUtils.jl):
 *  - AlgD:     SeqSampleIter, Vitter's algorithm D (sorted, without replacement)
 *  - AlgORDSWR: SeqSampleIterWR, Bentley & Saxe sorted uniforms (with replacement)
 * Indices are produced in increasing order, a chunk at a time, 1-based
 * internally as in Julia; ss_seq_take() returns them 0-based.
 */
#include <math.h>
#include "ss_seq.h"

/* skip() from SamplingUtils.jl, verbatim in structure. */
static int64_t d_skip(bitgen_t *bg, int64_t n, int64_t N, double *vprime_io, double q1, double q2)
{
    double vprime = *vprime_io;
    int64_t s;
    for (;;) {
        double X;
        for (;;) {
            X = (double)N * (1.0 - vprime);
            s = (int64_t)X; /* trunc */
            if ((double)s < q1) break;
            vprime = exp(-ss_randexp(bg) / (double)n);
        }

        double y = ss_rand(bg) / q2;
        const double lhs = exp(log(y) / (double)(n - 1));
        const double rhs = ((q1 - (double)s) / q1) * ((double)N / ((double)N - X));

        if (lhs <= rhs) {
            vprime = lhs / rhs;
            break;
        }

        double bottom, limit;
        if (n - 1 > s) {
            bottom = (double)(N - n);
            limit = (double)(N - s);
        } else {
            bottom = (double)(N - s - 1);
            limit = q1;
        }
        double top = (double)(N - 1);
        while (top >= limit) {
            y *= top / bottom;
            bottom -= 1.0;
            top -= 1.0;
        }

        if (log(y) < (double)(n - 1) * (log((double)N) - log((double)N - X))) {
            vprime = exp(-ss_randexp(bg) / (double)(n - 1));
            break;
        }
        vprime = exp(-ss_randexp(bg) / (double)n);
    }
    *vprime_io = vprime;
    return s;
}

void ss_seq_init(ss_seq *q, int replace, int64_t N, int64_t n)
{
    q->replace = replace;
    q->N = N;
    q->n = replace ? n : (n < N ? n : N); /* AlgD: min(n, N), as StreamSampler */
    q->emitted = 0;
    q->i = 0;
    q->nv = q->n;
    q->Nv = N;
    q->q1 = q->q2 = q->vprime = q->curmax = 0.0;
}

/* Next 1-based index; caller guarantees emitted < n. */
static int64_t d_next(ss_seq *q, bitgen_t *bg)
{
    if (q->emitted == 0) {
        q->q1 = (double)(q->N - q->n + 1);
        q->q2 = q->q1 / (double)q->N;
        q->vprime = exp(-ss_randexp(bg) / (double)q->n);
    }
    if (q->n == q->N) return q->i += 1; /* the only possible sample: every index */
    if (q->nv > 1) {
        int64_t s = d_skip(bg, q->nv, q->Nv, &q->vprime, q->q1, q->q2);
        /* new_state() */
        q->i += s + 1;
        q->Nv -= s + 1;
        q->nv -= 1;
        q->q1 -= (double)s;
        q->q2 = q->q1 / (double)q->Nv;
        return q->i;
    }
    int64_t s = (int64_t)((double)q->Nv * q->vprime);
    q->i += s + 1;
    q->nv -= 1;
    return q->i;
}

static int64_t wr_next(ss_seq *q, bitgen_t *bg)
{
    if (q->emitted == 0)
        q->curmax = -log((double)q->N) + ss_randexp(bg) / (double)q->n;
    else
        q->curmax += ss_randexp(bg) / (double)(q->n - q->emitted);
    int64_t c = ss_ceil_i64(exp(-q->curmax));
    return q->N - c + 1;
}

npy_intp ss_seq_take(ss_seq *q, bitgen_t *bg, int64_t *out, npy_intp k)
{
    npy_intp m = 0;
    while (m < k && q->emitted < q->n) {
        int64_t idx = q->replace ? wr_next(q, bg) : d_next(q, bg);
        out[m++] = idx - 1;
        q->emitted++;
    }
    return m;
}
