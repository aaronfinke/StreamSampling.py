#ifndef SS_SEQ_H
#define SS_SEQ_H

#include "ss_store.h"
#include "ss_rng.h"

typedef struct {
    int replace;     /* 0: AlgD, 1: AlgORDSWR */
    int64_t N, n;    /* stream length, sample size (AlgD: min(n, N)) */
    int64_t emitted;
    /* AlgD state (SeqSampleIter) */
    int64_t i, nv, Nv;
    double q1, q2, vprime;
    /* AlgORDSWR state (SeqSampleIterWR) */
    double curmax;
} ss_seq;

void ss_seq_init(ss_seq *q, int replace, int64_t N, int64_t n);
/* Up to k next indices (0-based, non-decreasing) into out; returns how many. */
npy_intp ss_seq_take(ss_seq *q, bitgen_t *bg, int64_t *out, npy_intp k);

#endif
