/*
 * Shared sampler state. One C object covers every reservoir algorithm; the
 * fields an algorithm does not use stay zero. Mirrors the Julia structs in
 * UnweightedSampling*.jl / WeightedSampling*.jl (Mut/Immut split dropped).
 */
#ifndef SS_SAMPLER_H
#define SS_SAMPLER_H

#include "ss_store.h"
#include "ss_rng.h"

typedef enum {
    SS_ALG_R = 0,
    SS_ALG_L = 1,
    SS_ALG_RSWRSKIP = 2,
    SS_ALG_ARES = 3,
    SS_ALG_AEXPJ = 4,
    SS_ALG_WRSWRSKIP = 5,
} ss_alg;

typedef struct {
    PyObject_HEAD
    int alg;
    int weighted;
    int single;        /* n is None: one-element sampler */
    int ordered;
    int busy;          /* guards against re-entrant / concurrent use */
    int64_t n;         /* reservoir size (1 for single) */
    int64_t seen_k;
    int64_t skip_k;
    double state;
    double total_w;
    double skip_w;
    int64_t *ord;      /* ordered samplers: insertion index per slot */
    double *wbuf;      /* WRSWRSKIP fill phase: weights of the first n elements */
    double *hkey;      /* ARes/AExpJ: min-heap of priorities ... */
    npy_intp *hslot;   /* ... and the store slot of each heap entry */
    npy_intp hsize;
    double min_priority; /* AExpJ: priority at the heap root */
    int oom;           /* set by a nogil fit that ran out of memory */
    ss_store store;
    ss_rng rng;
    PyObject *weakreflist;
} ss_sampler;

/* One batch: element i at base + i*stride (store layout), weight i at
 * *(double *)(w + i*wstride) (weighted algorithms only). */
typedef struct {
    const char *base;
    npy_intp stride;
    const char *w;
    npy_intp wstride;
    npy_intp count;
} ss_batch;

#define SS_EL(b, i) ((b)->base + (i) * (b)->stride)
#define SS_W(b, i) (*(const double *)((b)->w + (i) * (b)->wstride))

/* Batch fits. Run with the RNG lock held; the GIL only for object stores. */
void ss_single_rswrskip_fit(ss_sampler *s, const ss_batch *b);
void ss_single_wrswrskip_fit(ss_sampler *s, const ss_batch *b);
void ss_multi_wrswrskip_fit(ss_sampler *s, const ss_batch *b);
void ss_multi_r_fit(ss_sampler *s, const ss_batch *b);
void ss_multi_l_fit(ss_sampler *s, const ss_batch *b);
void ss_multi_rswrskip_fit(ss_sampler *s, const ss_batch *b);
void ss_multi_ares_fit(ss_sampler *s, const ss_batch *b);
void ss_multi_aexpj_fit(ss_sampler *s, const ss_batch *b);

/* After a merge: draw a fresh skip from the merged seen_k / weight (the skip
 * law depends only on those and n). RNG lock held. */
void ss_reset_skip(ss_sampler *s);

#endif
