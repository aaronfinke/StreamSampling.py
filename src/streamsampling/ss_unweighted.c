/* Unweighted reservoir algorithms (UnweightedSamplingSingle.jl / ...Multi.jl). */
#include "ss_sampler.h"

/*
 * SampleSingleAlgRSWRSKIP. Per element Julia does:
 *     seen_k += 1
 *     if skip_k <= seen_k: skip_k = ceil(seen_k / U); value = el
 * Within a batch we jump straight to the next global index t >= skip_k.
 */
void ss_single_rswrskip_fit(ss_sampler *s, const ss_batch *b)
{
    const npy_intp count = b->count;
    const int64_t first = s->seen_k + 1;          /* global index of base[0] */
    const int64_t last = s->seen_k + (int64_t)count;
    bitgen_t *bg = s->rng.bg;
    int64_t t = s->skip_k > first ? s->skip_k : first;
    int64_t hit = -1;

    while (t <= last) {
        s->skip_k = ss_ceil_i64((double)t / ss_rand_pos(bg));
        hit = t;
        t = s->skip_k > t + 1 ? s->skip_k : t + 1;
    }
    /* Only the last replacement inside the batch survives. */
    if (hit >= 0) ss_store_put(&s->store, 0, SS_EL(b, hit - first));
    s->seen_k = last;
}
