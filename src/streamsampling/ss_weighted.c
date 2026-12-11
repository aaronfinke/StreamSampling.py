/* Weighted reservoir algorithms (WeightedSamplingSingle.jl / ...Multi.jl). */
#include "ss_sampler.h"
#include "ss_util.h"

/*
 * SampleSingleAlgWRSWRSKIP. Per element Julia does:
 *     seen_k += 1; total_w += w
 *     if skip_w <= total_w: skip_w = total_w / U; value = el
 * The batch loop is a tight scan of the running weight sum.
 */
void ss_single_wrswrskip_fit(ss_sampler *s, const ss_batch *b)
{
    const npy_intp count = b->count;
    bitgen_t *bg = s->rng.bg;
    double tw = s->total_w, skip_w = s->skip_w;
    npy_intp hit = -1;

    for (npy_intp i = 0; i < count; i++) {
        tw += SS_W(b, i);
        if (skip_w <= tw) {
            skip_w = tw / ss_rand_pos(bg);
            hit = i;
        }
    }
    if (hit >= 0) ss_store_put(&s->store, 0, SS_EL(b, hit));
    s->total_w = tw;
    s->skip_w = skip_w;
    s->seen_k += (int64_t)count;
}

/*
 * SampleMultiAlgWRSWRSKIP (WeightedSamplingMulti.jl).
 *   fill:   value[seen_k] = el, weights[seen_k] = w; at seen_k == n resample
 *           all n by weight and draw the first skip.
 *   steady: state += w; if skip_w <= state, the element takes k ~ choose()
 *           slots (swap loop), then skip_w = state / exp(-Exp/n).
 * The steady loop is a tight running-sum scan; skipped elements are never read.
 */
void ss_multi_wrswrskip_fit(ss_sampler *s, const ss_batch *b)
{
    const npy_intp count = b->count;
    bitgen_t *bg = s->rng.bg;
    const int64_t n = s->n;
    npy_intp i = 0;

    for (; i < count && s->seen_k < n; i++) {
        const double wi = SS_W(b, i);
        s->state += wi;
        s->wbuf[s->seen_k] = wi;
        ss_store_put(&s->store, (npy_intp)s->seen_k, SS_EL(b, i));
        if (s->ord) s->ord[s->seen_k] = s->seen_k + 1;
        s->seen_k++;
        if (s->seen_k == n) {
            if (ss_fill_resample(s, s->wbuf) < 0) s->oom = 1;
            s->skip_w = s->state / exp(-ss_randexp(bg) / (double)n);
        }
    }

    const npy_intp steady0 = i;
    const int64_t base = s->seen_k;
    double state = s->state, skip_w = s->skip_w;
    for (; i < count; i++) {
        const double wi = SS_W(b, i);
        state += wi;
        if (skip_w <= state) {
            ss_swap_in(s, SS_EL(b, i), base + (int64_t)(i - steady0) + 1, wi / state);
            skip_w = state / exp(-ss_randexp(bg) / (double)n);
        }
    }
    s->state = state;
    s->skip_w = skip_w;
    s->seen_k += (int64_t)(count - steady0);
}
