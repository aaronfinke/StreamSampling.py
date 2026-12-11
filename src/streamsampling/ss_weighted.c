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

/* Fill phase complete: resample the n stored elements with replacement,
 * proportionally to their weights (Julia: sample(rng, value, Weights, n)). */
static void wrswr_resample_fill(ss_sampler *s)
{
    npy_intp n = (npy_intp)s->n;
    npy_intp *idx = malloc((size_t)n * sizeof(npy_intp));
    if (idx == NULL || ss_weighted_indices(s->rng.bg, s->wbuf, n, idx, n) < 0 ||
        ss_store_gather(&s->store, idx, n) < 0)
        s->oom = 1;
    free(idx);
}

/*
 * SampleMultiAlgWRSWRSKIP (WeightedSamplingMulti.jl), unordered.
 *   fill:   value[seen_k] = el, weights[seen_k] = w; at seen_k == n resample
 *           all n by weight and draw the first skip.
 *   steady: state += w; if skip_w <= state, the element replaces k ~ choose()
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
        s->seen_k++;
        if (s->seen_k == n) {
            wrswr_resample_fill(s);
            s->skip_w = s->state / exp(-ss_randexp(bg) / (double)n);
        }
    }

    const npy_intp steady0 = i;
    double state = s->state, skip_w = s->skip_w;
    for (; i < count; i++) {
        const double wi = SS_W(b, i);
        state += wi;
        if (skip_w <= state) {
            const double p = wi / state;
            const double z = exp((double)(n - 4) * log1p(-p));
            const double q = 1.0 - p;
            const double c = ss_uniform_ab(bg, z * q * q * q * q, 1.0);
            const int64_t k = ss_choose(bg, n, p, c, z);
            const char *el = SS_EL(b, i);
            for (int64_t j = 0; j < k; j++) {
                int64_t r = ss_rand_int(bg, j, n - 1);
                ss_store_copy(&s->store, (npy_intp)r, (npy_intp)j); /* value[r] = value[j] */
                ss_store_put(&s->store, (npy_intp)j, el);           /* value[j] = el */
            }
            skip_w = state / exp(-ss_randexp(bg) / (double)n);
        }
    }
    s->state = state;
    s->skip_w = skip_w;
    s->seen_k += (int64_t)(count - steady0);
}
