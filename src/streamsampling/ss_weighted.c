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

/* ---------------------------------------------------------------- heap */

/* Binary min-heap on key; hslot moves with its key. */
static void heap_push(ss_sampler *s, double key, npy_intp slot)
{
    double *k = s->hkey;
    npy_intp *sl = s->hslot;
    npy_intp i = s->hsize++;
    while (i > 0) {
        npy_intp p = (i - 1) / 2;
        if (k[p] <= key) break;
        k[i] = k[p];
        sl[i] = sl[p];
        i = p;
    }
    k[i] = key;
    sl[i] = slot;
}

/* Root gets a new key (its slot keeps the new element), then sifts down. */
static void heap_replace_root(ss_sampler *s, double key)
{
    double *k = s->hkey;
    npy_intp *sl = s->hslot;
    const npy_intp n = s->hsize;
    const npy_intp slot = sl[0];
    npy_intp i = 0;
    for (;;) {
        npy_intp c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && k[c + 1] < k[c]) c++;
        if (k[c] >= key) break;
        k[i] = k[c];
        sl[i] = sl[c];
        i = c;
    }
    k[i] = key;
    sl[i] = slot;
}

/* Fill phase of the heap samplers: element -> slot seen_k with priority key. */
static void heap_fill_one(ss_sampler *s, const char *el, double key)
{
    npy_intp slot = (npy_intp)s->seen_k;
    ss_store_put(&s->store, slot, el);
    if (s->ord) s->ord[slot] = s->seen_k + 1;
    s->seen_k++;
    heap_push(s, key, slot);
}

/* The root's slot takes element `el` (stream index t) with priority key. */
static void heap_take_root(ss_sampler *s, const char *el, int64_t t, double key)
{
    npy_intp slot = s->hslot[0];
    ss_store_put(&s->store, slot, el);
    if (s->ord) s->ord[slot] = t;
    heap_replace_root(s, key);
}

/* ---------------------------------------------------------------- AlgARes */

/*
 * SampleMultiAlgARes: priority = -Exp/w (log of Efraimidis' u^(1/w)); keep
 * the n largest. One exponential draw per element, as in Julia.
 */
void ss_multi_ares_fit(ss_sampler *s, const ss_batch *b)
{
    bitgen_t *bg = s->rng.bg;
    const int64_t n = s->n;
    npy_intp i = 0;
    double tw = s->total_w;
    for (; i < b->count && s->seen_k < n; i++) {
        tw += SS_W(b, i);
        heap_fill_one(s, SS_EL(b, i), -ss_randexp(bg) / SS_W(b, i));
    }
    int64_t seen = s->seen_k;
    for (; i < b->count; i++) {
        seen++;
        const double w = SS_W(b, i);
        tw += w;
        const double key = -ss_randexp(bg) / w;
        if (key > s->hkey[0]) heap_take_root(s, SS_EL(b, i), seen, key);
    }
    s->total_w = tw;
    s->seen_k = seen;
}

/* ---------------------------------------------------------------- AlgAExpJ */

/* recompute_skip!(::SampleMultiAlgAExpJ) */
static void aexpj_recompute_skip(ss_sampler *s)
{
    s->min_priority = s->hkey[0];
    s->state = -ss_randexp(s->rng.bg) / log(s->min_priority);
}

/*
 * SampleMultiAlgAExpJ: priorities exp(-Exp/w); after the fill, `state` is the
 * weight to skip. state -= w per element; at state <= 0 the element replaces
 * the root with priority drawn from (min^w, 1)^(1/w) (compute_skip_priority).
 * The batch loop is a tight subtraction scan.
 */
void ss_multi_aexpj_fit(ss_sampler *s, const ss_batch *b)
{
    bitgen_t *bg = s->rng.bg;
    const int64_t n = s->n;
    npy_intp i = 0;
    double tw = s->total_w;
    for (; i < b->count && s->seen_k < n; i++) {
        const double w = SS_W(b, i);
        tw += w;
        s->state -= w;
        heap_fill_one(s, SS_EL(b, i), exp(-ss_randexp(bg) / w));
        if (s->seen_k == n) aexpj_recompute_skip(s);
    }
    const npy_intp steady0 = i;
    const int64_t base = s->seen_k;
    double state = s->state;
    for (; i < b->count; i++) {
        const double w = SS_W(b, i);
        tw += w;
        state -= w;
        if (state <= 0.0 && w > 0.0) {
            const double t = exp(log(s->min_priority) * w);
            const double r = ss_uniform_ab(bg, t, 1.0);
            heap_take_root(s, SS_EL(b, i), base + (int64_t)(i - steady0) + 1, exp(log(r) / w));
            aexpj_recompute_skip(s);
            state = s->state;
        }
    }
    s->state = state;
    s->total_w = tw;
    s->seen_k = base + (int64_t)(b->count - steady0);
}
