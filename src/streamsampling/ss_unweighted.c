/* Unweighted reservoir algorithms (UnweightedSamplingSingle.jl / ...Multi.jl). */
#include "ss_util.h"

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

/* Fill phase shared by the multi samplers: slot seen_k gets the element; ord
 * records its 1-based stream position. Returns the batch index reached. */
static npy_intp fill(ss_sampler *s, const ss_batch *b, npy_intp i)
{
    for (; i < b->count && s->seen_k < s->n; i++) {
        ss_store_put(&s->store, (npy_intp)s->seen_k, SS_EL(b, i));
        if (s->ord) s->ord[s->seen_k] = s->seen_k + 1;
        s->seen_k++;
    }
    return i;
}

/* seen - ceil(x) clamped to int64 (x <= 0 here, may be -inf). */
static inline int64_t sub_ceil_clamped(int64_t seen, double x)
{
    double v = (double)seen - ceil(x);
    if (!(v < 9.2e18)) return INT64_MAX;
    return (int64_t)v;
}

/* ---------------------------------------------------------------- AlgR */

/*
 * SampleMultiAlgR: after the fill phase every element draws j ~ U{1..seen_k}
 * and replaces slot j when j <= n. One draw per element: there is no skip.
 */
void ss_multi_r_fit(ss_sampler *s, const ss_batch *b)
{
    bitgen_t *bg = s->rng.bg;
    const int64_t n = s->n;
    npy_intp i = fill(s, b, 0);
    int64_t seen = s->seen_k;
    for (; i < b->count; i++) {
        seen++;
        int64_t j = (int64_t)random_bounded_uint64(bg, 0, (uint64_t)(seen - 1), 0, 0);
        if (j < n) {
            ss_store_put(&s->store, (npy_intp)j, SS_EL(b, i));
            if (s->ord) s->ord[j] = seen;
        }
    }
    s->seen_k = seen;
}

/* ---------------------------------------------------------------- AlgL */

/* recompute_skip!(::SampleMultiAlgL): uses s->seen_k as the current index. */
static void l_recompute_skip(ss_sampler *s)
{
    bitgen_t *bg = s->rng.bg;
    const double n = (double)s->n;
    s->state += ss_randexp(bg);
    s->skip_k = sub_ceil_clamped(s->seen_k, ss_randexp(bg) / log1p(-exp(-s->state / n)));
}

/*
 * SampleMultiAlgL: element seen_k replaces a uniform slot when skip_k < seen_k.
 * In a batch we jump straight to index skip_k + 1.
 */
void ss_multi_l_fit(ss_sampler *s, const ss_batch *b)
{
    bitgen_t *bg = s->rng.bg;
    const int64_t n = s->n;
    npy_intp i = 0;
    if (s->seen_k < n) {
        i = fill(s, b, 0);
        if (s->seen_k == n) l_recompute_skip(s);
    }
    const int64_t base = s->seen_k;              /* batch[i] has index base + 1 */
    const int64_t last = base + (int64_t)(b->count - i);
    int64_t t = s->skip_k >= base ? s->skip_k + (s->skip_k < INT64_MAX) : base + 1;
    while (t <= last) {
        int64_t j = ss_rand_int(bg, 0, n - 1);
        ss_store_put(&s->store, (npy_intp)j, SS_EL(b, i + (npy_intp)(t - base - 1)));
        if (s->ord) s->ord[j] = t;
        s->seen_k = t;
        l_recompute_skip(s);
        t = s->skip_k > t ? s->skip_k + (s->skip_k < INT64_MAX) : t + 1;
        if (s->skip_k == INT64_MAX) break;
    }
    s->seen_k = last;
}

/* ---------------------------------------------------------------- AlgRSWRSKIP */

static void rswr_recompute_skip(ss_sampler *s)
{
    double q = exp(-ss_randexp(s->rng.bg) / (double)s->n);
    s->skip_k = ss_ceil_i64((double)s->seen_k / q);
    if (s->skip_k != INT64_MAX) s->skip_k -= 1;
}

/*
 * The element at stream index t takes k ~ choose() slots (swap loop of
 * UnweightedSamplingMulti.jl / WeightedSamplingMulti.jl):
 *     for j in 1:k: r = rand(j:n); value[r], value[j] = value[j], el
 * with ord moved the same way.
 */
void ss_swap_in(ss_sampler *s, const char *el, int64_t t, double p)
{
    bitgen_t *bg = s->rng.bg;
    const int64_t n = s->n;
    const double q = 1.0 - p;
    const double z = exp((double)(n - 4) * log1p(-p));
    const double c = ss_uniform_ab(bg, z * q * q * q * q, 1.0);
    const int64_t k = ss_choose(bg, n, p, c, z);
    for (int64_t j = 0; j < k; j++) {
        int64_t r = ss_rand_int(bg, j, n - 1);
        ss_store_copy(&s->store, (npy_intp)r, (npy_intp)j);
        ss_store_put(&s->store, (npy_intp)j, el);
        if (s->ord) {
            s->ord[r] = s->ord[j];
            s->ord[j] = t;
        }
    }
}

/*
 * SampleMultiAlgRSWRSKIP: fill n, resample them with replacement, then the
 * element at index t replaces when skip_k < t, with p = 1/t.
 */
void ss_reset_skip(ss_sampler *s)
{
    bitgen_t *bg = s->rng.bg;
    switch (s->alg) {
    case SS_ALG_RSWRSKIP:
        if (s->single) s->skip_k = ss_ceil_i64((double)s->seen_k / ss_rand_pos(bg));
        else rswr_recompute_skip(s);
        break;
    case SS_ALG_WRSWRSKIP:
        if (s->single) s->skip_w = s->total_w / ss_rand_pos(bg);
        else s->skip_w = s->state / exp(-ss_randexp(bg) / (double)s->n);
        break;
    default:
        break;
    }
}

void ss_multi_rswrskip_fit(ss_sampler *s, const ss_batch *b)
{
    const int64_t n = s->n;
    npy_intp i = 0;
    if (s->seen_k < n) {
        i = fill(s, b, 0);
        if (s->seen_k == n) {
            rswr_recompute_skip(s);
            if (ss_fill_resample(s, NULL) < 0) s->oom = 1;
        }
    }
    const int64_t base = s->seen_k;
    const int64_t last = base + (int64_t)(b->count - i);
    int64_t t = s->skip_k >= base ? s->skip_k + (s->skip_k < INT64_MAX) : base + 1;
    while (t <= last && s->skip_k != INT64_MAX) {
        ss_swap_in(s, SS_EL(b, i + (npy_intp)(t - base - 1)), t, 1.0 / (double)t);
        s->seen_k = t;
        rswr_recompute_skip(s);
        t = s->skip_k >= t ? s->skip_k + (s->skip_k < INT64_MAX) : t + 1;
    }
    s->seen_k = last;
}
