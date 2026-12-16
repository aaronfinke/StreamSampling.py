/* Shared helpers: choose() and weighted resampling (SamplingUtils / UnweightedSamplingMulti.jl). */
#include <float.h>
#include <stdlib.h>
#include "ss_util.h"

/*
 * choose(n, p, c, z) from UnweightedSamplingMulti.jl: the number k >= 1 of
 * reservoir slots a new element takes, i.e. the Binomial(n, p) quantile at c,
 * where c ~ Uniform(P(X=0), 1) (conditioned on X >= 1) and z = (1-p)^(n-4).
 * The first four cdf terms are closed form as in Julia; beyond that we walk
 * the pmf recurrence instead of calling quantile(Binomial).
 */
int64_t ss_choose(bitgen_t *bg, int64_t n, double p, double c, double z)
{
    const double q = 1.0 - p;
    const double np_ = (double)n * p;
    double k = z * q * q * q * (q + np_);
    if (k > c) return 1;
    k += np_ * (n - 1) * p * z * q * q / 2;
    if (k > c) return 2;
    k += np_ * (n - 1) * p * (n - 2) * p * z * q / 6;
    if (k > c) return 3;
    double pmf = np_ * (n - 1) * p * (n - 2) * p * (n - 3) * p * z / 24;
    k += pmf;
    if (k > c) return 4;
    if (!(pmf > DBL_MIN) || n <= 4) {
        /* (1-p)^(n-4) underflowed (n*p in the hundreds): P(X=0) is 0 to double
         * precision, so the conditioning is moot; draw directly. */
        binomial_t bin = {0};
        int64_t r;
        do {
            r = random_binomial(bg, p, n, &bin);
        } while (r == 0);
        return r;
    }
    const double ratio = p / q;
    for (int64_t j = 4; j < n; j++) {
        pmf *= (double)(n - j) / (double)(j + 1) * ratio;
        k += pmf;
        if (k >= c) return j + 1;
    }
    return n;
}

/* Uniform c in [lo, 1) as Julia's rand(Uniform(lo, 1)). */
double ss_uniform_ab(bitgen_t *bg, double lo, double hi)
{
    return lo + (hi - lo) * ss_rand(bg);
}

/*
 * k iid draws from Categorical(w[0..m-1]) (with replacement), written to idx.
 * Cumulative sums + binary search. Returns 0, or -1 on allocation failure.
 */
int ss_weighted_indices(bitgen_t *bg, const double *w, npy_intp m, npy_intp *idx, npy_intp k)
{
    double *cum = malloc((size_t)(m > 0 ? m : 1) * sizeof(double));
    if (cum == NULL) return -1;
    double acc = 0.0;
    for (npy_intp i = 0; i < m; i++) {
        acc += w[i];
        cum[i] = acc;
    }
    for (npy_intp i = 0; i < k; i++) {
        double u = ss_rand(bg) * acc;
        npy_intp lo = 0, hi = m - 1;
        while (lo < hi) {
            npy_intp mid = lo + (hi - lo) / 2;
            if (cum[mid] > u) hi = mid;
            else lo = mid + 1;
        }
        idx[i] = lo;
    }
    free(cum);
    return 0;
}

/*
 * k iid Categorical(w) draws, returned in ascending order, in O(m + k):
 * sorted uniforms from exponential spacings (S_i / S_{k+1}), then one merge
 * walk over the running weight sum.
 */
static int weighted_indices_sorted(bitgen_t *bg, const double *w, npy_intp m, npy_intp *idx,
                                   npy_intp k)
{
    double *sp = malloc((size_t)(k > 0 ? k : 1) * sizeof(double));
    if (sp == NULL) return -1;
    double acc = 0.0, total = 0.0;
    for (npy_intp i = 0; i < k; i++) {
        acc += ss_randexp(bg);
        sp[i] = acc;
    }
    acc += ss_randexp(bg);
    for (npy_intp j = 0; j < m; j++) total += w[j];
    const double scale = total / acc;
    npy_intp j = 0;
    double cum = w[0];
    for (npy_intp i = 0; i < k; i++) {
        const double t = sp[i] * scale;
        while (cum <= t && j < m - 1) cum += w[++j];
        idx[i] = j;
    }
    free(sp);
    return 0;
}

npy_intp *ss_resample_indices(bitgen_t *bg, const double *w, npy_intp m, npy_intp k, int sorted)
{
    npy_intp *idx = malloc((size_t)(k > 0 ? k : 1) * sizeof(npy_intp));
    if (idx == NULL) return NULL;
    if (w != NULL) {
        /* sorted for free; also the fast path when order does not matter:
         * the swap loop evicts a uniform k-subset whatever the slot order */
        if (weighted_indices_sorted(bg, w, m, idx, k) < 0) {
            free(idx);
            return NULL;
        }
        return idx;
    } else {
        for (npy_intp i = 0; i < k; i++) idx[i] = (npy_intp)ss_rand_int(bg, 0, (int64_t)m - 1);
    }
    if (sorted && k > 1) {
        /* counting sort: indices are < m */
        npy_intp *cnt = calloc((size_t)(m > 0 ? m : 1), sizeof(npy_intp));
        if (cnt == NULL) {
            free(idx);
            return NULL;
        }
        for (npy_intp i = 0; i < k; i++) cnt[idx[i]]++;
        npy_intp o = 0;
        for (npy_intp v = 0; v < m; v++)
            for (npy_intp c = cnt[v]; c > 0; c--) idx[o++] = v;
        free(cnt);
    }
    return idx;
}

int ss_fill_resample(ss_sampler *s, const double *w)
{
    npy_intp n = (npy_intp)s->n;
    npy_intp *idx = ss_resample_indices(s->rng.bg, w, n, n, s->ordered);
    if (idx == NULL) return -1;
    if (s->ordered) {
        /* during fill ord[i] == i + 1; gathered slots keep their stream position */
        for (npy_intp i = 0; i < n; i++) s->ord[i] = (int64_t)idx[i] + 1;
    }
    int rc = ss_store_gather(&s->store, idx, n);
    free(idx);
    return rc;
}

typedef struct {
    int64_t ord;
    npy_intp slot;
} ord_pair;

static int cmp_ord_pair(const void *a, const void *b)
{
    const ord_pair *x = a, *y = b;
    if (x->ord != y->ord) return x->ord < y->ord ? -1 : 1;
    return (x->slot > y->slot) - (x->slot < y->slot);
}

npy_intp *ss_ord_perm(const int64_t *ord, npy_intp n)
{
    ord_pair *pairs = malloc((size_t)(n > 0 ? n : 1) * sizeof(ord_pair));
    npy_intp *perm = malloc((size_t)(n > 0 ? n : 1) * sizeof(npy_intp));
    if (pairs == NULL || perm == NULL) {
        free(pairs);
        free(perm);
        return NULL;
    }
    for (npy_intp i = 0; i < n; i++) {
        pairs[i].ord = ord[i];
        pairs[i].slot = i;
    }
    qsort(pairs, (size_t)n, sizeof(ord_pair), cmp_ord_pair);
    for (npy_intp i = 0; i < n; i++) perm[i] = pairs[i].slot;
    free(pairs);
    return perm;
}
