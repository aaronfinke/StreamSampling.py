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
