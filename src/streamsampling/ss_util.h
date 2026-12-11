#ifndef SS_UTIL_H
#define SS_UTIL_H

#include "ss_sampler.h"

int64_t ss_choose(bitgen_t *bg, int64_t n, double p, double c, double z);
double ss_uniform_ab(bitgen_t *bg, double lo, double hi);
int ss_weighted_indices(bitgen_t *bg, const double *w, npy_intp m, npy_intp *idx, npy_intp k);

/* k draws with replacement from slots [0, m): weighted by w (NULL: uniform).
 * sorted != 0 returns them in ascending slot order (Julia's ordered=true).
 * Returns a malloc'd array, or NULL on allocation failure. */
npy_intp *ss_resample_indices(bitgen_t *bg, const double *w, npy_intp m, npy_intp k, int sorted);

/* End of the fill phase for with-replacement samplers: resample the n stored
 * elements to n (weights s->wbuf when weighted), keeping stream order and ord
 * when ordered. Returns 0, or -1 on allocation failure (no exception). */
int ss_fill_resample(ss_sampler *s, const double *w);

/* Element `el` at stream index t takes k ~ choose(n, p) slots (swap loop). */
void ss_swap_in(ss_sampler *s, const char *el, int64_t t, double p);

/* Slots 0..n-1 sorted by (ord, slot): malloc'd, NULL on failure. */
npy_intp *ss_ord_perm(const int64_t *ord, npy_intp n);

#endif
