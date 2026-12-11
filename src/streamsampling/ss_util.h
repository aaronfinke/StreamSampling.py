#ifndef SS_UTIL_H
#define SS_UTIL_H

#include "ss_store.h"
#include "ss_rng.h"

int64_t ss_choose(bitgen_t *bg, int64_t n, double p, double c, double z);
double ss_uniform_ab(bitgen_t *bg, double lo, double hi);
int ss_weighted_indices(bitgen_t *bg, const double *w, npy_intp m, npy_intp *idx, npy_intp k);

#endif
