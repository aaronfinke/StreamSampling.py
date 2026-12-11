/*
 * RNG plumbing: borrow numpy's bitgen_t from a np.random.Generator.
 *
 * The bitgen_t lives inside the BitGenerator object, so we keep a strong
 * reference to that object. Every draw must happen while holding
 * bit_generator.lock (numpy's own methods do the same), so concurrent use of
 * one Generator from several threads stays safe.
 */
#ifndef SS_RNG_H
#define SS_RNG_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <numpy/random/bitgen.h>
#include <numpy/random/distributions.h>

typedef struct {
    PyObject *gen;     /* np.random.Generator (strong ref) */
    PyObject *bitgen;  /* gen.bit_generator (strong ref, owns bg) */
    PyObject *lock;    /* gen.bit_generator.lock (strong ref) */
    bitgen_t *bg;      /* borrowed from bitgen's capsule */
} ss_rng;

/* Returns 0 on success, -1 with an exception set. */
static int ss_rng_init(ss_rng *r, PyObject *gen)
{
    PyObject *capsule = NULL;
    r->gen = r->bitgen = r->lock = NULL;
    r->bg = NULL;

    r->bitgen = PyObject_GetAttrString(gen, "bit_generator");
    if (r->bitgen == NULL) {
        PyErr_Clear();
        PyErr_SetString(PyExc_TypeError, "rng must be a numpy.random.Generator");
        return -1;
    }
    capsule = PyObject_GetAttrString(r->bitgen, "capsule");
    if (capsule == NULL) goto fail;
    r->bg = (bitgen_t *)PyCapsule_GetPointer(capsule, "BitGenerator");
    Py_DECREF(capsule);
    if (r->bg == NULL) goto fail;
    r->lock = PyObject_GetAttrString(r->bitgen, "lock");
    if (r->lock == NULL) goto fail;
    Py_INCREF(gen);
    r->gen = gen;
    return 0;
fail:
    Py_CLEAR(r->bitgen);
    Py_CLEAR(r->lock);
    r->bg = NULL;
    return -1;
}

static void ss_rng_clear(ss_rng *r)
{
    Py_CLEAR(r->gen);
    Py_CLEAR(r->bitgen);
    Py_CLEAR(r->lock);
    r->bg = NULL;
}

static int ss_rng_traverse(ss_rng *r, visitproc visit, void *arg)
{
    Py_VISIT(r->gen);
    Py_VISIT(r->bitgen);
    Py_VISIT(r->lock);
    return 0;
}

/* Must be called with the GIL held. lock.acquire() drops the GIL while it
 * blocks, so this cannot deadlock against a numpy call in another thread. */
static int ss_rng_acquire(ss_rng *r)
{
    PyObject *res = PyObject_CallMethod(r->lock, "acquire", NULL);
    if (res == NULL) return -1;
    Py_DECREF(res);
    return 0;
}

static void ss_rng_release(ss_rng *r)
{
    PyObject *et, *ev, *tb;
    PyErr_Fetch(&et, &ev, &tb);
    PyObject *res = PyObject_CallMethod(r->lock, "release", NULL);
    if (res == NULL) PyErr_WriteUnraisable(r->lock);
    Py_XDECREF(res);
    PyErr_Restore(et, ev, tb);
}

/* ---- draws (call with the lock held; GIL not needed) ---- */

/* Uniform on (0, 1]: avoids division by zero in skip formulas. */
static inline double ss_rand_pos(bitgen_t *bg)
{
    return 1.0 - random_standard_uniform(bg);
}

/* Uniform on [0, 1). */
static inline double ss_rand(bitgen_t *bg)
{
    return random_standard_uniform(bg);
}

static inline double ss_randexp(bitgen_t *bg)
{
    return random_standard_exponential(bg);
}

/* Uniform integer on [lo, hi] (inclusive), hi >= lo. */
static inline int64_t ss_rand_int(bitgen_t *bg, int64_t lo, int64_t hi)
{
    return lo + (int64_t)random_bounded_uint64(bg, 0, (uint64_t)(hi - lo), 0, 0);
}

/* ceil(x) clamped to int64 range (skip targets can overflow for tiny U). */
static inline int64_t ss_ceil_i64(double x)
{
    double c = ceil(x);
    if (!(c < 9.2e18)) return INT64_MAX; /* also catches NaN/inf */
    if (c < -9.2e18) return INT64_MIN;
    return (int64_t)c;
}

#endif
