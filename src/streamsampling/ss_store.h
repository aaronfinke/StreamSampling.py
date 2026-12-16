/*
 * Value store: a fixed-capacity array of sampled elements.
 *
 * Two layouts:
 *  - raw:    every element is `elsize` bytes of a numpy dtype, optionally with a
 *            trailing element shape (so a 2-D input row is one element).
 *            Raw slots can be written with the GIL released.
 *  - object: every slot is a PyObject* (refcounted). Needs the GIL.
 *
 * The dtype and element shape may be decided lazily from the first fit.
 */
#ifndef SS_STORE_H
#define SS_STORE_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#ifndef NO_IMPORT_ARRAY
#define NO_IMPORT_ARRAY
#endif
#define PY_ARRAY_UNIQUE_SYMBOL streamsampling_ARRAY_API
#include <numpy/arrayobject.h>

typedef struct {
    int configured;          /* dtype + element shape known */
    int is_object;           /* object layout */
    PyArray_Descr *descr;    /* element dtype (strong ref), may be NULL until configured */
    int elem_ndim;
    npy_intp elem_shape[NPY_MAXDIMS];
    npy_intp elsize;         /* bytes per element (sizeof(PyObject*) for object) */
    npy_intp cap;            /* number of slots */
    char *data;              /* cap * elsize bytes; object slots start NULL */
    char *tmp;               /* scratch slot of elsize bytes for swaps */
    char *inbuf;             /* scratch slot for fit_one input */
} ss_store;

/* Set up an unconfigured store. descr may be NULL (infer later); a reference
 * to descr is taken. Returns 0 / -1 with exception. */
int ss_store_init(ss_store *s, PyArray_Descr *descr, npy_intp cap);
void ss_store_free(ss_store *s);
int ss_store_traverse(ss_store *s, visitproc visit, void *arg);
/* Drop held object references (for empty() and tp_clear). */
void ss_store_clear_values(ss_store *s);

/* Configure dtype/elem shape. descr reference is stolen. */
int ss_store_configure(ss_store *s, PyArray_Descr *descr, int elem_ndim, const npy_intp *elem_shape);

/*
 * Batch input. On success returns a new reference to an object that keeps the
 * batch buffer alive and fills *base (pointer to element 0), *stride (bytes
 * between elements) and *count. Element i lives at base + i * stride, in the
 * store's own layout (for object stores: PyObject* borrowed from the keeper).
 * A matching-dtype ndarray whose elements are contiguous is used without a
 * copy, whatever its row stride (e.g. arr[:, 4:6]).
 */
PyObject *ss_store_batch(ss_store *s, PyObject *values, char **base, npy_intp *stride,
                         npy_intp *count);

/*
 * Single-element input: converts x into s->inbuf (store layout). For object
 * stores inbuf receives a *borrowed* PyObject*; the returned keeper (new ref)
 * keeps whatever needs keeping alive.
 */
PyObject *ss_store_one(ss_store *s, PyObject *x);

/* Write element at src (store layout) into slot. Object stores need the GIL. */
static inline void ss_store_put(ss_store *s, npy_intp slot, const char *src)
{
    char *dst = s->data + slot * s->elsize;
    if (s->is_object) {
        PyObject *nv = *(PyObject *const *)src;
        PyObject *old = *(PyObject **)dst;
        Py_XINCREF(nv);
        *(PyObject **)dst = nv;
        Py_XDECREF(old);
    } else {
        memcpy(dst, src, (size_t)s->elsize);
    }
}

static inline void ss_store_copy(ss_store *s, npy_intp dst, npy_intp src)
{
    if (dst == src) return;
    ss_store_put(s, dst, s->data + src * s->elsize);
}

static inline void ss_store_swap(ss_store *s, npy_intp a, npy_intp b)
{
    if (a == b) return;
    char *pa = s->data + a * s->elsize, *pb = s->data + b * s->elsize;
    memcpy(s->tmp, pa, (size_t)s->elsize);
    memcpy(pa, pb, (size_t)s->elsize);
    memcpy(pb, s->tmp, (size_t)s->elsize);
}

/* Slots 0..k-1 := old slots idx[0..k-1] (gather, duplicates allowed).
 * Object stores need the GIL. Returns 0 or -1 (no exception set) on OOM. */
int ss_store_gather(ss_store *s, const npy_intp *idx, npy_intp k);

/* Python value for one slot: numpy scalar / ndarray / the object. New ref. */
PyObject *ss_store_get(ss_store *s, npy_intp slot);

/* New 1+elem_ndim array with the slots listed in idx (idx NULL: slots 0..k-1).
 * For an unconfigured store returns an empty float64 array. */
PyObject *ss_store_take(ss_store *s, const npy_intp *idx, npy_intp k);

#endif
