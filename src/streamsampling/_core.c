/*
 * streamsampling._core: CPython extension type `Sampler` backing every
 * reservoir algorithm. The Python layer (_api.py) normalises arguments.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>
#define PY_ARRAY_UNIQUE_SYMBOL streamsampling_ARRAY_API
#include <numpy/arrayobject.h>
#define NO_IMPORT_ARRAY /* ss_store.h must not redefine import */
#include "ss_sampler.h"
#include "ss_util.h"
#include "ss_seq.h"

/* Release the GIL for raw-store batches at least this long. */
#define SS_NOGIL_MIN 2048

static const char *alg_names[] = {"R", "L", "RSWRSKIP", "ARes", "AExpJ", "WRSWRSKIP"};

static int alg_is_weighted(int alg)
{
    return alg == SS_ALG_ARES || alg == SS_ALG_AEXPJ || alg == SS_ALG_WRSWRSKIP;
}

/* ------------------------------------------------------------------ */
/* lifecycle                                                           */

static int Sampler_traverse(ss_sampler *self, visitproc visit, void *arg)
{
    if (ss_store_traverse(&self->store, visit, arg)) return -1;
    return ss_rng_traverse(&self->rng, visit, arg);
}

static int Sampler_clear(ss_sampler *self)
{
    ss_store_clear_values(&self->store);
    ss_rng_clear(&self->rng);
    return 0;
}

static void Sampler_dealloc(ss_sampler *self)
{
    PyTypeObject *tp = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    if (self->weakreflist) PyObject_ClearWeakRefs((PyObject *)self);
    ss_store_free(&self->store);
    ss_rng_clear(&self->rng);
    PyMem_Free(self->ord);
    PyMem_Free(self->wbuf);
    PyMem_Free(self->hkey);
    PyMem_Free(self->hslot);
    tp->tp_free((PyObject *)self);
}

static int Sampler_init(ss_sampler *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = {"alg", "n", "dtype", "ordered", "rng", NULL};
    int alg, ordered = 0;
    Py_ssize_t n;
    PyObject *dtype_obj = Py_None, *rng = NULL;
    PyArray_Descr *descr = NULL;

    if (self->rng.gen != NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Sampler is already initialised");
        return -1;
    }
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "inOpO", kwlist, &alg, &n, &dtype_obj,
                                     &ordered, &rng))
        return -1;
    if (alg < SS_ALG_R || alg > SS_ALG_WRSWRSKIP) {
        PyErr_Format(PyExc_ValueError, "unknown algorithm code %d", alg);
        return -1;
    }
    self->single = n < 0;
    if (self->single && alg != SS_ALG_RSWRSKIP && alg != SS_ALG_WRSWRSKIP) {
        PyErr_Format(PyExc_ValueError,
                     "single-element sampling (n=None) supports only RSWRSKIP and WRSWRSKIP, got %s",
                     alg_names[alg]);
        return -1;
    }
    if (!self->single && n == 0) {
        PyErr_SetString(PyExc_ValueError, "n must be a positive integer or None");
        return -1;
    }
    if (self->single && ordered) {
        PyErr_SetString(PyExc_ValueError, "ordered=True requires a multi-element sampler (n given)");
        return -1;
    }
    if (dtype_obj != Py_None && !PyArray_DescrConverter(dtype_obj, &descr)) return -1;

    self->alg = alg;
    self->weighted = alg_is_weighted(alg);
    self->ordered = ordered;
    self->n = self->single ? 1 : (int64_t)n;
    if (!self->single && alg == SS_ALG_WRSWRSKIP) {
        self->wbuf = PyMem_Calloc((size_t)self->n, sizeof(double));
        if (self->wbuf == NULL) {
            Py_XDECREF(descr);
            PyErr_NoMemory();
            return -1;
        }
    }
    if (alg == SS_ALG_ARES || alg == SS_ALG_AEXPJ) {
        self->hkey = PyMem_Calloc((size_t)self->n, sizeof(double));
        self->hslot = PyMem_Calloc((size_t)self->n, sizeof(npy_intp));
        if (self->hkey == NULL || self->hslot == NULL) {
            Py_XDECREF(descr);
            PyErr_NoMemory();
            return -1;
        }
    }
    if (ordered) {
        self->ord = PyMem_Calloc((size_t)self->n, sizeof(int64_t));
        if (self->ord == NULL) {
            Py_XDECREF(descr);
            PyErr_NoMemory();
            return -1;
        }
    }
    int rc = ss_store_init(&self->store, descr, (npy_intp)self->n);
    Py_XDECREF(descr);
    if (rc < 0) return -1;
    if (ss_rng_init(&self->rng, rng) < 0) {
        ss_store_free(&self->store);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* fitting                                                             */

static int enter(ss_sampler *self)
{
    if (self->rng.gen == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Sampler is not initialised");
        return -1;
    }
    if (self->busy) {
        PyErr_SetString(PyExc_RuntimeError,
                        "sampler is already in use (concurrent or re-entrant call)");
        return -1;
    }
    self->busy = 1;
    return 0;
}

static void dispatch(ss_sampler *self, const ss_batch *b)
{
    switch (self->alg) {
    case SS_ALG_R:
        ss_multi_r_fit(self, b);
        break;
    case SS_ALG_L:
        ss_multi_l_fit(self, b);
        break;
    case SS_ALG_RSWRSKIP:
        if (self->single) ss_single_rswrskip_fit(self, b);
        else ss_multi_rswrskip_fit(self, b);
        break;
    case SS_ALG_ARES:
        ss_multi_ares_fit(self, b);
        break;
    case SS_ALG_AEXPJ:
        ss_multi_aexpj_fit(self, b);
        break;
    case SS_ALG_WRSWRSKIP:
        if (self->single) ss_single_wrswrskip_fit(self, b);
        else ss_multi_wrswrskip_fit(self, b);
        break;
    default:
        break;
    }
}

/* Run dispatch under the RNG lock; drop the GIL for long raw batches. */
static int run(ss_sampler *self, const ss_batch *b)
{
    if (ss_rng_acquire(&self->rng) < 0) return -1;
    if (!self->store.is_object && b->count >= SS_NOGIL_MIN) {
        Py_BEGIN_ALLOW_THREADS
        dispatch(self, b);
        Py_END_ALLOW_THREADS
    } else {
        dispatch(self, b);
    }
    ss_rng_release(&self->rng);
    if (self->oom) {
        self->oom = 0;
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

static int check_weights_arg(ss_sampler *self, PyObject *weights)
{
    if (self->weighted && weights == Py_None) {
        PyErr_Format(PyExc_TypeError, "method %s is weighted: weights are required",
                     alg_names[self->alg]);
        return -1;
    }
    if (!self->weighted && weights != Py_None) {
        PyErr_Format(PyExc_ValueError, "method %s is unweighted: weights must not be given",
                     alg_names[self->alg]);
        return -1;
    }
    return 0;
}

static PyObject *Sampler_fit(ss_sampler *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = {"values", "weights", NULL};
    PyObject *values, *weights = Py_None, *keeper = NULL;
    PyArrayObject *warr = NULL;
    char *base = NULL;
    npy_intp count = 0, stride = 0;
    ss_batch b = {0};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O", kwlist, &values, &weights)) return NULL;
    if (enter(self) < 0) return NULL;
    if (check_weights_arg(self, weights) < 0) goto fail;
    keeper = ss_store_batch(&self->store, values, &base, &stride, &count);
    if (keeper == NULL) goto fail;
    b.base = base;
    b.stride = stride;
    b.count = count;
    if (self->weighted) {
        if (PyArray_Check(weights) && PyArray_TYPE((PyArrayObject *)weights) == NPY_DOUBLE &&
            PyArray_ISNOTSWAPPED((PyArrayObject *)weights) &&
            PyArray_ISALIGNED((PyArrayObject *)weights) &&
            PyArray_NDIM((PyArrayObject *)weights) == 1) {
            warr = (PyArrayObject *)Py_NewRef(weights); /* strided view, no copy */
        } else {
            warr = (PyArrayObject *)PyArray_FROMANY(weights, NPY_DOUBLE, 1, 1, NPY_ARRAY_IN_ARRAY);
        }
        if (warr == NULL) goto fail;
        if (PyArray_DIM(warr, 0) != count) {
            PyErr_Format(PyExc_ValueError, "got %zd values but %zd weights", (Py_ssize_t)count,
                         (Py_ssize_t)PyArray_DIM(warr, 0));
            goto fail;
        }
        b.w = PyArray_BYTES(warr);
        b.wstride = PyArray_STRIDE(warr, 0);
    }
    if (count > 0 && run(self, &b) < 0) goto fail;
    Py_DECREF(keeper);
    Py_XDECREF(warr);
    self->busy = 0;
    return Py_NewRef(self);
fail:
    Py_XDECREF(keeper);
    Py_XDECREF(warr);
    self->busy = 0;
    return NULL;
}

static PyObject *Sampler_fit_one(ss_sampler *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = {"x", "w", NULL};
    PyObject *x, *wobj = Py_None, *keeper = NULL;
    double w = 0.0;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O", kwlist, &x, &wobj)) return NULL;
    if (enter(self) < 0) return NULL;
    if (check_weights_arg(self, wobj) < 0) goto fail;
    if (self->weighted) {
        w = PyFloat_AsDouble(wobj);
        if (w == -1.0 && PyErr_Occurred()) goto fail;
    }
    keeper = ss_store_one(&self->store, x);
    if (keeper == NULL) goto fail;
    ss_batch b = {self->store.inbuf, self->store.elsize, (const char *)&w, sizeof(double), 1};
    if (run(self, &b) < 0) goto fail;
    Py_DECREF(keeper);
    self->busy = 0;
    return Py_NewRef(self);
fail:
    Py_XDECREF(keeper);
    self->busy = 0;
    return NULL;
}

/* ------------------------------------------------------------------ */
/* results                                                             */

/*
 * value() / ordvalue() of a multi-element sampler (UnweightedSamplingMulti.jl,
 * WeightedSamplingMulti.jl):
 *  - fewer than n seen, without replacement: the elements seen, in order;
 *  - fewer than n seen, with replacement: resample them to n (by weight for
 *    WRSWRSKIP), in stream order for ordvalue;
 *  - otherwise the reservoir, sorted by stream position for ordvalue.
 */
static PyObject *multi_result(ss_sampler *self, int ordered)
{
    const npy_intp n = (npy_intp)self->n, m = (npy_intp)self->seen_k;
    const int replace = self->alg == SS_ALG_RSWRSKIP || self->alg == SS_ALG_WRSWRSKIP;
    npy_intp *idx = NULL;

    if (m == 0) return ss_store_take(&self->store, NULL, 0);
    if (m < n) {
        if (!replace) return ss_store_take(&self->store, NULL, m);
        if (ss_rng_acquire(&self->rng) < 0) return NULL;
        idx = ss_resample_indices(self->rng.bg, self->alg == SS_ALG_WRSWRSKIP ? self->wbuf : NULL,
                                  m, n, ordered);
        ss_rng_release(&self->rng);
    } else {
        if (!ordered) return ss_store_take(&self->store, NULL, n);
        idx = ss_ord_perm(self->ord, n);
    }
    if (idx == NULL) return PyErr_NoMemory();
    PyObject *res = ss_store_take(&self->store, idx, n);
    free(idx);
    return res;
}

static PyObject *Sampler_value(ss_sampler *self, PyObject *Py_UNUSED(ignored))
{
    if (self->single) {
        if (self->seen_k == 0) Py_RETURN_NONE;
        return ss_store_get(&self->store, 0);
    }
    return multi_result(self, 0);
}

static PyObject *Sampler_ordvalue(ss_sampler *self, PyObject *Py_UNUSED(ignored))
{
    if (!self->ordered) {
        PyErr_SetString(PyExc_ValueError, "not an ordered sampler: create it with ordered=True");
        return NULL;
    }
    return multi_result(self, 1);
}

static PyObject *Sampler_empty(ss_sampler *self, PyObject *Py_UNUSED(ignored))
{
    if (enter(self) < 0) return NULL;
    self->seen_k = 0;
    self->skip_k = 0;
    self->state = 0.0;
    self->total_w = 0.0;
    self->skip_w = 0.0;
    self->hsize = 0;
    self->min_priority = 0.0;
    ss_store_clear_values(&self->store);
    self->busy = 0;
    return Py_NewRef(self);
}

static PyObject *get_nobs(ss_sampler *self, void *c) { return PyLong_FromLongLong(self->seen_k); }
static PyObject *get_n(ss_sampler *self, void *c)
{
    if (self->single) Py_RETURN_NONE;
    return PyLong_FromLongLong(self->n);
}
static PyObject *get_total_weight(ss_sampler *self, void *c)
{
    if (!self->weighted) Py_RETURN_NONE;
    if (!self->single && self->alg == SS_ALG_WRSWRSKIP) return PyFloat_FromDouble(self->state);
    return PyFloat_FromDouble(self->total_w);
}
static PyObject *get_alg(ss_sampler *self, void *c) { return PyLong_FromLong(self->alg); }
static PyObject *get_weighted(ss_sampler *self, void *c) { return PyBool_FromLong(self->weighted); }
static PyObject *get_ordered(ss_sampler *self, void *c) { return PyBool_FromLong(self->ordered); }
static PyObject *get_rng(ss_sampler *self, void *c)
{
    return Py_NewRef(self->rng.gen ? self->rng.gen : Py_None);
}
static PyObject *get_dtype(ss_sampler *self, void *c)
{
    return Py_NewRef(self->store.descr ? (PyObject *)self->store.descr : Py_None);
}

static PyGetSetDef Sampler_getset[] = {
    {"nobs", (getter)get_nobs, NULL, "Number of elements observed so far.", NULL},
    {"n", (getter)get_n, NULL, "Reservoir size, or None for a single-element sampler.", NULL},
    {"total_weight", (getter)get_total_weight, NULL,
     "Sum of the weights observed (weighted methods; None otherwise).", NULL},
    {"_alg", (getter)get_alg, NULL, NULL, NULL},
    {"weighted", (getter)get_weighted, NULL, "Whether the method takes weights.", NULL},
    {"ordered", (getter)get_ordered, NULL, "Whether ordvalue() is available.", NULL},
    {"rng", (getter)get_rng, NULL, "The numpy Generator used for draws.", NULL},
    {"dtype", (getter)get_dtype, NULL, "Element dtype (None until known).", NULL},
    {NULL},
};

/*
 * _load(values, seen_k, total_weight): install a merged with-replacement
 * sample. values: exactly n elements (1 for a single sampler) in the
 * sampler's layout; the sampler must have seen at least n elements in total.
 * A fresh skip is drawn from the merged state.
 */
static PyObject *Sampler_load(ss_sampler *self, PyObject *args)
{
    PyObject *values, *keeper = NULL;
    long long seen;
    double weight;
    char *base;
    npy_intp stride, count;
    if (!PyArg_ParseTuple(args, "OLd", &values, &seen, &weight)) return NULL;
    if (self->alg != SS_ALG_RSWRSKIP && self->alg != SS_ALG_WRSWRSKIP) {
        PyErr_SetString(PyExc_NotImplementedError,
                        "merging is only supported for samplers with replacement");
        return NULL;
    }
    if (self->ordered) {
        PyErr_SetString(PyExc_ValueError, "cannot merge into an ordered sampler");
        return NULL;
    }
    if (seen < self->n) {
        PyErr_SetString(PyExc_ValueError, "_load needs at least n observed elements");
        return NULL;
    }
    if (enter(self) < 0) return NULL;
    keeper = ss_store_batch(&self->store, values, &base, &stride, &count);
    if (keeper == NULL) goto fail;
    if (count != (npy_intp)self->n) {
        PyErr_Format(PyExc_ValueError, "_load needs %lld values, got %zd", (long long)self->n,
                     (Py_ssize_t)count);
        goto fail;
    }
    for (npy_intp i = 0; i < count; i++) ss_store_put(&self->store, i, base + i * stride);
    self->seen_k = (int64_t)seen;
    if (self->single) self->total_w = weight;
    else self->state = weight;
    if (ss_rng_acquire(&self->rng) < 0) goto fail;
    ss_reset_skip(self);
    ss_rng_release(&self->rng);
    Py_DECREF(keeper);
    self->busy = 0;
    Py_RETURN_NONE;
fail:
    Py_XDECREF(keeper);
    self->busy = 0;
    return NULL;
}

/* _fill_state(): (elements seen so far, their weights or None), only while
 * fewer than n elements have been seen (the raw fill phase). */
static PyObject *Sampler_fill_state(ss_sampler *self, PyObject *Py_UNUSED(ignored))
{
    if (self->single || self->seen_k >= self->n) {
        PyErr_SetString(PyExc_ValueError, "_fill_state: sampler is past its fill phase");
        return NULL;
    }
    npy_intp m = (npy_intp)self->seen_k;
    PyObject *vals = ss_store_take(&self->store, NULL, m);
    if (vals == NULL) return NULL;
    PyObject *w;
    if (self->wbuf) {
        w = PyArray_SimpleNew(1, &m, NPY_DOUBLE);
        if (w == NULL) {
            Py_DECREF(vals);
            return NULL;
        }
        if (m) memcpy(PyArray_DATA((PyArrayObject *)w), self->wbuf, (size_t)m * sizeof(double));
    } else {
        w = Py_NewRef(Py_None);
    }
    return Py_BuildValue("(NN)", vals, w);
}

static PyMethodDef Sampler_methods[] = {
    {"fit", (PyCFunction)(void (*)(void))Sampler_fit, METH_VARARGS | METH_KEYWORDS,
     "fit(values, weights=None)\n--\n\nAdd a batch of elements (fast path). Returns self."},
    {"fit_one", (PyCFunction)(void (*)(void))Sampler_fit_one, METH_VARARGS | METH_KEYWORDS,
     "fit_one(x, w=None)\n--\n\nAdd one element. Returns self."},
    {"value", (PyCFunction)Sampler_value, METH_NOARGS,
     "value()\n--\n\nCurrent sample: one element (None if nothing was seen) or an array.\n\n"
     "As in StreamSampling.jl, the sample has the right distribution as a whole but\n"
     "its order is not uniformly random (e.g. the newest replacement sits in the\n"
     "first slots): shuffle it if order matters. itsample() already does."},
    {"ordvalue", (PyCFunction)Sampler_ordvalue, METH_NOARGS,
     "Current sample in stream order (ordered samplers only)."},
    {"_load", (PyCFunction)Sampler_load, METH_VARARGS, NULL},
    {"_fill_state", (PyCFunction)Sampler_fill_state, METH_NOARGS, NULL},
    {"empty", (PyCFunction)Sampler_empty, METH_NOARGS,
     "Reset to the initial state (Julia's empty!). Returns self."},
    {NULL},
};

static PyTypeObject SamplerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "streamsampling._core.Sampler",
    .tp_basicsize = sizeof(ss_sampler),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "Low-level reservoir sampler. Use streamsampling.ReservoirSampler.",
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)Sampler_init,
    .tp_dealloc = (destructor)Sampler_dealloc,
    .tp_traverse = (traverseproc)Sampler_traverse,
    .tp_clear = (inquiry)Sampler_clear,
    .tp_methods = Sampler_methods,
    .tp_getset = Sampler_getset,
    .tp_weaklistoffset = offsetof(ss_sampler, weakreflist),
};

/* ------------------------------------------------------------------ */
/* SeqIndices: AlgD / AlgORDSWR index generator                        */

typedef struct {
    PyObject_HEAD
    ss_seq q;
    ss_rng rng;
    int busy;
} SeqObject;

static int Seq_traverse(SeqObject *self, visitproc visit, void *arg)
{
    return ss_rng_traverse(&self->rng, visit, arg);
}

static int Seq_clear(SeqObject *self)
{
    ss_rng_clear(&self->rng);
    return 0;
}

static void Seq_dealloc(SeqObject *self)
{
    PyTypeObject *tp = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    ss_rng_clear(&self->rng);
    tp->tp_free((PyObject *)self);
}

static int Seq_init(SeqObject *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = {"N", "n", "replace", "rng", NULL};
    long long N, n;
    int replace;
    PyObject *rng;
    if (self->rng.gen != NULL) {
        PyErr_SetString(PyExc_RuntimeError, "SeqIndices is already initialised");
        return -1;
    }
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "LLpO", kwlist, &N, &n, &replace, &rng))
        return -1;
    if (N < 0 || n < 0) {
        PyErr_SetString(PyExc_ValueError, "N and n must be non-negative");
        return -1;
    }
    if (replace && N == 0 && n > 0) {
        PyErr_SetString(PyExc_ValueError, "cannot sample with replacement from an empty stream");
        return -1;
    }
    ss_seq_init(&self->q, replace, (int64_t)N, (int64_t)n);
    return ss_rng_init(&self->rng, rng);
}

static PyObject *Seq_take(SeqObject *self, PyObject *arg)
{
    Py_ssize_t k = PyLong_AsSsize_t(arg);
    if (k == -1 && PyErr_Occurred()) return NULL;
    if (k < 0) {
        PyErr_SetString(PyExc_ValueError, "k must be non-negative");
        return NULL;
    }
    if (self->rng.gen == NULL || self->busy) {
        PyErr_SetString(PyExc_RuntimeError, "SeqIndices is not initialised or already in use");
        return NULL;
    }
    int64_t left = self->q.n - self->q.emitted;
    npy_intp m = (npy_intp)(k < left ? k : left);
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &m, NPY_INT64);
    if (out == NULL) return NULL;
    self->busy = 1;
    if (ss_rng_acquire(&self->rng) < 0) {
        self->busy = 0;
        Py_DECREF(out);
        return NULL;
    }
    npy_intp got;
    int64_t *dst = (int64_t *)PyArray_DATA(out);
    Py_BEGIN_ALLOW_THREADS
    got = ss_seq_take(&self->q, self->rng.bg, dst, m);
    Py_END_ALLOW_THREADS
    ss_rng_release(&self->rng);
    self->busy = 0;
    (void)got;
    return (PyObject *)out;
}

static PyObject *Seq_get_remaining(SeqObject *self, void *c)
{
    return PyLong_FromLongLong(self->q.n - self->q.emitted);
}
static PyObject *Seq_get_n(SeqObject *self, void *c) { return PyLong_FromLongLong(self->q.n); }
static PyObject *Seq_get_N(SeqObject *self, void *c) { return PyLong_FromLongLong(self->q.N); }

static PyGetSetDef Seq_getset[] = {
    {"remaining", (getter)Seq_get_remaining, NULL, "Indices not yet produced.", NULL},
    {"n", (getter)Seq_get_n, NULL, "Total number of indices (AlgD: min(n, N)).", NULL},
    {"N", (getter)Seq_get_N, NULL, "Stream length.", NULL},
    {NULL},
};

static PyMethodDef Seq_methods[] = {
    {"take", (PyCFunction)Seq_take, METH_O,
     "take(k)\n--\n\nNext (up to) k sampled indices: 0-based int64, non-decreasing."},
    {NULL},
};

static PyTypeObject SeqType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "streamsampling._core.SeqIndices",
    .tp_basicsize = sizeof(SeqObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "SeqIndices(N, n, replace, rng): sorted sample indices of a stream of length N "
              "(AlgD without replacement, AlgORDSWR with).",
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)Seq_init,
    .tp_dealloc = (destructor)Seq_dealloc,
    .tp_traverse = (traverseproc)Seq_traverse,
    .tp_clear = (inquiry)Seq_clear,
    .tp_methods = Seq_methods,
    .tp_getset = Seq_getset,
};

/* ------------------------------------------------------------------ */
/* module                                                              */

static struct PyModuleDef coremodule = {
    PyModuleDef_HEAD_INIT, "_core", "C core of streamsampling.", -1, NULL,
};

PyMODINIT_FUNC PyInit__core(void)
{
    import_array();
    if (PyType_Ready(&SamplerType) < 0 || PyType_Ready(&SeqType) < 0) return NULL;
    PyObject *m = PyModule_Create(&coremodule);
    if (m == NULL) return NULL;
    if (PyModule_AddObjectRef(m, "Sampler", (PyObject *)&SamplerType) < 0 ||
        PyModule_AddObjectRef(m, "SeqIndices", (PyObject *)&SeqType) < 0 ||
        PyModule_AddIntConstant(m, "ALG_R", SS_ALG_R) < 0 ||
        PyModule_AddIntConstant(m, "ALG_L", SS_ALG_L) < 0 ||
        PyModule_AddIntConstant(m, "ALG_RSWRSKIP", SS_ALG_RSWRSKIP) < 0 ||
        PyModule_AddIntConstant(m, "ALG_ARES", SS_ALG_ARES) < 0 ||
        PyModule_AddIntConstant(m, "ALG_AEXPJ", SS_ALG_AEXPJ) < 0 ||
        PyModule_AddIntConstant(m, "ALG_WRSWRSKIP", SS_ALG_WRSWRSKIP) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
