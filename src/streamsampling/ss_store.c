#include "ss_store.h"

static int check_descr(PyArray_Descr *d)
{
    if (d->type_num == NPY_OBJECT) return 0;
    if (PyDataType_REFCHK(d)) {
        PyErr_SetString(PyExc_TypeError,
                        "dtypes containing Python objects are only supported as dtype=object");
        return -1;
    }
    if (PyDataType_HASSUBARRAY(d)) {
        PyErr_SetString(PyExc_TypeError,
                        "subarray dtypes are not supported; pass 2-D values instead "
                        "(each row is one element)");
        return -1;
    }
    if (PyDataType_ELSIZE(d) == 0) {
        PyErr_SetString(PyExc_TypeError, "dtype must have a fixed, non-zero itemsize");
        return -1;
    }
    return 0;
}

int ss_store_init(ss_store *s, PyArray_Descr *descr, npy_intp cap)
{
    memset(s, 0, sizeof(*s));
    s->cap = cap;
    if (descr == NULL) return 0;
    if (check_descr(descr) < 0) return -1;
    Py_INCREF(descr);
    if (descr->type_num == NPY_OBJECT) return ss_store_configure(s, descr, 0, NULL);
    s->descr = descr;
    return 0;
}

int ss_store_configure(ss_store *s, PyArray_Descr *descr, int elem_ndim, const npy_intp *elem_shape)
{
    if (check_descr(descr) < 0) {
        Py_DECREF(descr);
        return -1;
    }
    Py_XSETREF(s->descr, descr);
    s->is_object = descr->type_num == NPY_OBJECT;
    if (s->is_object) elem_ndim = 0;
    s->elem_ndim = elem_ndim;
    npy_intp sz = s->is_object ? (npy_intp)sizeof(PyObject *) : PyDataType_ELSIZE(descr);
    for (int i = 0; i < elem_ndim; i++) {
        s->elem_shape[i] = elem_shape[i];
        sz *= elem_shape[i];
    }
    s->elsize = sz;
    size_t alloc = sz > 0 ? (size_t)sz : 1;
    s->data = calloc((size_t)(s->cap > 0 ? s->cap : 1), alloc);
    s->tmp = calloc(2, alloc);
    if (s->data == NULL || s->tmp == NULL) {
        free(s->data);
        free(s->tmp);
        s->data = s->tmp = s->inbuf = NULL;
        PyErr_NoMemory();
        return -1;
    }
    s->inbuf = s->tmp + alloc;
    s->configured = 1;
    return 0;
}

void ss_store_clear_values(ss_store *s)
{
    if (!s->configured || !s->is_object) return;
    PyObject **p = (PyObject **)s->data;
    for (npy_intp i = 0; i < s->cap; i++) Py_CLEAR(p[i]);
}

void ss_store_free(ss_store *s)
{
    ss_store_clear_values(s);
    free(s->data);
    free(s->tmp);
    s->data = s->tmp = s->inbuf = NULL;
    Py_CLEAR(s->descr);
    s->configured = 0;
}

int ss_store_traverse(ss_store *s, visitproc visit, void *arg)
{
    if (!s->configured || !s->is_object) return 0;
    PyObject **p = (PyObject **)s->data;
    for (npy_intp i = 0; i < s->cap; i++) Py_VISIT(p[i]);
    return 0;
}

/* Convert to a C-contiguous aligned array of the store dtype, allowing
 * same_kind casts from existing arrays. */
static PyArrayObject *as_store_array(ss_store *s, PyObject *values)
{
    if (PyArray_Check(values)) {
        if (!PyArray_CanCastArrayTo((PyArrayObject *)values, s->descr, NPY_SAME_KIND_CASTING)) {
            PyErr_Format(PyExc_TypeError,
                         "cannot cast array of dtype %R to sampler dtype %R (same_kind casting)",
                         (PyObject *)PyArray_DESCR((PyArrayObject *)values), (PyObject *)s->descr);
            return NULL;
        }
        Py_INCREF(s->descr);
        return (PyArrayObject *)PyArray_FromAny(values, s->descr, 0, 0,
                                                NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST, NULL);
    }
    if (!PyDataType_HASFIELDS(s->descr)) {
        /* Discover the input's own dtype first so the same_kind check above
         * applies to lists too (no silent float -> int truncation). */
        PyObject *tmp = PyArray_FromAny(values, NULL, 0, 0, 0, NULL);
        if (tmp == NULL) return NULL;
        int tn = PyArray_TYPE((PyArrayObject *)tmp);
        if (!((tn == NPY_OBJECT || tn == NPY_STRING || tn == NPY_UNICODE) &&
              tn != s->descr->type_num)) {
            PyArrayObject *r = as_store_array(s, tmp);
            Py_DECREF(tmp);
            return r;
        }
        /* objects / strings into e.g. datetime64: let numpy parse them. */
        Py_DECREF(tmp);
    }
    Py_INCREF(s->descr);
    return (PyArrayObject *)PyArray_FromAny(values, s->descr, 0, 0, NPY_ARRAY_IN_ARRAY, NULL);
}

/* Lazily inferred flexible dtypes (str/bytes/void) would freeze a fixed width
 * and truncate later, longer elements: store those as Python objects. */
static int infer_as_object(PyArray_Descr *d)
{
    return d->type_num == NPY_OBJECT || d->type_num == NPY_STRING ||
           d->type_num == NPY_UNICODE || d->type_num == NPY_VOID;
}

static int check_shape(ss_store *s, PyArrayObject *arr, int lead)
{
    int nd = PyArray_NDIM(arr);
    int ok = nd == s->elem_ndim + lead;
    for (int i = 0; ok && i < s->elem_ndim; i++)
        ok = PyArray_DIMS(arr)[i + lead] == s->elem_shape[i];
    if (ok) return 0;
    PyObject *want = PyTuple_New(s->elem_ndim);
    if (want == NULL) return -1;
    for (int i = 0; i < s->elem_ndim; i++)
        PyTuple_SET_ITEM(want, i, PyLong_FromSsize_t(s->elem_shape[i]));
    PyObject *got = PyObject_GetAttrString((PyObject *)arr, "shape");
    PyErr_Format(PyExc_ValueError,
                 lead ? "values must have shape (k, *%R) to match the sampler's element shape, got %R"
                      : "element must have shape %R, got %R",
                 want, got);
    Py_DECREF(want);
    Py_XDECREF(got);
    return -1;
}

/* dtype discovery for lazy inference. Returns NULL *without* an exception
 * set when the input is ragged (caller falls back to the object store). */
static PyArrayObject *infer_array(PyObject *values)
{
    PyArrayObject *arr =
        (PyArrayObject *)PyArray_FromAny(values, NULL, 0, 0, NPY_ARRAY_IN_ARRAY, NULL);
    if (arr == NULL && PyErr_ExceptionMatches(PyExc_ValueError)) PyErr_Clear();
    return arr;
}

static PyObject *object_batch(PyObject *values, char **base, npy_intp *count)
{
    if (PyArray_Check(values) && PyArray_TYPE((PyArrayObject *)values) == NPY_OBJECT &&
        PyArray_NDIM((PyArrayObject *)values) == 1) {
        PyArrayObject *arr = PyArray_GETCONTIGUOUS((PyArrayObject *)values);
        if (arr == NULL) return NULL;
        *base = PyArray_BYTES(arr);
        *count = PyArray_DIM(arr, 0);
        return (PyObject *)arr;
    }
    /* Always a fresh list: a __del__ run while we replace slots must not be
     * able to resize the buffer we are reading from. */
    PyObject *lst = PySequence_List(values);
    if (lst == NULL) return NULL;
    *base = (char *)PySequence_Fast_ITEMS(lst);
    *count = PyList_GET_SIZE(lst);
    return lst;
}

/* Can arr be read in place: store dtype, aligned, element shape matching and
 * each element contiguous (any stride along axis 0)? */
static int zero_copy_ok(ss_store *s, PyArrayObject *arr)
{
    if (!PyArray_ISALIGNED(arr) || !PyArray_EquivTypes(PyArray_DESCR(arr), s->descr)) return 0;
    if (PyArray_NDIM(arr) != s->elem_ndim + 1) return 0;
    npy_intp expect = PyDataType_ELSIZE(s->descr);
    for (int d = s->elem_ndim; d >= 1; d--) {
        npy_intp len = PyArray_DIMS(arr)[d];
        if (len != s->elem_shape[d - 1]) return 0;
        if (len > 1 && PyArray_STRIDES(arr)[d] != expect) return 0;
        expect *= len;
    }
    return 1;
}

PyObject *ss_store_batch(ss_store *s, PyObject *values, char **base, npy_intp *stride,
                         npy_intp *count)
{
    if (!s->configured) {
        PyArrayObject *arr;
        if (s->descr == NULL) {
            arr = infer_array(values);
            if (arr == NULL && !PyErr_Occurred()) {
                if (ss_store_configure(s, PyArray_DescrFromType(NPY_OBJECT), 0, NULL) < 0)
                    return NULL;
                goto configured;
            }
        } else {
            arr = as_store_array(s, values);
        }
        if (arr == NULL) return NULL;
        if (PyArray_NDIM(arr) < 1) {
            Py_DECREF(arr);
            PyErr_SetString(PyExc_ValueError,
                            "fit() expects a batch (a sequence or array of elements); use fit_one() "
                            "for a single element");
            return NULL;
        }
        PyArray_Descr *d = PyArray_DESCR(arr);
        int rc;
        if (s->descr == NULL && infer_as_object(d)) {
            rc = ss_store_configure(s, PyArray_DescrFromType(NPY_OBJECT), 0, NULL);
        } else {
            Py_INCREF(d);
            rc = ss_store_configure(s, d, PyArray_NDIM(arr) - 1, PyArray_DIMS(arr) + 1);
        }
        Py_DECREF(arr);
        if (rc < 0) return NULL;
    }
configured:
    if (s->is_object) {
        *stride = (npy_intp)sizeof(PyObject *);
        return object_batch(values, base, count);
    }
    if (PyArray_Check(values) && zero_copy_ok(s, (PyArrayObject *)values)) {
        PyArrayObject *a = (PyArrayObject *)values;
        *base = PyArray_BYTES(a);
        *count = PyArray_DIM(a, 0);
        *stride = PyArray_STRIDE(a, 0);
        return Py_NewRef(values);
    }
    PyArrayObject *arr = as_store_array(s, values);
    if (arr == NULL) return NULL;
    if (check_shape(s, arr, 1) < 0) {
        Py_DECREF(arr);
        return NULL;
    }
    *base = PyArray_BYTES(arr);
    *count = PyArray_DIM(arr, 0);
    *stride = s->elsize;
    return (PyObject *)arr;
}

PyObject *ss_store_one(ss_store *s, PyObject *x)
{
    char *buf;
    if (!s->configured) {
        PyArrayObject *arr;
        if (s->descr == NULL)
            arr = infer_array(x);
        else
            arr = as_store_array(s, x);
        if (arr == NULL && PyErr_Occurred()) return NULL;
        PyArray_Descr *d = arr ? PyArray_DESCR(arr) : NULL;
        int rc;
        if (s->descr == NULL && (d == NULL || infer_as_object(d))) {
            rc = ss_store_configure(s, PyArray_DescrFromType(NPY_OBJECT), 0, NULL);
        } else {
            Py_INCREF(d);
            rc = ss_store_configure(s, d, PyArray_NDIM(arr), PyArray_DIMS(arr));
        }
        Py_XDECREF(arr);
        if (rc < 0) return NULL;
    }
    buf = s->inbuf;
    if (s->is_object) {
        *(PyObject **)buf = x;
        return Py_NewRef(x);
    }
    if (s->elem_ndim == 0) {
        if (PyArray_Pack(s->descr, buf, x) < 0) return NULL;
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = as_store_array(s, x);
    if (arr == NULL) return NULL;
    if (check_shape(s, arr, 0) < 0) {
        Py_DECREF(arr);
        return NULL;
    }
    memcpy(buf, PyArray_BYTES(arr), (size_t)s->elsize);
    return (PyObject *)arr;
}

PyObject *ss_store_get(ss_store *s, npy_intp slot)
{
    char *p = s->data + slot * s->elsize;
    if (s->is_object) {
        PyObject *o = *(PyObject **)p;
        return Py_NewRef(o ? o : Py_None);
    }
    if (s->elem_ndim == 0) return PyArray_Scalar(p, s->descr, NULL);
    Py_INCREF(s->descr);
    PyArrayObject *arr = (PyArrayObject *)PyArray_NewFromDescr(
        &PyArray_Type, s->descr, s->elem_ndim, s->elem_shape, NULL, NULL, 0, NULL);
    if (arr == NULL) return NULL;
    memcpy(PyArray_BYTES(arr), p, (size_t)s->elsize);
    return (PyObject *)arr;
}

PyObject *ss_store_take(ss_store *s, const npy_intp *idx, npy_intp k)
{
    if (!s->configured) {
        npy_intp zero = 0;
        PyArray_Descr *d = s->descr ? s->descr : PyArray_DescrFromType(NPY_DOUBLE);
        if (s->descr) Py_INCREF(d);
        return PyArray_NewFromDescr(&PyArray_Type, d, 1, &zero, NULL, NULL, 0, NULL);
    }
    npy_intp dims[NPY_MAXDIMS];
    dims[0] = k;
    for (int i = 0; i < s->elem_ndim; i++) dims[i + 1] = s->elem_shape[i];
    Py_INCREF(s->descr);
    PyArrayObject *arr = (PyArrayObject *)PyArray_NewFromDescr(
        &PyArray_Type, s->descr, 1 + s->elem_ndim, dims, NULL, NULL, 0, NULL);
    if (arr == NULL) return NULL;
    char *out = PyArray_BYTES(arr);
    for (npy_intp i = 0; i < k; i++) {
        const char *src = s->data + (idx ? idx[i] : i) * s->elsize;
        char *dst = out + i * s->elsize;
        if (s->is_object) {
            PyObject *o = *(PyObject *const *)src;
            if (o == NULL) o = Py_None;
            Py_INCREF(o);
            PyObject *old = *(PyObject **)dst; /* numpy filled with None */
            *(PyObject **)dst = o;
            Py_XDECREF(old);
        } else {
            memcpy(dst, src, (size_t)s->elsize);
        }
    }
    return (PyObject *)arr;
}

int ss_store_gather(ss_store *s, const npy_intp *idx, npy_intp k)
{
    size_t bytes = (size_t)s->cap * (size_t)s->elsize;
    char *old = malloc(bytes > 0 ? bytes : 1);
    if (old == NULL) return -1;
    memcpy(old, s->data, bytes);
    if (s->is_object) {
        PyObject **src = (PyObject **)old, **dst = (PyObject **)s->data;
        for (npy_intp i = 0; i < k; i++) {
            dst[i] = src[idx[i]];
            Py_XINCREF(dst[i]);
        }
        /* each old reference was owned once by its slot */
        for (npy_intp i = 0; i < k; i++) Py_XDECREF(src[i]);
    } else {
        for (npy_intp i = 0; i < k; i++)
            memcpy(s->data + i * s->elsize, old + idx[i] * s->elsize, (size_t)s->elsize);
    }
    free(old);
    return 0;
}
