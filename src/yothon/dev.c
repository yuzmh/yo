/* dev.c - Devices, and data from Python.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "mod.h"
#include <stdlib.h>
#include <string.h>

/* Data.  */

/* Read the type and the shape of a buffer.  */
static int
readview (const Py_buffer *view, fact_t *out)
{
    const char *format = view->format ? view->format : "B";
    unsigned bits = view->itemsize * 8;

    format += strchr ("@=<", *format) && *format;
    out->type = 0;

    if (*format && !format[1])
        out->type = strchr ("bhilqn", *format)    ? yo_sint (bits)
                    : strchr ("BHILQN?", *format) ? yo_uint (bits)
                    : *format == 'e'              ? yo_f16
                    : *format == 'f'              ? yo_f32
                    : *format == 'd'              ? yo_f64
                                                  : 0;

    if (!out->type)
        return fail (PyExc_TypeError,
                     "a buffer with the format '%s' is no array", format);

    if (view->ndim > yo_maxrank)
        return fail (PyExc_ValueError, "an array has at most %d dimensions",
                     yo_maxrank);

    out->rank = view->ndim;

    for (int i = 0; i < view->ndim; i++)
        out->dims[i] = view->shape[i];

    return 0;
}

/* Return the array with the elements BYTES.  */
static PyObject *
create (PyObject *dev, const fact_t *fact, const void *bytes)
{
    if (now.kern)
        return newval (
            yo_datav (opened (), bytes, fact->type, fact->rank, fact->dims));

    if (!dev)
        return PyErr_Format (PyExc_ValueError, "no operand tells the device; "
                                               "use device.array()");

    node_t *n = newmem (dev, fact);

    if (n && yo_bufwrite (n->buf, 0, bytes, yo_bufsize (n->buf)))
        return nodefree (n), yofail ();

    return newarr (n);
}

/* Copy the elements of the buffer or the list O to an array of the device DEV,
   or to a constant of the open kernel.  A list becomes F64 if TYPE has more
   digits than F32.  */
PyObject *
fromdata (PyObject *o, PyObject *dev, yo_type_t type)
{
    Py_buffer view;
    fact_t fact;
    void *copy = NULL;
    PyObject *out = NULL;

    /* Lists are rare enough for Python, which returns a buffer.  */
    if (!PyObject_CheckBuffer (o))
    {
        PyObject *module = PyImport_ImportModule ("yothon.arr");

        PyObject *data
            = module
                  ? PyObject_CallMethod (module, "_readlist", "Oi", o,
                                         isfloat (type) && yo_width (type) > 32)
                  : NULL;

        out = data ? fromdata (data, dev, type) : NULL;
        Py_XDECREF (data);
        Py_XDECREF (module);

        return out;
    }

    if (PyObject_GetBuffer (o, &view, PyBUF_FULL_RO))
        return NULL;

    if (readview (&view, &fact))
        goto end;

    if (!PyBuffer_IsContiguous (&view, 'C'))
    {
        copy = malloc (view.len);

        if (!copy)
        {
            PyErr_NoMemory ();

            goto end;
        }

        if (PyBuffer_ToContiguous (copy, &view, view.len, 'C'))
            goto end;
    }

    out = create (dev, &fact, copy ? copy : view.buf);

    /* Python has a byte for each bool.  */
    if (view.format && strchr (view.format, '?'))
        out = cast (out, yo_bool);

end:
    free (copy);
    PyBuffer_Release (&view);

    return out;
}

/* Devices.  */

PyTypeObject *devtype;

/* Open a device with a name, the most threads or 0, and whether to use the
   cache on disk.  */
static PyObject *
opendev (PyObject *self, PyObject *args)
{
    PyObject *name;
    unsigned threads;
    int usecache;

    if (!PyArg_ParseTuple (args, "UIp", &name, &threads, &usecache))
        return NULL;

    yo_ctx_t *ctx = yo_openx (PyUnicode_AsUTF8 (name), threads,
                              usecache ? 0 : yo_nocache);

    if (!ctx)
        return yofail ();

    PyObject *o = devtype->tp_alloc (devtype, 0);

    if (!o)
        return yo_close (ctx), NULL;

    device_t *d = asdev (o);

    d->ctx = ctx;
    d->name = Py_NewRef (name);
    d->kernels = PyDict_New ();

    if (!d->kernels)
        Py_CLEAR (o);

    return o;
}

/* Close a device.  */
static void
freedev (PyObject *self)
{
    PyTypeObject *type = Py_TYPE (self);
    device_t *d = asdev (self);

    Py_XDECREF (d->kernels);
    Py_DECREF (d->name);
    yo_close (d->ctx);
    type->tp_free (self);
    Py_DECREF (type);
}

/* Return the number of devices of a KIND.  */
static PyObject *
countdevs (PyObject *self, PyObject *kind)
{
    const char *text = PyUnicode_AsUTF8 (kind);

    return text ? PyLong_FromUnsignedLong (yo_count (text)) : NULL;
}

/* Return new memory with a type and a shape.  */
static PyObject *
empty (PyObject *self, PyObject *args)
{
    fact_t fact;

    if (!PyArg_ParseTuple (args, "IO&", &fact.type, toshape, &fact))
        return NULL;

    return newarr (newmem (self, &fact));
}

/* Use memory for an array, which keeps OWNER.  */
static PyObject *
newwrap (PyObject *self, const fact_t *fact, void *ptr, PyObject *owner)
{
    yo_buf_t *buf = yo_bufwrapv (asdev (self)->ctx, ptr, fact->type, fact->rank,
                                 fact->dims);

    node_t *n = newleaf (self, fact, buf, NULL);

    if (n)
        n->owner = Py_XNewRef (owner);

    return newarr (n);
}

/* Use the memory at an address, with a type and a shape.  */
static PyObject *
wrapptr (PyObject *self, PyObject *args)
{
    PyObject *address;
    fact_t fact;

    if (!PyArg_ParseTuple (args, "OIO&", &address, &fact.type, toshape, &fact))
        return NULL;

    void *ptr = PyLong_AsVoidPtr (address);

    return PyErr_Occurred () ? NULL : newwrap (self, &fact, ptr, NULL);
}

/* Use the memory of a buffer.  */
static PyObject *
wrapdata (PyObject *self, PyObject *o)
{
    PyObject *owner = NULL, *out = NULL;
    fact_t fact;

    if (yo_device (asdev (self)->ctx)->isgpu)
        return PyErr_Format (PyExc_TypeError,
                             "a GPU can only use an address of its memory");

    owner = PyMemoryView_FromObject (o);

    if (!owner)
        return NULL;

    const Py_buffer *view = PyMemoryView_GET_BUFFER (owner);

    if (view->readonly || !PyBuffer_IsContiguous (view, 'C'))
        PyErr_SetString (PyExc_BufferError,
                         "only memory that can be written and has no gaps can "
                         "be used");
    else if (view->format && strchr (view->format, '?'))
        PyErr_SetString (PyExc_TypeError,
                         "Python has a byte for each bool, and Yo a bit");
    else if (!readview (view, &fact))
        out = newwrap (self, &fact, view->buf, owner);

    Py_DECREF (owner);

    return out;
}

/* Copy a buffer, or a list for a type, to an array of this device.  */
static PyObject *
copydata (PyObject *self, PyObject *args)
{
    PyObject *o;
    unsigned type;

    return PyArg_ParseTuple (args, "OI", &o, &type) ? fromdata (o, self, type)
                                                    : NULL;
}

/* Return an array of numbers, which belongs to no device yet, as one of this.
 */
static PyObject *
adopt (PyObject *self, PyObject *o)
{
    if (isarr (o) && asarr (o)->node && !asarr (o)->node->dev)
        asarr (o)->node->dev = Py_NewRef (self);

    return Py_NewRef (o);
}

/* Wait for all work, and fail if some of it did.  */
static PyObject *
waitdev (PyObject *self, PyObject *args)
{
    if (yo_sync (asdev (self)->ctx))
        return yofail ();

    Py_RETURN_NONE;
}

/* Free kept memory, and the kernels for formulas.  */
static PyObject *
trim (PyObject *self, PyObject *args)
{
    PyDict_Clear (asdev (self)->kernels);
    yo_trim (asdev (self)->ctx);

    Py_RETURN_NONE;
}

/* Return whether the device computes with the TYPE that has this number.  */
static PyObject *
supports (PyObject *self, PyObject *type)
{
    yo_type_t n = PyLong_AsUnsignedLong (type);

    return PyErr_Occurred ()
               ? NULL
               : PyBool_FromLong (yo_supports (asdev (self)->ctx, n));
}

/* Return the name that opened the device.  */
static PyObject *
getname (PyObject *self, void *user)
{
    return Py_NewRef (asdev (self)->name);
}

/* Return whether all work is done.  */
static PyObject *
getidle (PyObject *self, void *user)
{
    return PyBool_FromLong (yo_idle (asdev (self)->ctx));
}

/* Return the address of the hipStream_t, or 0.  */
static PyObject *
getqueue (PyObject *self, void *user)
{
    return PyLong_FromVoidPtr (yo_queue (asdev (self)->ctx));
}

/* Return the bytes that the device takes now.  */
static PyObject *
getused (PyObject *self, void *user)
{
    return PyLong_FromSize_t (yo_memused (asdev (self)->ctx));
}

/* Return a dictionary with what is known about the device.  */
static PyObject *
getinfo (PyObject *self, void *user)
{
    const yo_info_t *info = yo_device (asdev (self)->ctx);

    return Py_BuildValue ("{s:s,s:s,s:O,s:I,s:I,s:n,s:n,s:n,s:n}", "name",
                          info->name, "chip", info->chip, "is_gpu",
                          info->isgpu ? Py_True : Py_False, "cores",
                          info->cores, "vector_bits", info->vector, "l1_bytes",
                          info->l1, "l2_bytes", info->l2, "l3_bytes", info->l3,
                          "memory_bytes", info->memory);
}

/* Add the type Device and what opens one to MODULE.  */
int
adddev (PyObject *module)
{
    static PyGetSetDef properties[]
        = { { "name", getname, NULL, "The name, such as \"rocm:0\".", NULL },
            { "is_idle", getidle, NULL,
              "Whether all work is done, without waiting.", NULL },
            { "queue", getqueue, NULL,
              "The address of the hipStream_t of a GPU, or 0.", NULL },
            { "memused", getused, NULL,
              "The bytes that arrays, kernels and kept memory take now.",
              NULL },
            { "info", getinfo, NULL, "What is known about it.", NULL },
            { 0 } };

    static PyMethodDef methods[]
        = { { "_copy", copydata, METH_VARARGS, NULL },
            { "_empty", empty, METH_VARARGS, NULL },
            { "_wrapdata", wrapdata, METH_O, NULL },
            { "_wrapptr", wrapptr, METH_VARARGS, NULL },
            { "_adopt", adopt, METH_O, NULL },
            { "_supports", supports, METH_O, NULL },
            { "sync", waitdev, METH_NOARGS, "Wait until all work is done." },
            { "trim", trim, METH_NOARGS, "Give memory that is not used back." },
            { 0 } };

    static PyType_Slot slots[]
        = { { Py_tp_doc, "A device that has arrays and runs kernels." },
            { Py_tp_dealloc, freedev },
            { Py_tp_getset, properties },
            { Py_tp_methods, methods },
            { 0 } };

    static PyMethodDef functions[]
        = { { "_open", opendev, METH_VARARGS, NULL },
            { "device_count", countdevs, METH_O,
              "Return the number of devices of a kind: \"cpu\", \"rocm\" or "
              "\"cuda\"." },
            { 0 } };

    PyType_Spec spec
        = { .name = "yothon.Device",
            .basicsize = sizeof (device_t),
            .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
            .slots = slots };

    devtype = newtype (module, &spec);

    return devtype ? PyModule_AddFunctions (module, functions) : -1;
}
