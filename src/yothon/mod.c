/* mod.c - The native part of the module.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "mod.h"

static PyObject *yoerror;

/* Raise the last error of Yo, and return NULL.  */
void *
yofail (void)
{
    PyErr_SetString (yoerror, yo_error ());

    return NULL;
}

/* Create the type SPEC, and add it to MODULE.  */
PyTypeObject *
newtype (PyObject *module, PyType_Spec *spec)
{
    void *type = PyType_FromSpec (spec);

    return type && !PyModule_AddType (module, type) ? type : NULL;
}

/* Lengths and shapes.  */

/* Read the length O, which may be dynamic, to the int64_t SIZE.  Return 0 after
   an error, as "O&" wants it.  */
int
tosize (PyObject *o, void *size)
{
    int64_t *n = size;

    if (isarr (o) && asarr (o)->size)
        *n = asarr (o)->size;
    else if (PyIndex_Check (o))
        *n = PyLong_AsLongLong (o);
    else
        PyErr_Format (PyExc_TypeError, "%R is not a length", o);

    return !PyErr_Occurred ();
}

/* Read the shape O, a length or a sequence of them, to the fact_t FACT.  Return
   0 after an error.  */
int
toshape (PyObject *o, void *fact)
{
    fact_t *out = fact;

    if (PyIndex_Check (o) || isarr (o))
    {
        out->rank = 1;

        return tosize (o, out->dims);
    }

    PyObject *list
        = PySequence_Fast (o, "a shape is a length or a sequence of them");

    if (!list)
        return 0;

    Py_ssize_t count = PySequence_Fast_GET_SIZE (list);
    bool good = count <= yo_maxrank;

    if (!good)
        PyErr_Format (PyExc_ValueError, "an array has at most %d dimensions",
                      yo_maxrank);

    for (Py_ssize_t i = 0; i < count && good; i++)
        good = tosize (PySequence_Fast_GET_ITEM (list, i), &out->dims[i]);

    out->rank = count;
    Py_DECREF (list);

    return good;
}

/* Return the shape of FACT as a tuple.  */
PyObject *
fromshape (const fact_t *fact)
{
    PyObject *out = PyTuple_New (fact->rank);

    for (int i = 0; i < fact->rank && out; i++)
    {
        int64_t n = fact->dims[i];
        PyObject *dim = yo_isdyn (n) ? newlen (n) : PyLong_FromLongLong (n);

        if (dim)
            PyTuple_SET_ITEM (out, i, dim);
        else
            Py_CLEAR (out);
    }

    return out;
}

/* Types.  */

/* Return the name of the type with a number.  */
static PyObject *
typename (PyObject *self, PyObject *type)
{
    char name[16];
    unsigned long n = PyLong_AsUnsignedLong (type);

    return PyErr_Occurred () ? NULL
                             : PyUnicode_FromString (yo_typename (n, name));
}

/* Return the number of the type with a name, or 0.  */
static PyObject *
typeby (PyObject *self, PyObject *name)
{
    const char *text = PyUnicode_AsUTF8 (name);

    return text ? PyLong_FromUnsignedLong (yo_typeby (text)) : NULL;
}

/* Sorting and scans.  */

/* Return the threads for work on the device of N.  */
static int
countthreads (const node_t *n)
{
    return yo_device (asdev (n->dev)->ctx)->cores;
}

/* Return new memory for a result like N, but with elements of a type.  */
static node_t *
newlike (const node_t *n, yo_type_t type)
{
    fact_t out = n->op.out;

    out.type = type;

    return newmem (n->dev, &out);
}

/* Sort the rows of an array, or return the positions that do.  */
static PyObject *
sortarray (PyObject *self, PyObject *args)
{
    PyObject *o;
    int wantplaces;

    if (!PyArg_ParseTuple (args, "Op", &o, &wantplaces))
        return NULL;

    node_t *in = tomemory (o);

    if (!in)
        return NULL;

    const fact_t *fact = &in->op.out;
    node_t *out = newlike (in, wantplaces ? yo_i32 : fact->type);

    if (!out)
        return NULL;

    size_t rows = fact->dims[0], count = fact->dims[1];

    if (sort (fact->type, yo_bufdata (in->buf), yo_bufdata (out->buf), rows,
              count, wantplaces, countthreads (in)))
        return nodefree (out), PyErr_NoMemory ();

    return newarr (out);
}

/* Scan the second of three axes.  */
static PyObject *
scanarray (PyObject *self, PyObject *args)
{
    PyObject *o;
    int code;

    if (!PyArg_ParseTuple (args, "Oi", &o, &code))
        return NULL;

    node_t *in = tomemory (o);
    node_t *out = in ? newlike (in, in->op.out.type) : NULL;

    if (!out)
        return NULL;

    scan (in->op.out.type, code, yo_bufdata (in->buf), yo_bufdata (out->buf),
          in->op.out.dims, countthreads (in));

    return newarr (out);
}

/* The module.  */

/* Fill MODULE.  Return -1 after an error.  */
static int
setup (PyObject *module)
{
    static PyMethodDef functions[]
        = { { "_typename", typename, METH_O, NULL },
            { "_typeby", typeby, METH_O, NULL },
            { "_sort", sortarray, METH_VARARGS, NULL },
            { "_scan", scanarray, METH_VARARGS, NULL },
            { 0 } };

    yoerror = PyErr_NewException ("yothon.Error", PyExc_RuntimeError, NULL);

    return PyModule_AddObjectRef (module, "Error", yoerror)
                   || PyModule_AddFunctions (module, functions)
                   || PyModule_AddIntConstant (module, "_version",
                                               yo_version ())
                   || adddev (module) || addarr (module) || addfn (module)
               ? -1
               : 0;
}

/* Return the definition of the module.  */
PyMODINIT_FUNC
PyInit__core (void)
{
    static PyModuleDef_Slot slots[] = { { Py_mod_exec, setup }, { 0 } };

    static PyModuleDef definition = { .m_base = PyModuleDef_HEAD_INIT,
                                      .m_name = "yothon._core",
                                      .m_slots = slots };

    return PyModuleDef_Init (&definition);
}
