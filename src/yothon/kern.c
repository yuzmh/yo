/* kern.c - Kernels, and what builds them.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A call finds the compiled form for the types, lengths and constants of its
   arguments, and launches it.  All that happens only once for each form is
   written in Python, in kern.py: it opens a kernel, runs the body, and finishes
   it.  */

#include "mod.h"
#include <stdlib.h>
#include <string.h>

/* The kernel to which operations are added now.  */

trace_t now;

/* What Python catches to build a kernel again.  If there is an array with it,
   this has to be an argument.  */
static PyObject *retry;

/* Return the open kernel, to which something is added, or fail if there is
   none.  */
yo_kern_t *
opened (void)
{
    if (!now.kern)
        PyErr_SetString (PyExc_RuntimeError,
                         "this only works in a kernel or a function");

    if (now.isleft)
        yo_endif (now.kern);

    now.isleft = false;

    return now.kern;
}

/* Write the value of the array O in the open kernel to V.  An array that is no
   argument yet makes Python build the kernel again.  */
int
toval (PyObject *o, yo_val_t *v)
{
    node_t *n = asarr (o)->node;

    *v = asarr (o)->val;

    if (!n)
        return 0;

    for (Py_ssize_t i = 0; i < PyList_GET_SIZE (now.caps); i++)
    {
        arr_t *cap = asarr (PyList_GET_ITEM (now.caps, i));

        if (cap->node == n)
            return *v = cap->val, 0;
    }

    if (evaluate (n))
        return -1;

    if (n->dev != now.dev)
        PyErr_SetString (PyExc_ValueError,
                         "an array of another device is used in a kernel");
    else
    {
        /* A new array still has these elements after a write to O.  */
        n->refs++;
        PyObject *cap = newarr (n);

        if (cap)
            PyErr_SetObject (retry, cap);

        Py_XDECREF (cap);
    }

    return -1;
}

/* Open a kernel for a device, with a name and a list of the arrays that the
   body uses.  */
static PyObject *
begin (PyObject *self, PyObject *args)
{
    PyObject *dev, *caps;
    const char *name;

    if (!PyArg_ParseTuple (args, "O!sO!", devtype, &dev, &name, &PyList_Type,
                           &caps))
        return NULL;

    now = (trace_t){ .id = now.id };
    now.kern = yo_kernel (asdev (dev)->ctx, name);

    if (!now.kern)
        return yofail ();

    now.dev = Py_NewRef (dev);
    now.caps = Py_NewRef (caps);
    now.id++;

    for (Py_ssize_t i = 0; i < PyList_GET_SIZE (caps); i++)
    {
        arr_t *cap = asarr (PyList_GET_ITEM (caps, i));
        const fact_t *fact = &cap->node->op.out;

        cap->val = yo_argv (now.kern, fact->type, fact->rank, fact->dims);
    }

    Py_RETURN_NONE;
}

/* Close the open kernel, if there is one.  */
static PyObject *
end (PyObject *self, PyObject *args)
{
    yo_kfree (now.kern);
    Py_XDECREF (now.dev);
    Py_XDECREF (now.caps);
    now = (trace_t){ .id = now.id };

    Py_RETURN_NONE;
}

/* Return whether a kernel is open.  */
static PyObject *
inkernel (PyObject *self, PyObject *args)
{
    return PyBool_FromLong (now.kern != NULL);
}

/* Add an argument with a type and a shape.  */
static PyObject *
argument (PyObject *self, PyObject *args)
{
    fact_t fact;

    if (!PyArg_ParseTuple (args, "IO&", &fact.type, toshape, &fact)
        || !opened ())
        return NULL;

    if (now.hasvars)
        return PyErr_SetNone (retry), NULL;

    return newplace (yo_argv (now.kern, fact.type, fact.rank, fact.dims));
}

/* Add memory for one launch.  */
static PyObject *
var (PyObject *self, PyObject *args)
{
    fact_t fact;

    if (!PyArg_ParseTuple (args, "IO&", &fact.type, toshape, &fact)
        || !opened ())
        return NULL;

    now.hasvars = now.iswide = true;

    return newplace (yo_varv (now.kern, fact.type, fact.rank, fact.dims));
}

/* Return a new dynamic length.  */
static PyObject *
length (PyObject *self, PyObject *args)
{
    return opened () ? newlen (yo_dyn (now.kern)) : NULL;
}

/* Return an axis with the length SIZE.  */
static PyObject *
axis (PyObject *self, PyObject *size)
{
    int64_t n;

    return opened () && tosize (size, &n) ? newval (yo_axis (now.kern, n))
                                          : NULL;
}

/* Combine a value over axes with the operation whose code comes first.  If it
   is negative, return the tensor over them, or over all axes of the value if
   there are none.  */
static PyObject *
over (PyObject *self, PyObject *args)
{
    PyObject *const *items = &PyTuple_GET_ITEM (args, 0);
    int count = PyTuple_GET_SIZE (args) - 2;
    yo_val_t vals[yo_maxrank + 1];

    if (count < 0 || count > yo_maxrank)
        return PyErr_Format (PyExc_TypeError,
                             "this needs a value and at most "
                             "%d axes",
                             yo_maxrank);

    int code = PyLong_AsInt (items[0]);

    if ((code == -1 && PyErr_Occurred ()) || !opened ())
        return NULL;

    for (int i = 0; i <= count; i++)
    {
        PyObject *v = tovalue (items[i + 1], NULL);
        int failed = v ? toval (v, &vals[i]) : -1;

        Py_XDECREF (v);

        if (failed)
            return NULL;
    }

    now.iswide |= code >= 0;

    if (code < 0 && !count)
        count = yo_axesof (now.kern, vals[0], yo_maxrank, vals + 1);

    if (count > yo_maxrank)
        return PyErr_Format (PyExc_ValueError,
                             "the value depends on more than %d axes",
                             yo_maxrank);

    if (count <= 0)
        return newval (vals[0]);

    return newval (code < 0
                       ? yo_bindv (now.kern, vals[0], count, vals + 1)
                       : yo_reducev (now.kern, code, vals[0], count, vals + 1));
}

/* Return a value as a tensor over those of the axes in a list that it depends
   on.  */
static PyObject *
bindown (PyObject *self, PyObject *args)
{
    PyObject *o, *list;
    yo_val_t v, all[yo_maxrank], own[yo_maxrank];
    int count = 0;

    if (!PyArg_ParseTuple (args, "O!O!", arrtype, &o, &PyList_Type, &list)
        || !opened () || toval (o, &v))
        return NULL;

    int most = yo_axesof (now.kern, v, yo_maxrank, all);

    for (int i = 0; i < most && i < yo_maxrank; i++)
        for (Py_ssize_t j = 0; j < PyList_GET_SIZE (list); j++)
            if (asarr (PyList_GET_ITEM (list, j))->val.id == all[i].id)
                own[count++] = all[i];

    return count ? newval (yo_bindv (now.kern, v, count, own)) : Py_NewRef (o);
}

/* Loops and conditions.  */

/* Read the condition of a loop or a block.  */
static int
condition (PyObject *o, yo_val_t *v)
{
    PyObject *x = opened () ? tovalue (o, NULL) : NULL;
    fact_t fact;
    int failed = -1;

    if (x && !getfact (x, &fact))
    {
        if (fact.type == yo_bool)
            failed = toval (x, v);
        else
            PyErr_SetString (PyExc_TypeError, "a condition has the type u1; "
                                              "use a comparison");
    }

    Py_XDECREF (x);

    return failed;
}

/* Begin a loop with a count, a condition or both.  */
static PyObject *
beginloop (PyObject *self, PyObject *args)
{
    PyObject *count, *when;
    int64_t n = INT64_MAX;
    yo_val_t cond;

    if (!PyArg_ParseTuple (args, "OO", &count, &when)
        || (count != Py_None && !tosize (count, &n)) || !opened ())
        return NULL;

    now.iswide = true;

    if (when == Py_None)
        return newval (yo_loop (now.kern, n));

    return condition (when, &cond) ? NULL
                                   : newval (yo_while (now.kern, cond, n));
}

/* End the innermost loop, which only goes on if O is true or None.  */
static PyObject *
endloop (PyObject *self, PyObject *o)
{
    yo_val_t cond;

    if (!opened () || (o != Py_None && condition (o, &cond)))
        return NULL;

    if (o == Py_None)
        yo_endloop (now.kern);
    else
        yo_endwhile (now.kern, cond);

    Py_RETURN_NONE;
}

/* Begin a block that only runs if O is true.  */
static PyObject *
beginif (PyObject *self, PyObject *o)
{
    yo_val_t cond;

    if (condition (o, &cond))
        return NULL;

    yo_if (now.kern, cond);

    Py_RETURN_NONE;
}

/* End a block of a condition, which may still get another one.  */
static PyObject *
endif (PyObject *self, PyObject *args)
{
    now.isleft = opened ();

    return now.isleft ? Py_NewRef (Py_None) : NULL;
}

/* Begin the other block of the condition that has just ended.  */
static PyObject *
beginelse (PyObject *self, PyObject *args)
{
    if (!now.isleft)
        return PyErr_Format (PyExc_RuntimeError,
                             "other() comes right after the block of a when()");

    now.isleft = false;
    yo_else (now.kern);

    Py_RETURN_NONE;
}

/* Compiled kernels.  */

static PyTypeObject *formtype;

/* Return O as a compiled kernel, without a check.  */
form_t *
asform (void *o)
{
    return o;
}

/* Return a new object for the compiled kernel FN, which this takes, with COUNT
   arguments.  */
PyObject *
newform (yo_kern_t *kern, int count)
{
    static int64_t lastid;
    form_t *form = asform (formtype->tp_alloc (formtype, count));

    if (!form)
        return yo_kfree (kern), NULL;

    form->kern = kern;
    form->id = ++lastid;

    return &form->ob_base.ob_base;
}

/* Free a compiled kernel.  */
static void
freeform (PyObject *self)
{
    PyTypeObject *type = Py_TYPE (self);
    form_t *form = asform (self);

    yo_buffree (form->bits);
    yo_kfree (form->kern);
    Py_XDECREF (form->caps);
    Py_XDECREF (form->dev);
    type->tp_free (self);
    Py_DECREF (type);
}

/* Return whether the kernel F only stores into its last argument, and knows all
   lengths.  */
static bool
ispure (const yo_kern_t *f)
{
    int count = yo_kargs (f);

    for (int i = 0; i < count; i++)
    {
        if (yo_argisout (f, i) != (i == count - 1))
            return false;

        for (int j = 0; j < yo_argrank (f, i); j++)
            if (yo_isdyn (yo_argdim (f, i, j)))
                return false;
    }

    return true;
}

/* Finish the open kernel, and compile it if it cannot become a part of others.
   This gets the types of the parameters that are numbers, with 0 for arrays,
   the number of results, and whether one is returned alone.  */
static PyObject *
compile (PyObject *self, PyObject *args)
{
    PyObject *types;
    int nouts, isone;

    if (!PyArg_ParseTuple (args, "O!ip", &PyTuple_Type, &types, &nouts, &isone)
        || !opened ())
        return NULL;

    bool canwait = nouts == 1 && isone && ispure (now.kern);

    if (!canwait && yo_compile (now.kern))
        return yofail ();

    int count = PyTuple_GET_SIZE (types);
    PyObject *o = newform (now.kern, count);

    now.kern = NULL;

    if (!o)
        return NULL;

    form_t *form = asform (o);

    form->dev = Py_NewRef (now.dev);
    form->caps = Py_NewRef (now.caps);
    form->nouts = nouts;
    form->isone = isone;
    form->canwait = canwait;
    form->iswide = now.iswide;
    form->cost = now.cost;

    for (int i = 0; i < count; i++)
    {
        form->types[i] = PyLong_AsUnsignedLong (PyTuple_GET_ITEM (types, i));
        form->nnums += form->types[i] != 0;
    }

    return o;
}

/* Launch a kernel on the N buffers BUFS, the numbers BITS, and the NOUTS
   buffers OUTS for its results.  BUFS has room for all of them.  */
int
launchform (form_t *form, int n, yo_buf_t **bufs, const int64_t *bits,
            int nouts, yo_buf_t *const *outs)
{
    int64_t count = form->nnums;

    if (count)
    {
        if (!form->bits)
            form->bits = yo_bufnewv (yo_kctx (form->kern), yo_i64, 1, &count);

        if (!form->bits
            || yo_bufwrite (form->bits, 0, bits, count * sizeof *bits))
            return yofail (), -1;

        bufs[n++] = form->bits;
    }

    for (int i = 0; i < nouts; i++)
        bufs[n++] = outs[i];

    return yo_launchv (form->kern, n, bufs) ? yofail (), -1 : 0;
}

/* Return the length WANT of a result for the buffers of the COUNT arguments
   that come first.  If it is dynamic, these tell it.  */
static int64_t
findlength (yo_kern_t *f, int64_t want, int count, yo_buf_t *const *bufs)
{
    /* The difference of lengths that depend on the same one.  */
    const int64_t most = (int64_t)1 << 38;

    for (int i = 0; i < count && yo_isdyn (want); i++)
        for (int j = 0; j < yo_argrank (f, i); j++)
        {
            int64_t n = yo_argdim (f, i, j);

            if (yo_isdyn (n) && n - want < most && want - n < most)
                return yo_bufdim (bufs[i], j) + want - n;
        }

    return want;
}

/* Return a new reference to memory with the type and the shape FACT for a
   result.  If OUT is an array, use its memory, unless something else needs what
   is in it.  */
static node_t *
memoryfor (PyObject *dev, const fact_t *fact, PyObject *out)
{
    if (!out)
        return newmem (dev, fact);

    node_t *n = isarr (out) ? asarr (out)->node : NULL;

    if (!n)
        return PyErr_Format (PyExc_TypeError, "out= is an array, not %T", out),
               NULL;

    const fact_t *have = &n->op.out;

    if (have->type != fact->type || have->rank != fact->rank
        || memcmp (have->dims, fact->dims, fact->rank * sizeof *fact->dims))
        return PyErr_Format (PyExc_ValueError, "out= has another type or shape "
                                               "than the result"),
               NULL;

    if (n->dev && n->dev != dev)
        return PyErr_Format (PyExc_ValueError, "out= is on another device"),
               NULL;

    if (!n->buf || !issole (n))
        return newmem (dev, fact);

    n->refs++;

    return n;
}

/* Let the array OUT have the memory N, whose reference this takes.  */
static void
setnode (PyObject *out, node_t *n)
{
    nodefree (asarr (out)->node);
    asarr (out)->node = n;
}

/* Find the type and the shape of the argument I, which is a result, for the
   COUNT arguments that come first.  */
static void
findfact (const form_t *form, int i, int count, yo_buf_t *const *bufs,
          fact_t *fact)
{
    yo_kern_t *f = form->kern;

    fact->type = yo_argtype (f, i);
    fact->rank = yo_argrank (f, i);

    for (int j = 0; j < fact->rank; j++)
        fact->dims[j] = findlength (f, yo_argdim (f, i, j), count, bufs);
}

/* Find the bits of the number O.  */
static int
readnumber (PyObject *o, yo_type_t type, int64_t *bits)
{
    if (isnumber (o) && (isfloat (type) || !PyFloat_Check (o)))
        return tobits (o, type, bits);

    return fail (PyExc_TypeError, "%R is no %s", o,
                 isfloat (type) ? "number" : "integer");
}

/* Get the array O ready as the argument I.  */
static int
readarray (const form_t *form, int i, PyObject *o)
{
    node_t *n = tomemory (o);

    if (!n)
        return -1;

    if (n->dev != form->dev)
        return fail (PyExc_ValueError,
                     "the arrays are on different devices; use to()");

    return yo_argisout (form->kern, i) ? makeown (asarr (o)) : 0;
}

/* Read the arrays and numbers ARGS.  Return how many buffers these are, or -1
   after an error.  */
static int
readargs (const form_t *form, PyObject *const *args, yo_buf_t **bufs,
          int64_t *bits)
{
    int ncaps = PyList_GET_SIZE (form->caps), n = ncaps;

    for (Py_ssize_t i = 0; i < Py_SIZE (form); i++)
        if (form->types[i] ? readnumber (args[i], form->types[i], bits++)
                           : readarray (form, n++, args[i]))
            return -1;

    /* All arrays have their final memory now.  */
    n = 0;

    for (int i = 0; i < ncaps; i++)
        bufs[n++] = asarr (PyList_GET_ITEM (form->caps, i))->node->buf;

    for (Py_ssize_t i = 0; i < Py_SIZE (form); i++)
        if (!form->types[i])
            bufs[n++] = asarr (args[i])->node->buf;

    return n;
}

/* Launch a kernel with the arrays and numbers ARGS.  If GIVEN is not NULL, it
   has an array for each result.  */
static PyObject *
launch (form_t *form, Py_ssize_t count, PyObject *const *args,
        PyObject *const *given)
{
    int nouts = form->nouts;
    node_t *mem[nouts + 1];
    yo_buf_t *bufs[yo_kargs (form->kern) + 1], *outs[nouts + 1];

    /* There may be no results.  */
    outs[0] = NULL;

    int64_t bits[count + 1];

    int n = readargs (form, args, bufs, bits), first = n + !!form->nnums;
    int done = 0;

    if (n < 0)
        return NULL;

    for (; done < nouts; done++)
    {
        PyObject *out = given ? given[done] : NULL;
        node_t *old = out && isarr (out) ? asarr (out)->node : NULL;
        bool isused = false;
        fact_t fact;

        for (int i = 0; i < n; i++)
            isused |= old && bufs[i] == old->buf;

        findfact (form, first + done, n, bufs, &fact);

        /* Another reference keeps what the kernel still reads.  */
        old = isused ? old : NULL;

        if (old)
            old->refs++;

        mem[done] = memoryfor (form->dev, &fact, out);
        nodefree (old);

        if (!mem[done])
            break;

        outs[done] = mem[done]->buf;
    }

    PyObject *all = NULL;

    if (done == nouts && !launchform (form, n, bufs, bits, nouts, outs))
        all = PyTuple_New (nouts);

    for (int i = 0; i < done; i++)
    {
        PyObject *out = all && given ? Py_NewRef (given[i]) : NULL;

        if (out)
            setnode (out, mem[i]);
        else
            out = newarr (mem[i]);

        if (all && out)
            PyTuple_SET_ITEM (all, i, out);
        else
            Py_XDECREF (out);
    }

    if (!all || PyErr_Occurred ())
        return Py_XDECREF (all), NULL;

    if (nouts && !form->isone)
        return all;

    PyObject *one = Py_NewRef (nouts ? PyTuple_GET_ITEM (all, 0) : Py_None);

    Py_DECREF (all);

    return one;
}

/* Return the result of a kernel for the arrays and numbers ARGS, which is
   computed when it is needed.  If OUT is not NULL, compute it to this array. */
static PyObject *
callform (form_t *form, Py_ssize_t count, PyObject *const *args, PyObject *out)
{
    int ncaps = PyList_GET_SIZE (form->caps), n = 0;
    PyObject *in[ncaps + count + 1], *result = NULL;
    int64_t bits[count + 1];
    int nbits = 0;
    bool failed = false;
    op_t op = { .kind = opcall, .num = form->id };

    findfact (form, yo_kargs (form->kern) - 1, 0, NULL, &op.out);

    for (; n < ncaps; n++)
        in[n] = Py_NewRef (PyList_GET_ITEM (form->caps, n));

    for (Py_ssize_t i = 0; i < count; i++)
        if (!form->types[i])
            in[n++] = Py_NewRef (args[i]);
        else if (readnumber (args[i], form->types[i], &bits[nbits++]))
            failed = true;

    for (int i = 0; i < nbits && !failed; i++)
    {
        op_t num = {
            .kind = opnum, .code = numpos, .num = bits[i], .out.type = yo_i64
        };

        in[n] = newarr (newnode (&num, 0, NULL));
        failed = !in[n];
        n += !failed;
    }

    node_t *v = failed ? NULL : newnode (&op, n, in);

    for (int i = 0; i < n; i++)
        Py_DECREF (in[i]);

    if (!v)
        return NULL;

    v->owner = Py_NewRef (&form->ob_base.ob_base);
    v->depth += form->cost;

    if (!v->dev)
        v->dev = Py_NewRef (form->dev);

    if (v->dev != form->dev)
        PyErr_SetString (PyExc_ValueError,
                         "the arrays are on different devices; use to()");
    else if (out)
    {
        node_t *mem = memoryfor (form->dev, &op.out, out);

        if (mem && !computeto (v, mem->buf))
        {
            setnode (out, mem);
            result = Py_NewRef (out);
        }
        else
            nodefree (mem);
    }
    else if (!form->iswide || !evaluate (v))
    {
        v->refs++;
        result = newarr (v);
    }

    nodefree (v);

    return result;
}

/* Launch FORM for ARGS, or let it wait.  OUT is an array for the result, a
   tuple of them for several, or NULL.  */
static PyObject *
run (form_t *form, Py_ssize_t count, PyObject *const *args, PyObject *out)
{
    if (count != Py_SIZE (form))
        return PyErr_Format (PyExc_TypeError,
                             "the kernel has %zd arguments, not %zd",
                             Py_SIZE (form), count);

    if (form->canwait)
        return callform (form, count, args, out);

    if (!out)
        return launch (form, count, args, NULL);

    if (!form->nouts)
        return PyErr_Format (PyExc_TypeError,
                             "the kernel returns nothing for out=");

    if (form->isone)
        return launch (form, count, args, &out);

    if (!PyTuple_Check (out) || PyTuple_GET_SIZE (out) != form->nouts)
        return PyErr_Format (PyExc_TypeError,
                             "out= is a tuple of %d arrays for this kernel",
                             form->nouts);

    return launch (form, count, args, &PyTuple_GET_ITEM (out, 0));
}

/* Launch a compiled kernel for the arguments ARGS.  */
static PyObject *
callcompiled (PyObject *self, PyObject *args, PyObject *names)
{
    if (names && PyDict_GET_SIZE (names))
        return PyErr_Format (PyExc_TypeError,
                             "a compiled kernel takes no names");

    return run (asform (self), PyTuple_GET_SIZE (args),
                &PyTuple_GET_ITEM (args, 0), NULL);
}

/* What yo_ksave and yo_ktext write.  */
struct text
{
    char *at;
    size_t size;
};

typedef struct text text_t;

/* Append SIZE BYTES to the text USER.  Return 0, or -1 without memory.  */
static int
append (void *user, const void *bytes, size_t size)
{
    text_t *text = user;
    char *more = realloc (text->at, text->size + size + 1);

    if (!more)
        return -1;

    memcpy (more + text->size, bytes, size);
    text->at = more;
    text->size += size;

    return 0;
}

/* Return what WRITE, which is yo_ktext or yo_kasm, tells about a kernel.  */
static PyObject *
describe (PyObject *self, int (*write) (yo_kern_t *, yo_writer_t, void *))
{
    text_t text = { NULL, 0 };
    PyObject *out = NULL;

    if (write (asform (self)->kern, append, &text))
        yofail ();
    else
        out = PyUnicode_FromStringAndSize (text.at, text.size);

    free (text.at);

    return out;
}

/* Return the kernel as MLIR.  */
static PyObject *
dump (PyObject *self, void *user)
{
    return describe (self, yo_ktext);
}

/* Return the kernel as assembly.  */
static PyObject *
getasm (PyObject *self, void *user)
{
    return describe (self, yo_kasm);
}

/* Return what load() gets back: the code, the types of the arguments, how many
   results there are, and whether one is returned alone.  */
static PyObject *
save (PyObject *self, PyObject *args)
{
    form_t *form = asform (self);
    text_t text = { NULL, 0 };
    PyObject *out = NULL;

    if (PyList_GET_SIZE (form->caps))
        return PyErr_Format (PyExc_ValueError,
                             "the kernel uses an array that is no argument, "
                             "which cannot be saved");

    const void *types = form->types;
    Py_ssize_t size = Py_SIZE (form) * sizeof *form->types;

    if (yo_ksave (form->kern, append, &text))
        yofail ();
    else
        out = Py_BuildValue ("y#y#iO", text.at, (Py_ssize_t)text.size, types,
                             size, form->nouts,
                             form->isone ? Py_True : Py_False);

    free (text.at);

    return out;
}

/* Return the kernel that save wrote.  Fail if its parts do not fit.  */
static PyObject *
load (PyObject *self, PyObject *args)
{
    const char *code, *types;
    Py_ssize_t codesize, size;
    int nouts, isone, narrays = 0;
    PyObject *dev;

    if (!PyArg_ParseTuple (args, "O!y#y#ip", devtype, &dev, &code, &codesize,
                           &types, &size, &nouts, &isone))
        return NULL;

    yo_kern_t *kern = yo_kload (asdev (dev)->ctx, code, codesize);
    Py_ssize_t count = size / sizeof (yo_type_t);
    PyObject *o = kern ? newform (kern, count) : yofail ();

    if (!o)
        return NULL;

    form_t *form = asform (o);

    form->dev = Py_NewRef (dev);
    form->caps = PyList_New (0);
    form->nouts = nouts;
    form->isone = isone;
    memcpy (form->types, types, count * sizeof *form->types);

    for (Py_ssize_t i = 0; i < count; i++)
        narrays += !form->types[i];

    form->nnums = count - narrays;

    if (nouts < 0 || narrays + (narrays < count) + nouts != yo_kargs (kern))
        PyErr_SetString (PyExc_ValueError, "these bytes are no saved kernel");

    if (PyErr_Occurred ())
        Py_CLEAR (o);

    return o;
}

/* Return how many steps the kernel has.  */
static PyObject *
getsteps (PyObject *self, void *user)
{
    return PyLong_FromUnsignedLong (yo_ksteps (asform (self)->kern));
}

/* Return the bytes of its temporary memory.  */
static PyObject *
gettemp (PyObject *self, void *user)
{
    return PyLong_FromSize_t (yo_ktmp (asform (self)->kern));
}

/* Return for each buffer its type, the bytes of the lengths of its axes as
   int64_t, and whether the kernel stores to it.  */
static PyObject *
getargs (PyObject *self, void *user)
{
    yo_kern_t *f = asform (self)->kern;
    int count = yo_kargs (f);
    PyObject *out = PyTuple_New (count);

    for (int i = 0; i < count && out; i++)
    {
        int64_t dims[yo_maxrank];
        const void *bytes = dims;
        Py_ssize_t rank = yo_argrank (f, i);

        for (int j = 0; j < rank; j++)
            dims[j] = yo_argdim (f, i, j);

        PyObject *arg = Py_BuildValue ("Iy#O", yo_argtype (f, i), bytes,
                                       rank * (Py_ssize_t)sizeof *dims,
                                       yo_argisout (f, i) ? Py_True : Py_False);

        if (arg)
            PyTuple_SET_ITEM (out, i, arg);
        else
            Py_CLEAR (out);
    }

    return out;
}

/* Functions of Python.  */

/* What Python found out about a parameter.  */
struct param
{
    int isnumber;  /* Whether it is a number that each launch gets.  */
    int isgeneric; /* Whether its type is a parameter of types.  */
    unsigned dyn;  /* A bit for each axis with a dynamic length.  */
};

typedef struct param param_t;

/* A kernel or a function.  The class in Python has the rest.  */
struct body
{
    PyObject_HEAD PyObject *forms;

    /* The last one is for all other arguments too if HASREST is true.  There
       are none before the first call.  */
    param_t *params;
    int count;
    bool hasrest;
    bool hasout; /* Whether a parameter has the name "out".  */
};

typedef struct body body_t;

/* Return O as a function, without a check.  */
static body_t *
asbody (void *o)
{
    return o;
}

/* Return a new function without forms.  */
static PyObject *
newbody (PyTypeObject *type, PyObject *args, PyObject *names)
{
    PyObject *self = type->tp_alloc (type, 0);

    if (self && !(asbody (self)->forms = PyDict_New ()))
        Py_CLEAR (self);

    return self;
}

/* Show the garbage collector what the function refers to.  */
static int
visitbody (PyObject *self, visitproc visit, void *arg)
{
    Py_VISIT (Py_TYPE (self));
    Py_VISIT (asbody (self)->forms);

    return 0;
}

/* Drop what may refer back to the function.  */
static int
clearbody (PyObject *self)
{
    Py_CLEAR (asbody (self)->forms);

    return 0;
}

/* Free a function and its forms.  */
static void
freebody (PyObject *self)
{
    PyTypeObject *type = Py_TYPE (self);

    PyObject_GC_UnTrack (self);
    clearbody (self);
    free (asbody (self)->params);
    type->tp_free (self);
    Py_DECREF (type);
}

/* Set the parameters: whether the last one takes the rest, whether one has the
   name "out", and a tuple with three facts for each of them.  */
static PyObject *
setparams (PyObject *self, PyObject *args)
{
    body_t *func = asbody (self);
    PyObject *list;
    int hasrest, hasout;

    if (!PyArg_ParseTuple (args, "ppO!", &hasrest, &hasout, &PyTuple_Type,
                           &list))
        return NULL;

    int count = PyTuple_GET_SIZE (list);
    param_t *params = calloc (count + 1, sizeof *params);

    if (!params)
        return PyErr_NoMemory ();

    free (func->params);
    func->params = params;
    func->count = count;
    func->hasrest = hasrest;
    func->hasout = hasout;

    for (int i = 0; i < count; i++)
        if (!PyArg_ParseTuple (PyTuple_GET_ITEM (list, i), "ppI",
                               &params[i].isnumber, &params[i].isgeneric,
                               &params[i].dyn))
            return NULL;

    Py_RETURN_NONE;
}

/* Return what a form depends on: a tuple of numbers, and of the constants.  Put
   those of the COUNT arguments that are no constants into REST, and their
   number into NREST.  */
static PyObject *
getkey (const body_t *func, Py_ssize_t count, PyObject *const *args,
        PyObject **rest, Py_ssize_t *nrest)
{
    int64_t list[count * (yo_maxrank + 2) + 1];
    PyObject *key = PyTuple_New (count + 1);
    size_t n = 0;

    *nrest = 0;

    for (Py_ssize_t i = 0; i < count && key; i++)
    {
        const param_t *param = &func->params[Py_MIN (i, func->count - 1)];
        PyObject *o = args[i], *constant = Py_None;

        if (isarr (o))
        {
            const node_t *node = asarr (o)->node;

            if (!node)
            {
                PyErr_SetString (PyExc_RuntimeError, "a value of a kernel is "
                                                     "used after its end");

                Py_CLEAR (key);
                break;
            }

            const fact_t *fact = &node->op.out;

            rest[(*nrest)++] = o;
            list[n++] = (int64_t)fact->type << 32 | fact->rank;
            list[n++] = (intptr_t)node->dev;

            for (int j = 0; j < fact->rank; j++)
                list[n++] = param->dyn >> j & 1 ? -1 : fact->dims[j];
        }
        else if (param->isnumber && isnumber (o))
        {
            rest[(*nrest)++] = o;
            list[n++] = param->isgeneric ? numtype (o, 0) : 0;
        }
        else if (PyFloat_CheckExact (o))
        {
            word_t num = { .r = PyFloat_AS_DOUBLE (o) };

            list[n++] = -1;
            list[n++] = num.i;
        }
        else if ((PyObject_CheckBuffer (o) && !PyBytes_Check (o))
                 || PyList_Check (o) || PyDict_Check (o))
        {
            PyErr_Format (PyExc_TypeError,
                          "argument %zd is a %T; use device.array() for "
                          "numbers, or a tuple for a constant",
                          i + 1, o);

            Py_CLEAR (key);
            break;
        }
        else
        {
            /* Numbers of different types are equal.  */
            list[n++] = -2;
            list[n++] = (intptr_t)Py_TYPE (o);
            constant = o;
        }

        PyTuple_SET_ITEM (key, i + 1, Py_NewRef (constant));
    }

    if (!key)
        return NULL;

    const void *bytes = list;

    PyObject *facts = PyBytes_FromStringAndSize (bytes, (n * sizeof *list));

    if (!facts)
        return Py_DECREF (key), NULL;

    PyTuple_SET_ITEM (key, 0, facts);

    return key;
}

/* Return the form for a tuple of arguments, which Python makes if there is
   none.  */
static PyObject *
findform (PyObject *self, PyObject *args, PyObject **rest, Py_ssize_t *nrest)
{
    body_t *func = asbody (self);
    PyObject *form, *key = getkey (func, PyTuple_GET_SIZE (args),
                                   &PyTuple_GET_ITEM (args, 0), rest, nrest);

    if (!key || PyDict_GetItemRef (func->forms, key, &form) < 0)
        return Py_XDECREF (key), NULL;

    if (!form)
    {
        form = PyObject_CallMethod (self, "_build", "O", args);

        if (form && !Py_IS_TYPE (form, formtype))
        {
            PyErr_SetString (PyExc_TypeError,
                             "_build() returns a compiled kernel");

            Py_CLEAR (form);
        }

        if (form && PyDict_SetItem (func->forms, key, form))
            Py_CLEAR (form);
    }

    Py_DECREF (key);

    return form;
}

/* Call a kernel for ARGS and NAMES.  The first call for some types and shapes
   runs the body.  */
static PyObject *
callbody (PyObject *self, PyObject *args, PyObject *names)
{
    body_t *func = asbody (self);
    Py_ssize_t count = PyTuple_GET_SIZE (args), nrest;
    PyObject *rest[count + 1], *out = NULL;
    bool fits = func->hasrest ? count + 1 >= func->count
                              : count == func->count && count;

    if (names && PyDict_GET_SIZE (names) == 1 && !func->hasout)
        out = PyDict_GetItemString (names, "out");

    /* Python puts the arguments in order, and calls again if this is no part
       of another kernel.  */
    if ((names && !out) || now.kern || !fits)
    {
        PyObject *call = PyObject_GetAttrString (self, "_call");
        PyObject *result = call ? PyObject_Call (call, args, names) : NULL;

        Py_XDECREF (call);

        return result;
    }

    PyObject *form = findform (self, args, rest, &nrest);
    PyObject *result
        = form ? run (asform (form), nrest, rest, out == Py_None ? NULL : out)
               : NULL;

    Py_XDECREF (form);

    return result;
}

/* Return the compiled form for a tuple of arguments.  */
static PyObject *
findfor (PyObject *self, PyObject *args)
{
    Py_ssize_t nrest;
    PyObject *rest[PyTuple_GET_SIZE (args) + 1];

    PyObject *form = findform (self, args, rest, &nrest);

    if (form && yo_compile (asform (form)->kern))
        return Py_DECREF (form), yofail ();

    return form;
}

/* Free all forms.  */
static PyObject *
forget (PyObject *self, PyObject *args)
{
    PyDict_Clear (asbody (self)->forms);

    Py_RETURN_NONE;
}

/* Add kernels and what their bodies use to MODULE.  */
int
addkern (PyObject *module)
{
    static PyMethodDef funcmethods[]
        = { { "_find", findfor, METH_O, NULL },
            { "_setparams", setparams, METH_VARARGS, NULL },
            { "clear", forget, METH_NOARGS, "Forget all compiled forms." },
            { 0 } };

    static PyType_Slot funcslots[] = { { Py_tp_new, newbody },
                                       { Py_tp_dealloc, freebody },
                                       { Py_tp_traverse, visitbody },
                                       { Py_tp_clear, clearbody },
                                       { Py_tp_call, callbody },
                                       { Py_tp_methods, funcmethods },
                                       { 0 } };

    static PyGetSetDef formproperties[]
        = { { "text", dump, NULL, "The kernel as MLIR.", NULL },
            { "asm", getasm, NULL, "The machine code of all steps.", NULL },
            { "steps", getsteps, NULL, "The number of steps.", NULL },
            { "temp_bytes", gettemp, NULL, "The bytes of temporary memory.",
              NULL },
            { "_args", getargs, NULL, NULL, NULL },
            { 0 } };

    static PyMethodDef formmethods[]
        = { { "_save", save, METH_NOARGS, NULL }, { 0 } };

    static PyType_Slot formslots[]
        = { { Py_tp_doc, "A function that is ready to run for some types, "
                         "lengths and constants." },
            { Py_tp_dealloc, freeform },
            { Py_tp_call, callcompiled },
            { Py_tp_getset, formproperties },
            { Py_tp_methods, formmethods },
            { 0 } };

    static PyMethodDef functions[]
        = { { "_load", load, METH_VARARGS, NULL },
            { "_begin", begin, METH_VARARGS, NULL },
            { "_end", end, METH_NOARGS, NULL },
            { "_argument", argument, METH_VARARGS, NULL },
            { "_var", var, METH_VARARGS, NULL },
            { "_length", length, METH_NOARGS, NULL },
            { "_compile", compile, METH_VARARGS, NULL },
            { "_over", over, METH_VARARGS, NULL },
            { "_bindown", bindown, METH_VARARGS, NULL },
            { "_loop", beginloop, METH_VARARGS, NULL },
            { "_endloop", endloop, METH_O, NULL },
            { "_if", beginif, METH_O, NULL },
            { "_endif", endif, METH_NOARGS, NULL },
            { "_else", beginelse, METH_NOARGS, NULL },
            { "_axis", axis, METH_O, NULL },
            { "in_kernel", inkernel, METH_NOARGS,
              "Whether a kernel is being built." },
            { 0 } };

    PyType_Spec func = { .name = "yothon._Function",
                         .basicsize = sizeof (body_t),
                         .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE
                                  | Py_TPFLAGS_HAVE_GC,
                         .slots = funcslots };

    PyType_Spec form
        = { .name = "yothon.Compiled",
            .basicsize = sizeof (form_t),
            .itemsize = sizeof (yo_type_t),
            .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
            .slots = formslots };

    /* No handler for the errors of a body should catch this one.  */
    retry = PyErr_NewException ("yothon.Retry", PyExc_BaseException, NULL);
    formtype = newtype (module, &form);

    return retry && formtype && newtype (module, &func)
                   && !PyModule_AddObjectRef (module, "_Retry", retry)
               ? PyModule_AddFunctions (module, functions)
               : -1;
}
