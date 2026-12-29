/* arr.c - Arrays and values of kernels.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   This has what runs often: operators, keys and buffers.  The other methods
   are written in Python.  */

#include "mod.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

PyTypeObject *arrtype;

/* Objects.  */

/* Return a new array without contents, or NULL.  */
static arr_t *
alloc (void)
{
    return asarr (arrtype->tp_alloc (arrtype, 0));
}

/* Return an array for the node N, whose reference this takes.  Return NULL if
   there is none.  */
PyObject *
newarr (node_t *n)
{
    arr_t *a = n ? alloc () : NULL;

    if (!a)
        return nodefree (n), NULL;

    a->node = n;

    return &a->ob_base;
}

/* Return the value V of the open kernel as an array, or fail with the first
   mistake of the kernel if it is none.  */
PyObject *
newval (yo_val_t v)
{
    /* This fails with the first mistake.  */
    if (!v.id)
        return yo_compile (now.kern), yofail ();

    arr_t *a = alloc ();

    if (!a)
        return NULL;

    a->val = v;
    a->trace = now.id;
    now.cost++;

    return &a->ob_base;
}

/* Return the memory V of the open kernel, such as an argument, as an array.  */
PyObject *
newplace (yo_val_t v)
{
    PyObject *o = newval (v);

    if (o)
        asarr (o)->isplace = true;

    return o;
}

/* Return the dynamic length SIZE of the open kernel as an array.  */
PyObject *
newlen (int64_t size)
{
    PyObject *o = newval (yo_len (now.kern, size));

    if (o)
        asarr (o)->size = size;

    return o;
}

/* Free an array and all that it refers to.  */
static void
freearr (PyObject *self)
{
    PyTypeObject *type = Py_TYPE (self);
    arr_t *a = asarr (self);

    nodefree (a->node);
    Py_XDECREF (a->home);
    Py_XDECREF (a->key);
    Py_XDECREF (a->operand);
    type->tp_free (self);
    Py_DECREF (type);
}

/* Write the type and the shape of the array O to FACT.  Fail for a value of a
   kernel that has ended.  */
int
getfact (PyObject *o, fact_t *fact)
{
    arr_t *a = asarr (o);

    if (a->node)
    {
        *fact = a->node->op.out;

        return 0;
    }

    if (!now.kern || a->trace != now.id)
        return fail (PyExc_RuntimeError,
                     "a value of a kernel is used after its end");

    fact->type = yo_typeof (now.kern, a->val);
    fact->rank = yo_rank (now.kern, a->val);

    for (int i = 0; i < fact->rank; i++)
        fact->dims[i] = yo_dim (now.kern, a->val, i);

    return 0;
}

/* Compute the elements of the array O now, and return its node.  Fail if O is
   no array, or a value of a kernel.  */
node_t *
tomemory (PyObject *o)
{
    if (!isarr (o))
        PyErr_Format (PyExc_TypeError, "expected an array, not %T", o);
    else if (!asarr (o)->node)
        PyErr_SetString (PyExc_RuntimeError,
                         "a value of a kernel has no elements in Python");
    else if (!evaluate (asarr (o)->node))
        return asarr (o)->node;

    return NULL;
}

/* Operands.  */

/* Return the type for the number O next to operands of the type OTHER, or on
   its own if this is 0.  */
yo_type_t
numtype (PyObject *o, yo_type_t other)
{
    int isbig;

    if (PyFloat_Check (o))
        return isfloat (other) ? other : yo_f32;

    if (PyBool_Check (o))
        return other ? other : yo_bool;

    if (other && other != yo_bool)
        return other;

    long n = PyLong_AsLongAndOverflow (o, &isbig);

    if (isbig > 0)
        return yo_u64;

    return isbig || n != (int32_t)n ? yo_i64 : yo_i32;
}

/* Write the bits of the integer O as a TYPE to BITS.  Fail if it does not
   fit.  */
static int
intbits (PyObject *o, yo_type_t type, int64_t *bits)
{
    unsigned width = Py_MIN (yo_width (type), 64);
    bool issigned = type >> 24 != 1;
    char name[16];
    int over;

    int64_t n = PyLong_AsLongLongAndOverflow (o, &over);

    /* The bits that all copies of the sign fill, or that are 0.  */
    int64_t rest = issigned ? n >> (width - 1) : width < 64 ? n >> width : 0;

    if (!over && (!rest || (issigned && rest == -1)) && (issigned || n >= 0))
        *bits = n;
    else if (over > 0 && !issigned && width == 64)
        *bits = PyLong_AsUnsignedLongLong (o);
    else
        return fail (PyExc_OverflowError, "%R does not fit into %s", o,
                     yo_typename (type, name));

    return PyErr_Occurred () ? -1 : 0;
}

/* Write the bits of the number O as a TYPE to BITS.  Fail if it does not become
   one.  */
int
tobits (PyObject *o, yo_type_t type, int64_t *bits)
{
    if (isfloat (type))
    {
        word_t num = { .r = PyFloat_AsDouble (o) };

        *bits = num.i;

        return num.r == -1 && PyErr_Occurred () ? -1 : 0;
    }

    PyObject *whole = PyNumber_Long (o);
    int failed = whole ? intbits (whole, type, bits) : -1;

    Py_XDECREF (whole);

    return failed;
}

/* Return the number O as an array of a TYPE.  */
static PyObject *
number (PyObject *o, yo_type_t type)
{
    op_t op = { .kind = opnum, .code = isfloat (type), .out.type = type };

    return tobits (o, type, &op.num) ? NULL : apply (&op, 0, NULL);
}

/* Return O, which may be an array, a number, a list or a buffer, as an array.
   The last two get to the device DEV, which may be NULL.  Python's numbers keep
   the digits that TYPE has, if it is not 0.  */
PyObject *
tovalue (PyObject *o, PyObject *dev, yo_type_t type)
{
    if (isarr (o))
        return Py_NewRef (o);

    return isnumber (o) ? number (o, numtype (o, type))
                        : fromdata (o, dev, type);
}

/* Convert the array V to a TYPE.  This takes the reference, which may be NULL.
 */
PyObject *
cast (PyObject *v, yo_type_t type)
{
    op_t op = { .kind = opcast, .out.type = type };

    return apply (&op, 1, &v);
}

/* Return O as a value that is stored to elements of a type.  */
static PyObject *
tostored (PyObject *o, yo_type_t type, PyObject *dev)
{
    fact_t have;
    char names[2][16];

    if (isnumber (o) && (isfloat (type) || !PyFloat_Check (o)))
        return number (o, type);

    PyObject *v = tovalue (o, dev, type);

    if (!v || getfact (v, &have))
        return Py_XDECREF (v), NULL;

    if (isfloat (have.type) && !isfloat (type))
    {
        Py_DECREF (v);

        return PyErr_Format (PyExc_TypeError,
                             "a %s is not stored as %s on its own; use "
                             "astype()",
                             yo_typename (have.type, names[0]),
                             yo_typename (type, names[1]));
    }

    return cast (v, type);
}

/* Return the type of an operation on A and B, or 0 after an error.  */
static yo_type_t
promote (yo_type_t a, yo_type_t b)
{
    unsigned n = yo_width (a), m = yo_width (b);
    char names[2][16];

    if (a == b || !a)
        return b;

    if (a == yo_index || b == yo_index)
        return isfloat (a) ? a : isfloat (b) ? b : yo_index;

    if (isfloat (a) != isfloat (b))
        return isfloat (a) ? a : b;

    if (isfloat (a) && n == m)
        return yo_f32;

    if (a >> 24 == b >> 24 || isfloat (a))
        return n > m ? a : b;

    /* The result has all numbers of both.  */
    unsigned sint = a >> 24 == 2 ? n : m, uint = a >> 24 == 2 ? m : n;

    if (sint > uint)
        return yo_sint (sint);

    if (uint < 64)
        return yo_sint (2 * uint);

    PyErr_Format (PyExc_TypeError,
                  "no type has all numbers of %s and %s; use astype()",
                  yo_typename (a, names[0]), yo_typename (b, names[1]));

    return 0;
}

/* Return the COUNT objects FROM as operands of one type.  */
static int
operands (int count, PyObject *const *from, PyObject **to)
{
    PyObject *dev = NULL;
    yo_type_t type = 0, widest = 0;
    fact_t fact;

    for (int i = 0; i < count; i++)
        to[i] = NULL;

    for (int i = 0; i < count; i++)
    {
        if (!isarr (from[i]))
            continue;

        if (getfact (from[i], &fact))
            return -1;

        if (isfloat (fact.type) && yo_width (fact.type) > yo_width (widest))
            widest = fact.type;

        if (asarr (from[i])->node && !dev)
            dev = asarr (from[i])->node->dev;
    }

    for (int i = 0; i < count; i++)
    {
        if (isnumber (from[i]))
            continue;

        to[i] = tovalue (from[i], dev, widest);

        if (!to[i] || getfact (to[i], &fact)
            || !(type = promote (type, fact.type)))
            goto fail;
    }

    for (int i = 0; i < count; i++)
        if (isnumber (from[i]))
            type = numtype (from[i], type);

    for (int i = 0; i < count; i++)
    {
        to[i] = to[i] ? cast (to[i], type) : number (from[i], type);

        if (!to[i])
            goto fail;
    }

    return 0;

fail:
    for (int i = 0; i < count; i++)
        Py_CLEAR (to[i]);

    return -1;
}

/* Return V as floats.  This takes the reference.  */
static PyObject *
toreal (PyObject *v)
{
    fact_t fact;

    if (!v || getfact (v, &fact))
        return Py_XDECREF (v), NULL;

    return isfloat (fact.type) ? v : cast (v, yo_f32);
}

/* Return whether OP of the values IN reads other elements than those at the
   position of its result.  */
static bool
isfar (const op_t *op, const yo_val_t *in)
{
    bool far = op->kind == opreduce;

    for (int i = 0; i < op->nitems; i++)
    {
        const item_t *item = &op->items[i];
        yo_val_t v = in[item->in], axis = { 0 };

        if (item->in)
            far |= yo_axesof (now.kern, v, 1, &axis) != 1 || axis.id != v.id;
        else
            far |= item->step && (item->base || item->step != 1);
    }

    return far;
}

/* Return whether the view OP of FROM has all elements in the same order.  */
static bool
issame (const op_t *op, const fact_t *from)
{
    int last = -1;

    for (int i = 0; i < op->nitems; i++)
    {
        const item_t *item = &op->items[i];

        if (item->in || item->base)
            return false;

        if (from->dims[i] == 1)
            continue;

        if (item->step != 1 || item->axis <= last
            || op->out.dims[item->axis] != from->dims[i])
            return false;

        /* Between two axes, there are only those of length 1.  */
        while (++last < item->axis)
            if (op->out.dims[last] != 1)
                return false;
    }

    while (++last < op->out.rank)
        if (op->out.dims[last] != 1)
            return false;

    return true;
}

/* Return the memory of N in the shape OUT, which has as many elements.  */
static PyObject *
share (node_t *n, const fact_t *out)
{
    yo_buf_t *buf = yo_bufviewv (n->buf, 0, out->type, out->rank, out->dims);

    return newarr (newleaf (n->dev, out, buf, n));
}

/* Return the result of OP for the COUNT arrays IN: a node that is computed
   later, or a value of the open kernel.  This takes all references, and fails
   if one of them is NULL.  */
PyObject *
apply (op_t *op, int count, PyObject **in)
{
    fact_t facts[yo_maxrank + 1];
    PyObject *out = NULL;

    facts[0] = op->out;

    for (int i = 0; i < count; i++)
        if (!in[i] || getfact (in[i], &facts[i]))
            goto end;

    if (op->kind == opcast && facts[0].type == op->out.type)
        return in[0];

    if (infer (op, count, facts))
        goto end;

    if (now.kern)
    {
        yo_val_t vals[yo_maxrank + 1];

        for (int i = 0; i < count; i++)
            if (toval (in[i], &vals[i]))
                goto end;

        now.iswide |= isfar (op, vals);
        out = newval (emit (opened (), op, count, vals));
    }
    else if (op->kind == opview && asarr (in[0])->node->buf
             && issame (op, &facts[0]))
        out = share (asarr (in[0])->node, &op->out);
    else
        out = newarr (newnode (op, count, in));

end:
    for (int i = 0; i < count; i++)
        Py_XDECREF (in[i]);

    return out;
}

/* Keys.  */

/* Append the length N to the shape that OP gives.  */
static int
adddim (op_t *op, int64_t n)
{
    if (op->out.rank == yo_maxrank)
        return fail (PyExc_ValueError, "an array has at most %d dimensions",
                     yo_maxrank);

    op->out.dims[op->out.rank++] = n;

    return 0;
}

/* Add the position START, or a slice from there if STEP is not 0.  Arrays get
   it as an input, unless it is 0, so that it is no part of the compiled code.
   A kernel knows all of them.  */
static int
addstart (op_t *op, int64_t start, int64_t step, PyObject **in, int *count)
{
    item_t *item = &op->items[op->nitems++];

    op_t num
        = { .kind = opnum, .code = numpos, .num = start, .out.type = yo_index };

    *item = (item_t){ start, step, op->out.rank, 0 };

    if (!start || now.kern)
        return 0;

    item->base = 0;
    item->in = *count;
    in[*count] = apply (&num, 0, NULL);

    return in[(*count)++] ? 0 : -1;
}

/* Return O as a slice, without a check.  */
static PySliceObject *
asslice (void *o)
{
    return o;
}

/* Read a part of a slice of an axis with the length SIZE, unless it is None. */
static int
readpart (PyObject *o, int64_t size, int64_t *n)
{
    if (o == Py_None)
        return 0;

    if (!tosize (o, n))
        return -1;

    if (*n < 0 && !yo_isdyn (*n))
        *n += size;

    return 0;
}

/* Add the slice O of an axis with the length SIZE to the view OP.  Its start
   may become one more of the COUNT inputs IN.  */
static int
addslice (op_t *op, PyObject *o, int64_t size, PyObject **in, int *count)
{
    PySliceObject *slice = asslice (o);
    int64_t first = 0, last = size, each = 1;

    if (!yo_isdyn (size) && !isarr (slice->start) && !isarr (slice->stop))
    {
        Py_ssize_t start, stop, step;

        if (PySlice_Unpack (o, &start, &stop, &step))
            return -1;

        size = PySlice_AdjustIndices (size, &start, &stop, step);

        if (size)
            return addstart (op, start, step, in, count) ? -1
                                                         : adddim (op, size);

        return fail (PyExc_IndexError, "the slice has no elements");
    }

    if (readpart (slice->start, size, &first)
        || readpart (slice->stop, size, &last)
        || readpart (slice->step, size, &each))
        return -1;

    if (yo_isdyn (first) || each != 1)
        return fail (PyExc_IndexError,
                     "a slice of a dynamic length begins at a known "
                     "position, and takes each element");

    return addstart (op, first, 1, in, count) ? -1 : adddim (op, last - first);
}

/* Add the position O on an axis with the length SIZE to the view OP, in the
   same way.  Fail if it is outside.  */
static int
addposition (op_t *op, PyObject *o, int64_t size, PyObject **in, int *count)
{
    int64_t n;

    if (!tosize (o, &n))
        return -1;

    if (yo_isdyn (size))
        return addstart (op, n, 0, in, count);

    if (n < -size || n >= size)
        return fail (PyExc_IndexError,
                     "position %lld is outside of axis %d, which has the "
                     "length %lld",
                     (long long)n, op->nitems, (long long)size);

    return addstart (op, n < 0 ? n + size : n, 0, in, count);
}

/* Return the array V with the shape of FACT, to which it extends.  This takes
   the reference.  */
static PyObject *
spread (PyObject *v, const fact_t *fact)
{
    item_t items[yo_maxrank] = { 0 };
    op_t op = { .kind = opview, .items = items, .out = *fact };
    fact_t from;

    if (!v || getfact (v, &from))
        return Py_XDECREF (v), NULL;

    int skip = fact->rank - from.rank;

    op.nitems = from.rank;

    for (int i = 0; i < from.rank; i++)
    {
        items[i].axis = skip + i;
        items[i].step = from.dims[i] == fact->dims[skip + i];
    }

    return apply (&op, 1, &v);
}

/* What all arrays of positions in a key have in common.  */
struct places
{
    fact_t fact; /* The shape to which they extend.  */
    int axis;    /* The first of its axes in the result, or -1.  */
    bool isleft; /* Whether something else came after one.  */
};

typedef struct places places_t;

/* Add the positions in an array.  Several of them belong together: the first
   elements of all, the second ones, and so on.  */
static int
addplaces (op_t *op, PyObject *o, PyObject *dev, places_t *all, PyObject **in,
           int *count)
{
    PyObject *v = tovalue (o, dev, 0);
    fact_t fact;
    char name[16];

    if (!v || getfact (v, &fact))
        return Py_XDECREF (v), -1;

    if (fact.type == yo_bool || isfloat (fact.type))
    {
        Py_DECREF (v);

        return fail (PyExc_IndexError, "a position is an integer, not %s",
                     yo_typename (fact.type, name));
    }

    v = cast (v, yo_index);

    if (!v)
        return -1;

    if (fact.rank && !(v = spread (v, &all->fact)))
        return -1;

    int axis = fact.rank && all->axis >= 0 ? all->axis : op->out.rank;

    op->items[op->nitems++] = (item_t){ .axis = axis, .in = *count };
    in[(*count)++] = v;

    if (!fact.rank)
        return 0;

    if (all->isleft)
        return fail (PyExc_IndexError,
                     "arrays of positions have to stand next to each other");

    for (int i = 0; i < all->fact.rank && all->axis < 0; i++)
        if (adddim (op, all->fact.dims[i]))
            return -1;

    all->axis = axis;

    return 0;
}

/* Extend ALL to the shape of the positions O, if this is an array of them.  */
static int
joinplaces (PyObject *o, PyObject *dev, places_t *all)
{
    if (o == Py_None || o == Py_Ellipsis || PySlice_Check (o)
        || PyLong_Check (o))
        return 0;

    PyObject *v = tovalue (o, dev, 0);
    fact_t fact;
    int failed = !v || getfact (v, &fact) || extend (&all->fact, &fact);

    Py_XDECREF (v);

    return failed ? -1 : 0;
}

/* Read a key such as a[2, 1:5, None, i] of the array SELF, as a view and its
   inputs.  Return how many these are, or 0 after an error.  */
static int
readkey (PyObject *self, PyObject *key, op_t *op, PyObject **in)
{
    PyObject *dev = asarr (self)->node ? asarr (self)->node->dev : NULL;
    PyObject *list = NULL;
    places_t all = { .axis = -1 };
    int count = 0;
    fact_t from;

    in[count++] = Py_NewRef (self);

    if (getfact (self, &from))
        goto fail;

    list = PyTuple_Check (key) ? Py_NewRef (key) : PyTuple_Pack (1, key);

    if (!list)
        goto fail;

    /* All axes that the key does not name are at the ... or at the end.  */
    Py_ssize_t size = PyTuple_GET_SIZE (list), rest = from.rank;

    for (Py_ssize_t i = 0; i < size; i++)
    {
        PyObject *o = PyTuple_GET_ITEM (list, i);

        rest -= o != Py_None && o != Py_Ellipsis;

        if (joinplaces (o, dev, &all))
            goto fail;
    }

    if (rest < 0)
    {
        PyErr_Format (PyExc_IndexError,
                      "%zd positions for an array with %d axes",
                      from.rank - rest, from.rank);

        goto fail;
    }

    op->out.type = from.type;

    for (Py_ssize_t i = 0; i <= size; i++)
    {
        PyObject *o = i < size ? PyTuple_GET_ITEM (list, i) : Py_Ellipsis;
        int64_t n = op->nitems < from.rank ? from.dims[op->nitems] : 0;
        int failed = 0;

        if (o == Py_None)
            failed = adddim (op, 1);
        else if (o == Py_Ellipsis)
            for (; rest && !failed; rest--)
            {
                n = from.dims[op->nitems];
                failed = addstart (op, 0, 1, in, &count) || adddim (op, n);
            }
        else if (PySlice_Check (o))
            failed = addslice (op, o, n, in, &count);
        else if (PyLong_Check (o) && !PyBool_Check (o))
            failed = addposition (op, o, n, in, &count);
        else
            failed = addplaces (op, o, dev, &all, in, &count);

        if (failed)
            goto fail;

        if (o == Py_None || o == Py_Ellipsis || PySlice_Check (o))
            all.isleft = all.axis >= 0;
    }

    Py_DECREF (list);

    return count;

fail:
    Py_XDECREF (list);

    for (int i = 0; i < count; i++)
        Py_XDECREF (in[i]);

    return 0;
}

/* Return whether KEY is an array of bools.  */
static bool
ismask (PyObject *key)
{
    fact_t fact;

    return isarr (key) && !getfact (key, &fact) && fact.type == yo_bool;
}

/* Return SELF[KEY].  For memory of a kernel, note where it comes from.  */
static PyObject *
getitem (PyObject *self, PyObject *key)
{
    item_t items[yo_maxrank];
    PyObject *in[yo_maxrank + 1];
    op_t op = { .kind = opview, .items = items };

    if (ismask (key))
    {
        PyErr_SetString (PyExc_IndexError,
                         "the number of elements would only be known later; "
                         "use where()");

        return NULL;
    }

    int count = readkey (self, key, &op, in);
    PyObject *out = count ? apply (&op, count, in) : NULL;

    if (out && asarr (self)->isplace)
    {
        asarr (out)->home = Py_NewRef (self);
        asarr (out)->key = Py_NewRef (key);
    }

    return out;
}

/* Check that V extends to the shape OUT.  */
static int
checkshape (PyObject *v, const fact_t *out)
{
    fact_t have, both = *out;

    if (getfact (v, &have) || extend (&both, &have))
        return -1;

    if (both.rank == out->rank
        && !memcmp (both.dims, out->dims, out->rank * sizeof *out->dims))
        return 0;

    return fail (PyExc_ValueError, "the value does not extend to this shape");
}

/* Store V to a part of the memory IN[0] of the open kernel.  */
static int
storeval (const op_t *part, int count, PyObject *const *in, int code,
          PyObject *v, PyObject *mask)
{
    yo_val_t vals[yo_maxrank + 1], x, where = { 0 };

    for (int i = 0; i < count; i++)
        if (toval (in[i], &vals[i]))
            return -1;

    if (toval (v, &x) || (mask && toval (mask, &where)))
        return -1;

    emitstore (opened (), part, vals, code, x, where);

    return 0;
}

/* Store NEW to the elements KEY of SELF, or combine them with the operation
   CODE if it is not negative, only where MASK is true if it is not NULL.  */
static int
store (PyObject *self, PyObject *key, PyObject *new, int code, PyObject *mask)
{
    item_t items[yo_maxrank];
    PyObject *in[yo_maxrank + 1], *v = NULL;
    op_t op = { .kind = opview, .items = items };
    int failed = -1;

    if (now.kern && !asarr (self)->isplace)
        return fail (PyExc_TypeError,
                     "only arguments of the kernel and yo.var() can be "
                     "changed; this is a value");

    if (!now.kern && !tomemory (self))
        return -1;

    if (ismask (key))
    {
        mask = key;
        key = Py_Ellipsis;
    }

    int count = readkey (self, key, &op, in);

    if (!count)
        return -1;

    if (mask
        && (!(mask = tovalue (mask, NULL, 0)) || checkshape (mask, &op.out)))
        goto end;

    v = tostored (new, op.out.type, now.kern ? NULL : asarr (self)->node->dev);

    if (!v || checkshape (v, &op.out))
        goto end;

    if (now.kern)
        failed = storeval (&op, count, in, code, v, mask);
    else
    {
        op_t select = { .kind = opselect };

        if (mask)
            v = apply (&select, 3,
                       (PyObject *[]){ Py_NewRef (mask), v, Py_NewRef (self) });

        failed = v ? assign (&op, count, in, v) : -1;
    }

end:
    for (int i = 0; i < count; i++)
        Py_DECREF (in[i]);

    Py_XDECREF (v);
    Py_XDECREF (mask);

    return failed;
}

/* Store NEW to SELF[KEY].  If NEW comes from += on the same element, this is an
   update.  */
static int
setitem (PyObject *self, PyObject *key, PyObject *new)
{
    if (!new)
        return fail (PyExc_TypeError, "elements cannot be deleted");

    if (now.kern && isarr (new))
    {
        arr_t *a = asarr (new);

        if (a->operand && a->home == self && a->key == key)
            return store (self, key, a->operand, a->update, NULL);
    }

    return store (self, key, new, -1, NULL);
}

/* Store to an element of memory, or combine it with an operation if its number
   is not negative.  */
static PyObject *
update (PyObject *self, PyObject *args)
{
    PyObject *place, *new, *mask;
    int code;

    if (!PyArg_ParseTuple (args, "iO!OO", &code, arrtype, &place, &new, &mask))
        return NULL;

    arr_t *a = asarr (place);

    if (!now.kern || (!a->home && !a->isplace))
        return PyErr_Format (now.kern ? PyExc_TypeError : PyExc_RuntimeError,
                             "the place is an element of memory in a kernel, "
                             "such as y[i]");

    if (store (a->home ? a->home : place, a->home ? a->key : Py_Ellipsis, new,
               code, mask == Py_None ? NULL : mask))
        return NULL;

    Py_RETURN_NONE;
}

/* Operators.  */

/* Return whether O can be an operand next to an array.  */
static bool
isoperand (PyObject *o)
{
    return isarr (o) || isnumber (o) || PyList_Check (o)
           || PyObject_CheckBuffer (o);
}

/* Return whether O is a dynamic length.  */
static bool
issize (PyObject *o)
{
    return isarr (o) && asarr (o)->size;
}

/* Return whether bools are numbers for an operation.  A product of two is also
   a bool.  */
static bool
countsbools (yo_binop_t code)
{
    switch (code)
    {
    case yo_op_add:
    case yo_op_sub:
    case yo_op_rem:
    case yo_op_shl:
    case yo_op_shr:
    case yo_op_floordiv:
    case yo_op_mod:
        return true;
    default:
        return false;
    }
}

/* Return V, or a bool as a number.  This takes the reference.  */
static PyObject *
tocount (PyObject *v)
{
    fact_t fact;

    if (!v || getfact (v, &fact))
        return Py_XDECREF (v), NULL;

    return fact.type == yo_bool ? cast (v, yo_i32) : v;
}

/* Return the operation CODE of A and B, or NotImplemented if one of them is no
   operand.  */
static PyObject *
binary (yo_binop_t code, PyObject *a, PyObject *b)
{
    op_t op = { .kind = opbinary, .code = code };
    PyObject *in[2];
    int64_t n;

    if (!isoperand (a) || !isoperand (b))
        Py_RETURN_NOTIMPLEMENTED;

    /* A dynamic length and a number give another length.  */
    if (code == yo_op_add && issize (b))
        return binary (code, b, a);

    if ((code == yo_op_add || code == yo_op_sub) && issize (a)
        && PyLong_CheckExact (b))
        return tosize (b, &n)
                   ? newlen (asarr (a)->size + (code == yo_op_add ? n : -n))
                   : NULL;

    if (operands (2, (PyObject *[]){ a, b }, in))
        return NULL;

    /* As in Python, a quotient has a fraction.  */
    if (code == yo_op_div)
    {
        in[0] = toreal (in[0]);
        in[1] = toreal (in[1]);
    }
    else if (countsbools (code))
    {
        in[0] = tocount (in[0]);
        in[1] = tocount (in[1]);
    }

    return apply (&op, 2, in);
}

/* Return the operation CODE of V, whose reference this takes.  */
static PyObject *
unary (yo_unop_t code, PyObject *v)
{
    op_t op = { .kind = opunary, .code = code };

    return apply (&op, 1, &v);
}

/* Return A += B, which only changes memory in a kernel.  For an element it does
   so when the result is stored again.  */
static PyObject *
iupdate (yo_binop_t code, PyObject *self, PyObject *b)
{
    arr_t *a = asarr (self);
    fact_t fact;

    if (!isoperand (b) || !now.kern
        || (!a->isplace && (!a->home || a->operand)))
        return binary (code, self, b);

    if (getfact (self, &fact))
        return NULL;

    bool issub = code == yo_op_sub;
    PyObject *operand = issub ? unary (yo_op_neg, tostored (b, fact.type, NULL))
                              : Py_NewRef (b);

    yo_binop_t update = issub ? yo_op_add : code;
    PyObject *out = NULL;

    if (!operand)
        return NULL;

    if (a->isplace)
    {
        if (!store (self, Py_Ellipsis, operand, update, NULL))
            out = Py_NewRef (self);
    }
    else
        out = binary (code, self, b);

    /* The new value may depend on axes that the update adds up.  */
    if (out && !a->isplace)
    {
        asarr (out)->home = Py_NewRef (a->home);
        asarr (out)->key = Py_NewRef (a->key);
        asarr (out)->operand = Py_NewRef (operand);
        asarr (out)->update = update;
    }

    Py_DECREF (operand);

    return out;
}

/* Define the function for an operator.  */
#define operator(name)                                                         \
    static PyObject *do##name (PyObject *a, PyObject *b)                       \
    {                                                                          \
        return binary (yo_op_##name, a, b);                                    \
    }

/* The same, and one for the operator that also assigns.  */
#define update(name)                                                           \
    operator (name);                                                           \
    static PyObject *i##name (PyObject *a, PyObject *b)                        \
    {                                                                          \
        return iupdate (yo_op_##name, a, b);                                   \
    }

update (add);
update (sub);
update (mul);
update (and);
update (or);
update (xor);
operator (shl);
operator (shr);
operator (div);
operator (floordiv);
operator (mod);

#undef operator
#undef update

/* Return -A.  */
static PyObject *
negate (PyObject *a)
{
    return unary (yo_op_neg, tocount (Py_NewRef (a)));
}

/* Return ~A.  */
static PyObject *
invert (PyObject *a)
{
    return unary (yo_op_not, Py_NewRef (a));
}

/* Return abs (A).  */
static PyObject *
absolute (PyObject *a)
{
    return unary (yo_op_abs, Py_NewRef (a));
}

/* Return the comparison KIND of Python for A and B.  */
static PyObject *
compare (PyObject *a, PyObject *b, int kind)
{
    static const yo_binop_t codes[]
        = { [Py_LT] = yo_op_lt, [Py_LE] = yo_op_le, [Py_EQ] = yo_op_eq,
            [Py_NE] = yo_op_ne, [Py_GT] = yo_op_lt, [Py_GE] = yo_op_le };

    bool swaps = kind == Py_GT || kind == Py_GE;

    return binary (codes[kind], swaps ? b : a, swaps ? a : b);
}

/* Elements for Python.  */

/* What a buffer for Python needs as long as it exists.  */
struct view
{
    node_t *node;
    Py_ssize_t dims[yo_maxrank], strides[yo_maxrank];
    char copy[];
};

typedef struct view view_t;

/* Return the type with which Python reads elements of a type, and its
   format.  */
static yo_type_t
hosttype (yo_type_t type, char **format)
{
    static char formats[][2]
        = { "?", "e", "f", "d", "b", "h", "i", "q", "B", "H", "I", "Q" };

    static const yo_type_t types[]
        = { yo_u8,  yo_f16, yo_f32, yo_f64, yo_i8,  yo_i16,
            yo_i32, yo_i64, yo_u8,  yo_u16, yo_u32, yo_u64 };

    int i = 3;

    if (type == yo_bool)
        i = 0;
    else if (type == yo_f16)
        i = 1;
    else if (isfloat (type))
        i = yo_width (type) < 64 ? 2 : 3;
    else
        for (i = type >> 24 == 1 ? 8 : 4;
             yo_width (types[i]) < yo_width (type) && i % 4 < 3;)
            i++;

    *format = formats[i];

    return types[i];
}

/* Give Python the elements to read.  Those of a GPU, and of types that Python
   does not know, are a copy.  */
static int
getbuffer (PyObject *self, Py_buffer *out, int flags)
{
    fact_t fact;
    char *format;

    out->obj = NULL;

    if (flags & PyBUF_WRITABLE)
        return fail (PyExc_BufferError,
                     "the elements of an array can only be read");

    if (!tomemory (self) || getfact (self, &fact))
        return -1;

    yo_type_t type = hosttype (fact.type, &format);
    PyObject *host = cast (Py_NewRef (self), type);
    node_t *n = host ? tomemory (host) : NULL;

    if (!n)
        return Py_XDECREF (host), -1;

    size_t size = yo_bufsize (n->buf);
    void *bytes = yo_bufdata (n->buf);
    view_t *view = malloc (sizeof *view + (bytes ? 0 : size));

    if (!view)
        return Py_DECREF (host), PyErr_NoMemory (), -1;

    if (!bytes)
    {
        bytes = view->copy;

        if (yo_bufread (n->buf, 0, bytes, size))
            return free (view), Py_DECREF (host), yofail (), -1;
    }

    view->node = n;
    n->refs++;
    Py_DECREF (host);

    Py_ssize_t stride = yo_width (type) / 8;

    out->itemsize = stride;

    for (int i = fact.rank; i-- > 0;)
    {
        view->dims[i] = fact.dims[i];
        view->strides[i] = stride;
        stride *= fact.dims[i];
    }

    out->buf = bytes;
    out->obj = Py_NewRef (self);
    out->len = stride;
    out->readonly = 1;
    out->ndim = fact.rank;
    out->format = flags & PyBUF_FORMAT ? format : NULL;
    out->shape = flags & PyBUF_ND ? view->dims : NULL;
    out->strides
        = (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? view->strides : NULL;

    out->suboffsets = NULL;
    out->internal = view;

    return 0;
}

/* Free what getbuffer made.  */
static void
freebuffer (PyObject *self, Py_buffer *out)
{
    view_t *view = out->internal;

    nodefree (view->node);
    free (view);
}

/* Properties and methods.  */

/* Return the lengths of all axes.  */
static PyObject *
getshape (PyObject *self, void *user)
{
    fact_t fact;

    return getfact (self, &fact) ? NULL : fromshape (&fact);
}

/* Return the number of the type.  */
static PyObject *
gettype (PyObject *self, void *user)
{
    fact_t fact;

    return getfact (self, &fact) ? NULL : PyLong_FromUnsignedLong (fact.type);
}

/* Return the dynamic length that a value is, or 0.  */
static PyObject *
getlen (PyObject *self, void *user)
{
    return PyLong_FromLongLong (asarr (self)->size);
}

/* Return the device, or None if only numbers are used.  */
static PyObject *
getdevice (PyObject *self, void *user)
{
    node_t *n = asarr (self)->node;
    PyObject *dev = now.kern ? now.dev : n ? n->dev : NULL;

    return Py_NewRef (dev ? dev : Py_None);
}

/* Return the address of the elements on the device.  */
static PyObject *
getptr (PyObject *self, void *user)
{
    node_t *n = tomemory (self);

    return n ? PyLong_FromVoidPtr (yo_bufptr (n->buf)) : NULL;
}

/* Return the bytes of the elements.  */
static PyObject *
getsize (PyObject *self, void *user)
{
    node_t *n = tomemory (self);

    return n ? PyLong_FromSize_t (yo_bufsize (n->buf)) : NULL;
}

/* Compute the elements, and return the array.  */
static PyObject *
eval (PyObject *self, PyObject *args)
{
    return tomemory (self) ? Py_NewRef (self) : NULL;
}

/* Return the memory of an array, which no other array uses, for a write.  */
static yo_buf_t *
ownbuf (PyObject *self)
{
    return tomemory (self) && !makeown (asarr (self)) ? asarr (self)->node->buf
                                                      : NULL;
}

/* Return None, or the last error of Yo if FAILED is not 0.  */
static PyObject *
finish (int failed)
{
    if (failed)
        return yofail ();

    Py_RETURN_NONE;
}

/* Copy the bytes from an offset on to a buffer.  */
static PyObject *
readbytes (PyObject *self, PyObject *args)
{
    node_t *n = tomemory (self);
    Py_buffer to;
    Py_ssize_t at;

    if (!n || !PyArg_ParseTuple (args, "w*n", &to, &at))
        return NULL;

    int failed = yo_bufread (n->buf, at, to.buf, to.len);

    PyBuffer_Release (&to);

    return finish (failed);
}

/* Copy the bytes of a buffer to an offset.  */
static PyObject *
writebytes (PyObject *self, PyObject *args)
{
    yo_buf_t *buf = ownbuf (self);
    Py_buffer from;
    Py_ssize_t at;

    if (!buf || !PyArg_ParseTuple (args, "y*n", &from, &at))
        return NULL;

    int failed = yo_bufwrite (buf, at, from.buf, from.len);

    PyBuffer_Release (&from);

    return finish (failed);
}

/* Copy bytes of another array: its offset, the offset here, and how many.  */
static PyObject *
copybytes (PyObject *self, PyObject *args)
{
    PyObject *o;
    Py_ssize_t fromat, at, size;

    if (!PyArg_ParseTuple (args, "Onnn", &o, &fromat, &at, &size))
        return NULL;

    node_t *from = tomemory (o);

    if (!from || samedev (asarr (self)->node->dev, from->dev))
        return NULL;

    yo_buf_t *to = ownbuf (self);

    return to ? finish (yo_bufcopy (to, at, from->buf, fromat, size)) : NULL;
}

/* Set all bytes to BYTE.  */
static PyObject *
fill (PyObject *self, PyObject *byte)
{
    yo_buf_t *buf = ownbuf (self);
    int64_t n;

    if (!buf || !tosize (byte, &n))
        return NULL;

    if (n < 0 || n > UINT8_MAX)
        return PyErr_Format (PyExc_ValueError, "%R is no byte", byte);

    return finish (yo_buffill (buf, n));
}

/* Return the memory from a byte on as another type and shape, without a
   copy.  */
static PyObject *
viewas (PyObject *self, PyObject *args)
{
    node_t *n = tomemory (self);
    PyObject *shape;
    Py_ssize_t at;
    fact_t out;
    unsigned type;

    if (!n || !PyArg_ParseTuple (args, "nIO", &at, &type, &shape)
        || !toshape (shape, &out))
        return NULL;

    out.type = type;

    return newarr (newleaf (
        n->dev, &out, yo_bufviewv (n->buf, at, type, out.rank, out.dims), n));
}

/* Return the elements in another shape without a copy.  The caller checks that
   it has as many.  */
static PyObject *
reshape (PyObject *self, PyObject *shape)
{
    node_t *n = tomemory (self);
    fact_t out;

    if (!n || !toshape (shape, &out))
        return NULL;

    out.type = n->op.out.type;

    return share (n, &out);
}

/* Functions.  */

/* These get their code as the object.  */

/* Return the operation SELF of X.  Those of real numbers convert it.  */
static PyObject *
callunary (PyObject *self, PyObject *x)
{
    yo_unop_t code = PyLong_AsLong (self);
    PyObject *v = tovalue (x, NULL, 0);

    if (code >= yo_op_sqrt && code != yo_op_clz && code != yo_op_ctz)
        v = toreal (v);

    return unary (code, v);
}

/* Return the operation SELF of two operands.  */
static PyObject *
callbinary (PyObject *self, PyObject *args)
{
    yo_binop_t code = PyLong_AsLong (self);
    op_t op = { .kind = opbinary, .code = code };
    PyObject *from[2], *in[2];

    if (!PyArg_ParseTuple (args, "OO", &from[0], &from[1])
        || operands (2, from, in))
        return NULL;

    if (code == yo_op_pow || code == yo_op_atan2 || code == yo_op_copysign)
    {
        in[0] = toreal (in[0]);
        in[1] = toreal (in[1]);
    }

    return apply (&op, 2, in);
}

/* Return the operation with a kind, a code and a number, which come before the
   operands.  */
static PyObject *
applyto (PyObject *self, PyObject *args)
{
    PyObject *in[3], *from[3] = { NULL };
    op_t op = { 0 };
    int64_t num;
    int count = 0;

    if (!PyArg_ParseTuple (args, "bbO&|OOO", &op.kind, &op.code, tosize, &num,
                           &from[0], &from[1], &from[2]))
        return NULL;

    op.num = num;

    if (op.kind == opcast || op.kind == opbits)
        op.out.type = num;

    if (op.kind == opcount)
        op.out = (fact_t){ yo_index, 1, { num } };

    for (; count < 3 && from[count]; count++)
        in[count] = tovalue (from[count], NULL, 0);

    return apply (&op, count, in);
}

/* Return an array with a shape, and with the axes that a list names for each of
   its own.  Without the list, repeat axes of length 1.  */
static PyObject *
viewof (PyObject *self, PyObject *args)
{
    item_t items[yo_maxrank] = { 0 };
    op_t op = { .kind = opview, .items = items };
    PyObject *x, *axes = NULL;
    fact_t from;

    if (!PyArg_ParseTuple (args, "O!O&|O!", arrtype, &x, toshape, &op.out,
                           &PyTuple_Type, &axes)
        || getfact (x, &from))
        return NULL;

    if (!axes && checkshape (x, &op.out))
        return NULL;

    op.nitems = from.rank;

    for (int i = 0; i < from.rank; i++)
    {
        int axis = axes ? PyLong_AsInt (PyTuple_GetItem (axes, i))
                        : op.out.rank - from.rank + i;

        items[i].axis = axis;
        items[i].step = axes || from.dims[i] == op.out.dims[axis];
    }

    Py_INCREF (x);

    return apply (&op, 1, &x);
}

/* Return the arguments as arrays of one type.  */
static PyObject *
converted (PyObject *self, PyObject *args)
{
    Py_ssize_t count = PyTuple_GET_SIZE (args);
    PyObject *out = PyTuple_New (count);

    if (out
        && operands (count, &PyTuple_GET_ITEM (args, 0),
                     &PyTuple_GET_ITEM (out, 0)))
        Py_CLEAR (out);

    return out;
}

/* Return an object as an array, which has a type if one is given.  */
static PyObject *
valueof (PyObject *self, PyObject *args)
{
    PyObject *x;
    unsigned type = 0;

    if (!PyArg_ParseTuple (args, "O|I", &x, &type))
        return NULL;

    if (!type)
        return tovalue (x, NULL, 0);

    return isnumber (x) ? number (x, type)
                        : cast (tovalue (x, NULL, type), type);
}

/* Add a function to a module, which gets CODE as its object.  */
static int
addcode (PyObject *module, PyMethodDef *def, long code)
{
    PyObject *self = PyLong_FromLong (code);
    PyObject *function = self ? PyCFunction_New (def, self) : NULL;

    Py_XDECREF (self);

    return PyModule_Add (module, def->ml_name, function);
}

/* Add the type Array and all operations to MODULE.  */
int
addarr (PyObject *module)
{
    static PyGetSetDef properties[]
        = { { "shape", getshape, NULL, "The lengths of all axes.", NULL },
            { "device", getdevice, NULL, "The device.", NULL },
            { "ptr", getptr, NULL, "The address of the elements on the device.",
              NULL },
            { "nbytes", getsize, NULL, "The size of the memory.", NULL },
            { "_type", gettype, NULL, NULL, NULL },
            { "_len", getlen, NULL, NULL, NULL },
            { 0 } };

    static PyMethodDef methods[]
        = { { "eval", eval, METH_NOARGS, "Compute the elements now." },
            { "fill", fill, METH_O, "Set all bytes to a number." },
            { "_read", readbytes, METH_VARARGS, NULL },
            { "_write", writebytes, METH_VARARGS, NULL },
            { "_copy", copybytes, METH_VARARGS, NULL },
            { "_reshape", reshape, METH_O, NULL },
            { "_view", viewas, METH_VARARGS, NULL },
            { 0 } };

    static PyType_Slot slots[]
        = { { Py_tp_doc, "An array on a device, or a value of a kernel." },
            { Py_tp_dealloc, freearr },
            { Py_tp_getset, properties },
            { Py_tp_methods, methods },
            { Py_tp_hash, PyObject_GenericHash },
            { Py_tp_richcompare, compare },
            { Py_mp_subscript, getitem },
            { Py_mp_ass_subscript, setitem },
            { Py_bf_getbuffer, getbuffer },
            { Py_bf_releasebuffer, freebuffer },
            { Py_nb_negative, negate },
            { Py_nb_invert, invert },
            { Py_nb_absolute, absolute },
            { Py_nb_add, doadd },
            { Py_nb_subtract, dosub },
            { Py_nb_multiply, domul },
            { Py_nb_true_divide, dodiv },
            { Py_nb_floor_divide, dofloordiv },
            { Py_nb_remainder, domod },
            { Py_nb_and, doand },
            { Py_nb_or, door },
            { Py_nb_xor, doxor },
            { Py_nb_lshift, doshl },
            { Py_nb_rshift, doshr },
            { Py_nb_inplace_add, iadd },
            { Py_nb_inplace_subtract, isub },
            { Py_nb_inplace_multiply, imul },
            { Py_nb_inplace_and, iand },
            { Py_nb_inplace_or, ior },
            { Py_nb_inplace_xor, ixor },
            { 0 } };

    static PyMethodDef functions[]
        = { { "_apply", applyto, METH_VARARGS, NULL },
            { "_view", viewof, METH_VARARGS, NULL },
            { "_operands", converted, METH_VARARGS, NULL },
            { "_value", valueof, METH_VARARGS, NULL },
            { "_update", update, METH_VARARGS, NULL },
            { 0 } };

    /* Operators have the names of the first two.  */
#define x(name) { #name, callunary, METH_O, NULL },
    static PyMethodDef unops[] = { yo_unops (x) };
#undef x

    static struct
    {
        PyMethodDef def;
        yo_binop_t code;
    } binops[] = { { { "min", callbinary, METH_VARARGS, NULL }, yo_op_min },
                   { { "max", callbinary, METH_VARARGS, NULL }, yo_op_max },
                   { { "quot", callbinary, METH_VARARGS, NULL }, yo_op_div },
                   { { "rem", callbinary, METH_VARARGS, NULL }, yo_op_rem },
                   { { "mulhi", callbinary, METH_VARARGS, NULL }, yo_op_mulhi },
                   { { "power", callbinary, METH_VARARGS, NULL }, yo_op_pow },
                   { { "atan2", callbinary, METH_VARARGS, NULL }, yo_op_atan2 },
                   { { "copysign", callbinary, METH_VARARGS, NULL },
                     yo_op_copysign } };

    PyType_Spec spec
        = { .name = "yothon.Array",
            .basicsize = sizeof (arr_t),
            .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
            .slots = slots };

    arrtype = newtype (module, &spec);

    if (!arrtype || PyModule_AddFunctions (module, functions))
        return -1;

    for (long i = yo_op_abs; i <= yo_op_isfinite; i++)
        if (addcode (module, &unops[i], i))
            return -1;

    for (size_t i = 0; i < Py_ARRAY_LENGTH (binops); i++)
        if (addcode (module, &binops[i].def, binops[i].code))
            return -1;

    return 0;
}
