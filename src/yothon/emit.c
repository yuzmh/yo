/* emit.c - Operations as parts of a kernel.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "mod.h"

/* Shapes, which follow the rules of NumPy.  */

/* Extend FACT to the shape that it has together with OTHER.  Fail if they do
   not fit.  */
int
extend (fact_t *fact, const fact_t *other)
{
    fact_t out = fact->rank < other->rank ? *other : *fact;
    const fact_t *less = fact->rank < other->rank ? fact : other;
    int skip = out.rank - less->rank;

    for (int i = 0; i < less->rank; i++)
    {
        int64_t *n = &out.dims[skip + i], m = less->dims[i];

        if (*n != m && *n != 1 && m != 1)
            return fail (PyExc_ValueError,
                         "the shapes of the operands do not fit: axis %d has "
                         "different lengths",
                         i - less->rank);

        *n = *n == 1 ? m : *n;
    }

    out.type = fact->type;
    *fact = out;

    return 0;
}

/* Return whether OP only exists for integers.  */
static bool
needsints (const op_t *op)
{
    if (op->kind == opunary)
        return op->code == yo_op_not || op->code == yo_op_popcount
               || op->code == yo_op_clz || op->code == yo_op_ctz;

    return op->kind == opbinary
           && ((op->code >= yo_op_and && op->code <= yo_op_xor)
               || op->code == yo_op_shl || op->code == yo_op_shr
               || op->code == yo_op_mulhi);
}

/* Find the type and the shape of what OP gives for COUNT inputs with the facts
   IN.  Without inputs, IN[0] is what OP says itself.  Fail if they do not
   fit.  */
int
infer (op_t *op, int count, const fact_t *in)
{
    fact_t out = in[0];
    char name[16];

    if (needsints (op) && isfloat (in->type))
        return fail (PyExc_TypeError, "this operation is for integers, not %s",
                     yo_typename (in->type, name));

    switch (op->kind)
    {
    case opcast:
    case opbits:
        out.type = op->out.type;

        if (op->kind == opbits && yo_width (out.type) != yo_width (in->type))
            return fail (PyExc_TypeError, "the types have different widths");

        break;
    case opreduce:
        out.rank = 0;

        for (int i = 0; i < in->rank; i++)
            if (!(op->num >> i & 1))
                out.dims[out.rank++] = in->dims[i];

        break;
    case opview:
        out = op->out;
        out.type = in->type;
        break;
    case opunary:
    case opbinary:
    case opselect:
    case opfma:
        for (int i = 1; i < count; i++)
            if (extend (&out, &in[i]))
                return -1;

        if (op->kind == opselect)
            out.type = in[1].type;

        if (op->kind == opunary ? op->code >= yo_op_isnan
                                : op->kind == opbinary && op->code >= yo_op_eq)
            out.type = yo_bool;

        break;
    }

    op->out = out;

    return 0;
}

/* Code.  */

/* Add an axis for each dimension of FACT.  */
static void
addaxes (yo_kern_t *f, const fact_t *fact, yo_val_t axes[yo_maxrank])
{
    for (int i = 0; i < fact->rank; i++)
        axes[i] = yo_axis (f, fact->dims[i]);
}

/* Return whether V has the shape OUT.  */
static bool
hasshape (yo_kern_t *f, yo_val_t v, const fact_t *out)
{
    bool same = yo_rank (f, v) == out->rank;

    for (int i = 0; i < out->rank && same; i++)
        same = yo_dim (f, v, i) == out->dims[i];

    return same;
}

/* Return the element of V for the indices AXES of the shape OUT, to which V
   extends.  */
static yo_val_t
element (yo_kern_t *f, yo_val_t v, const fact_t *out, const yo_val_t *axes)
{
    int rank = yo_rank (f, v), skip = out->rank - rank;
    yo_val_t at[yo_maxrank];

    if (rank <= 0)
        return v;

    for (int i = 0; i < rank; i++)
        at[i] = yo_dim (f, v, i) == 1 && out->dims[skip + i] != 1
                    ? yo_int (f, yo_index, 0)
                    : axes[skip + i];

    return yo_loadv (f, v, rank, at);
}

/* Return the operation OP of the values IN, which have one shape or are
   scalars.  */
static yo_val_t
combine (yo_kern_t *f, const op_t *op, const yo_val_t *in)
{
    switch (op->kind)
    {
    case opunary:
        return yo_unary (f, op->code, in[0]);
    case opbinary:
        return yo_binary (f, op->code, in[0], in[1]);
    case opselect:
        return yo_select (f, in[0], in[1], in[2]);
    default:
        return yo_fma (f, in[0], in[1], in[2]);
    }
}

/* Combine the elements of the COUNT values IN.  */
static yo_val_t
elementwise (yo_kern_t *f, const op_t *op, int count, const yo_val_t *in)
{
    yo_val_t axes[yo_maxrank], parts[3];
    bool same = true;

    for (int i = 0; i < count; i++)
        same &= yo_rank (f, in[i]) <= 0 || hasshape (f, in[i], &op->out);

    /* The compiler knows operations on whole tensors of one shape.  */
    if (same)
        return combine (f, op, in);

    addaxes (f, &op->out, axes);

    for (int i = 0; i < count; i++)
        parts[i] = element (f, in[i], &op->out, axes);

    return yo_bindv (f, combine (f, op, parts), op->out.rank, axes);
}

/* Combine V over the axes that OP names.  */
static yo_val_t
reduce (yo_kern_t *f, const op_t *op, yo_val_t v)
{
    yo_val_t axes[yo_maxrank], gone[yo_maxrank], kept[yo_maxrank];
    int rank = yo_rank (f, v), ngone = 0, nkept = 0;

    for (int i = 0; i < rank; i++)
    {
        axes[i] = yo_axis (f, yo_dim (f, v, i));

        if (op->num >> i & 1)
            gone[ngone++] = axes[i];
        else
            kept[nkept++] = axes[i];
    }

    v = yo_reducev (f, op->code, yo_loadv (f, v, rank, axes), ngone, gone);

    return nkept ? yo_bindv (f, v, nkept, kept) : v;
}

/* Return A + B, where A may be missing.  */
static yo_val_t
plus (yo_kern_t *f, yo_val_t a, yo_val_t b)
{
    return a.id ? yo_add (f, a, b) : b;
}

/* Find the positions in IN[0] that a view reads at the indices AXES.  */
static void
locate (yo_kern_t *f, const op_t *op, const yo_val_t *in, const yo_val_t *axes,
        yo_val_t at[yo_maxrank])
{
    for (int i = 0; i < op->nitems; i++)
    {
        const item_t *item = &op->items[i];
        yo_val_t v = { 0 };

        if (item->step)
            v = axes[item->axis];

        if (item->step > 1 || item->step < 0)
            v = yo_mul (f, v, yo_int (f, yo_index, item->step));

        /* A negative position counts from the end.  */
        if (item->base < 0)
            v = plus (f, v, yo_len (f, yo_dim (f, in[0], i)));

        if (item->in)
        {
            yo_val_t x = in[item->in];
            int rank = yo_rank (f, x);

            v = plus (f, v,
                      rank > 0 ? yo_loadv (f, x, rank, axes + item->axis) : x);
        }

        if (item->base || !v.id)
            v = plus (f, v, yo_int (f, yo_index, item->base));

        at[i] = v;
    }
}

/* Return whether a view is all of V.  */
static bool
iswhole (yo_kern_t *f, const op_t *op, yo_val_t v)
{
    bool whole = hasshape (f, v, &op->out);

    for (int i = 0; i < op->nitems && whole; i++)
    {
        const item_t *item = &op->items[i];

        whole = !item->base && item->step == 1 && item->axis == i && !item->in;
    }

    return whole;
}

/* Return the elements of IN[0] that the view OP has.  */
static yo_val_t
view (yo_kern_t *f, const op_t *op, const yo_val_t *in)
{
    yo_val_t axes[yo_maxrank], at[yo_maxrank];

    /* This reads memory now, as it may change.  */
    if (iswhole (f, op, in[0]))
        return yo_loadv (f, in[0], 0, NULL);

    addaxes (f, &op->out, axes);
    locate (f, op, in, axes, at);

    yo_val_t v = yo_loadv (f, in[0], op->nitems, at);

    return op->out.rank ? yo_bindv (f, v, op->out.rank, axes) : v;
}

/* Add OP for the COUNT values IN to the kernel F, and return the result.  */
yo_val_t
emit (yo_kern_t *f, const op_t *op, int count, const yo_val_t *in)
{
    word_t num = { .i = op->num };
    yo_val_t axis;

    switch (op->kind)
    {
    case opnum:
        return op->code == numreal ? yo_real (f, op->out.type, num.r)
                                   : yo_int (f, op->out.type, num.i);
    case opcount:
        axis = yo_axis (f, op->num);

        return yo_bindv (f, axis, 1, &axis);
    case opcast:
        return yo_cast (f, in[0], op->out.type);
    case opbits:
        return yo_bitcast (f, in[0], op->out.type);
    case opreduce:
        return reduce (f, op, in[0]);
    case opview:
        return view (f, op, in);
    default:
        return elementwise (f, op, count, in);
    }
}

/* Store V to the part of the memory IN[0], or combine them with the operation
   CODE if it is not negative.  If MASK is a value, only do so where it is true.
   */
void
emitstore (yo_kern_t *f, const op_t *part, const yo_val_t *in, int code,
           yo_val_t v, yo_val_t mask)
{
    yo_val_t axes[yo_maxrank], at[yo_maxrank], to = in[0];
    const fact_t *out = &part->out;
    int count = part->nitems;

    addaxes (f, out, axes);

    if (code < 0 && !mask.id && iswhole (f, part, to))
    {
        if (yo_rank (f, v) > 0 && !hasshape (f, v, out))
            v = yo_bindv (f, element (f, v, out, axes), out->rank, axes);

        return yo_storev (f, to, v, 0, NULL);
    }

    locate (f, part, in, axes, at);
    v = element (f, v, out, axes);

    if (mask.id)
        mask = element (f, mask, out, axes);

    if (code < 0 && mask.id)
        yo_storeifv (f, mask, to, v, count, at);
    else if (code < 0)
        yo_storev (f, to, v, count, at);
    else if (mask.id)
        yo_updateifv (f, code, mask, to, v, count, at);
    else
        yo_updatev (f, code, to, v, count, at);
}
