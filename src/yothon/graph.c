/* graph.c - Arrays that are computed when they are needed.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "mod.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Nodes.  */

/* Drop a reference to N, which may be NULL.  */
void
nodefree (node_t *n)
{
    if (!n || --n->refs)
        return;

    yo_buffree (n->buf);

    for (int i = 0; i < n->count; i++)
        nodefree (n->in[i]);

    Py_XDECREF (n->owner);
    Py_XDECREF (n->dev);
    free (n->op.items);
    free (n);
}

/* Return how many elements FACT has.  */
static int64_t
countall (const fact_t *fact)
{
    int64_t count = 1;

    for (int i = 0; i < fact->rank; i++)
        count *= fact->dims[i];

    return count;
}

/* Return a new node for OP with room for COUNT inputs.  */
static node_t *
allocnode (const op_t *op, int count)
{
    node_t *n = calloc (1, sizeof *n + count * sizeof (node_t *));

    if (!n)
        return PyErr_NoMemory (), NULL;

    n->op = *op;
    n->refs = 1;
    n->most = count && op->kind != opleaf ? 1 : countall (&op->out);

    return n;
}

/* Return a node with the elements BUF, which this takes, on the device DEV.
   WHOLE is the node whose memory they are a part of, or NULL.  Fail with the
   last error of Yo if BUF is NULL.  */
node_t *
newleaf (PyObject *dev, const fact_t *fact, yo_buf_t *buf, node_t *whole)
{
    op_t op = { .kind = opleaf, .out = *fact };
    node_t *n = buf ? allocnode (&op, whole != NULL) : yofail ();

    if (!n)
        return yo_buffree (buf), NULL;

    n->buf = buf;
    n->dev = Py_NewRef (dev);

    /* A part of a part keeps the whole.  */
    if (whole)
    {
        n->in[n->count++] = whole->count ? whole->in[0] : whole;
        n->in[0]->refs++;
    }

    return n;
}

/* Return a node with new memory on the device DEV, for what FACT says.  */
node_t *
newmem (PyObject *dev, const fact_t *fact)
{
    return newleaf (
        dev, fact,
        yo_bufnewv (asdev (dev)->ctx, fact->type, fact->rank, fact->dims),
        NULL);
}

/* Return a node that computes OP for the COUNT arrays IN later.  */
node_t *
newnode (const op_t *op, int count, PyObject *const *in)
{
    /* A graph that never runs would grow in a loop.  */
    enum
    {
        mostdepth = 128
    };

    node_t *n = allocnode (op, count);
    size_t size = op->nitems * sizeof *op->items;

    if (!n)
        return NULL;

    n->op.items = NULL;

    if (size)
    {
        item_t *items = malloc (size);

        if (!items)
            return nodefree (n), PyErr_NoMemory (), NULL;

        n->op.items = memcpy (items, op->items, size);
    }

    for (int i = 0; i < count; i++)
    {
        node_t *x = asarr (in[i])->node;

        if (x->depth >= mostdepth && evaluate (x))
            return nodefree (n), NULL;

        if (x->dev && n->dev && x->dev != n->dev)
        {
            PyErr_SetString (PyExc_ValueError,
                             "the arrays are on different devices; use to()");

            return nodefree (n), NULL;
        }

        if (x->dev && !n->dev)
            n->dev = Py_NewRef (x->dev);

        n->depth = Py_MAX (n->depth, x->depth + 1);
        n->most = Py_MAX (n->most, x->most);
        n->in[n->count++] = x;
        x->refs++;
    }

    return n;
}

/* Return whether only one array uses the memory of N.  */
bool
issole (const node_t *n)
{
    return n->refs == 1 && (!n->count || n->in[0]->refs == 1);
}

/* Make sure that no other array sees what is written to A, with a copy if
   needed.  */
int
makeown (arr_t *a)
{
    node_t *n = a->node;

    if (issole (n))
        return 0;

    node_t *copy = newmem (n->dev, &n->op.out);

    if (!copy)
        return -1;

    if (yo_bufcopy (copy->buf, 0, n->buf, 0, yo_bufsize (n->buf)))
        return nodefree (copy), yofail (), -1;

    a->node = copy;
    nodefree (n);

    return 0;
}

/* Programs.  */

/* What a kernel computes.  The key tells two of them apart.  */
struct prog
{
    uint64_t visit;
    unsigned places;

    /* Those in memory, and the numbers that are likely to change from one run
       to the next.  Both are arguments.  */
    node_t *leaves, **lastleaf, *nums, **lastnum;
    int nleaves, nnums;

    /* The visits up to START were for programs before this one.  AGAIN is an
       array that one of them computed too, and that should get memory.  */
    uint64_t start;
    node_t *again;

    int64_t *key;
    size_t size, room;
    bool isfull; /* There was no memory for the key.  */
};

typedef struct prog prog_t;

static uint64_t lastvisit;

/* Append N to the key of P.  */
static void
push (prog_t *p, int64_t n)
{
    if (p->size == p->room)
    {
        size_t room = p->room * 2 + 64;
        int64_t *key = realloc (p->key, room * sizeof *key);

        if (!key)
        {
            p->isfull = true;

            return;
        }

        p->key = key;
        p->room = room;
    }

    p->key[p->size++] = n;
}

/* Append OP to the key of P, with its number only if ISKNOWN.  */
static void
pushop (prog_t *p, const op_t *op, bool isknown)
{
    const fact_t *out = &op->out;

    push (p, (int64_t)out->type << 32 | op->kind << 24 | op->code << 16
                 | out->rank << 8 | op->nitems);

    push (p, isknown ? op->num : INT64_MIN);

    for (int i = 0; i < out->rank; i++)
        push (p, out->dims[i]);

    for (int i = 0; i < op->nitems; i++)
    {
        push (p, op->items[i].base);
        push (p, op->items[i].step);
        push (p, op->items[i].axis << 8 | op->items[i].in);
    }
}

/* Return whether the compiler should know a number, as in x * 2.  */
static bool
isspecial (const op_t *op)
{
    word_t num = { .i = op->num };
    double x = fabs (op->code == numreal ? num.r : num.i);

    return op->code != numpos
           && (!isfinite (x) || x == 0.5
               || (x == trunc (x) && (x <= 64 || x >= 0x1p53)));
}

/* Return whether N is worth memory once a second program needs it.  Views and
   numbers are not, nor is what is larger than all that it is made of.  */
static bool
iskept (const node_t *n)
{
    return n->op.kind >= opunary && n->op.kind != opview
           && countall (&n->op.out) <= n->most;
}

/* Add N and all that it needs.  ISSHARED tells whether something else than this
   program may need N later.  */
static void
gather (prog_t *p, node_t *n, bool isshared)
{
    if (n->visit == p->visit)
        return;

    if (isshared && n->visit && n->visit <= p->start && iskept (n))
    {
        p->again = n;

        return;
    }

    n->visit = p->visit;
    n->next = NULL;

    /* What a shared view reads is shared with it.  */
    isshared &= n->op.kind == opview;

    for (int i = 0; i < n->count && !n->buf; i++)
        gather (p, n->in[i], isshared || n->in[i]->refs > 1);

    n->place = p->places++;

    bool ischanging = n->op.kind == opnum && !isspecial (&n->op);

    if (n->buf)
    {
        *p->lastleaf = n;
        p->lastleaf = &n->next;
        p->nleaves++;
    }
    else if (ischanging)
    {
        *p->lastnum = n;
        p->lastnum = &n->next;
        p->nnums++;
    }

    pushop (p, &n->op, !ischanging);

    for (int i = 0; i < n->count && !n->buf; i++)
        push (p, n->in[i]->place);
}

/* Return the COUNT elements of BITS from START on.  */
static yo_val_t
takebits (yo_kern_t *f, yo_val_t bits, int64_t start, int64_t count)
{
    yo_val_t i = yo_axis (f, count);
    yo_val_t at = yo_add (f, i, yo_int (f, yo_index, start));

    return yo_bind (f, yo_load (f, bits, at), i);
}

/* Return the value of N in the kernel F, which gets the numbers BITS.  */
static yo_val_t
compute (yo_kern_t *f, node_t *n, uint64_t visit, yo_val_t bits)
{
    form_t *form = n->op.kind == opcall ? asform (n->owner) : NULL;
    int count = n->count - (form ? form->nnums : 0);
    yo_val_t in[count + 1];

    if (n->visit == visit)
        return n->val;

    for (int i = 0; i < count; i++)
        in[i] = compute (f, n->in[i], visit, bits);

    n->visit = visit;

    if (!form)
        return n->val = emit (f, &n->op, count, in);

    /* The numbers of a call follow each other.  */
    if (form->nnums)
    {
        in[count] = takebits (f, bits, n->in[count]->place, form->nnums);
        count++;
    }

    return n->val = yo_callv (f, form->kern, count, in);
}

/* Return the kernel for V, or for the store of V to a part of the array IN[0].
 */
static PyObject *
build (const prog_t *p, yo_ctx_t *c, node_t *v, const op_t *part, int count,
       PyObject *const *in)
{
    bool iscall = v->op.kind == opcall;
    yo_kern_t *f
        = yo_kernel (c, iscall ? yo_kname (asform (v->owner)->kern) : NULL);
    const fact_t *out = &v->op.out;
    uint64_t visit = ++lastvisit;
    yo_val_t bits = { 0 }, to, at[yo_maxrank + 1];
    int64_t i = 0, nnums = p->nnums;

    if (!f)
        return yofail ();

    for (node_t *n = p->leaves; n; n = n->next)
    {
        const fact_t *fact = &n->op.out;

        n->val = yo_argv (f, fact->type, fact->rank, fact->dims);
        n->visit = visit;
    }

    if (nnums)
        bits = yo_argv (f, yo_i64, 1, &nnums);

    if (!part)
        to = yo_argv (f, out->type, out->rank, out->dims);

    for (node_t *n = p->nums; n; n = n->next)
    {
        yo_val_t x = yo_load (f, bits, yo_int (f, yo_index, i));

        /* The key is done, so this can be the number of the argument.  */
        n->place = i++;

        if (n->op.code == numreal)
            x = yo_bitcast (f, x, yo_f64);

        n->val = yo_cast (f, x, n->op.out.type);
        n->visit = visit;
    }

    for (int j = 0; j < count; j++)
        at[j] = compute (f, asarr (in[j])->node, visit, bits);

    yo_val_t x = compute (f, v, visit, bits);

    if (part)
        emitstore (f, part, at, -1, x, (yo_val_t){ 0 });
    else
        yo_storev (f, to, x, 0, NULL);

    if (yo_compile (f))
        return yo_kfree (f), yofail ();

    PyObject *form = newform (f, 0);

    if (form)
        asform (form)->nnums = p->nnums;

    return form;
}

/* Return the kernel for a program, which its device keeps.  */
static form_t *
find (const prog_t *p, device_t *d, node_t *v, const op_t *part, int count,
      PyObject *const *in)
{
    const void *bytes = p->key;
    PyObject *form,
        *key = PyBytes_FromStringAndSize (bytes, p->size * sizeof *p->key);

    if (!key || PyDict_GetItemRef (d->kernels, key, &form) < 0)
        return Py_XDECREF (key), NULL;

    if (!form)
    {
        form = build (p, d->ctx, v, part, count, in);

        if (form && PyDict_SetItem (d->kernels, key, form))
            Py_CLEAR (form);
    }

    Py_DECREF (key);

    return form ? asform (form) : NULL;
}

/* Compute V to the buffer TO, or store it to a part of the array IN[0].  */
static int
launch (PyObject *dev, node_t *v, yo_buf_t *to, const op_t *part, int count,
        PyObject *const *in)
{
    uint64_t start = lastvisit;
    prog_t p;

    /* Each turn puts one more array into memory.  */
    for (;;)
    {
        p = (prog_t){ .start = start,
                      .visit = ++lastvisit,
                      .lastleaf = &p.leaves,
                      .lastnum = &p.nums };

        for (int i = 0; i < count; i++)
            gather (&p, asarr (in[i])->node, false);

        gather (&p, v, false);

        if (!p.again)
            break;

        free (p.key);

        if (evaluate (p.again))
            return -1;
    }

    if (part)
        pushop (&p, part, true);

    for (int i = 0; i < count; i++)
        push (&p, asarr (in[i])->node->place);

    /* The result may be anywhere.  */
    push (&p, v->place);

    form_t *form = NULL;

    if (p.isfull)
        PyErr_NoMemory ();
    else
        form = find (&p, asdev (dev), v, part, count, in);

    free (p.key);

    if (!form)
        return -1;

    yo_buf_t *bufs[p.nleaves + 2];
    int64_t bits[p.nnums + 1];
    int n = 0, nbits = 0;

    for (node_t *x = p.leaves; x; x = x->next)
        bufs[n++] = x->buf;

    for (node_t *x = p.nums; x; x = x->next)
        bits[nbits++] = x->op.num;

    int failed = launchform (form, n, bufs, bits, !part, &to);

    Py_DECREF (form);

    return failed;
}

/* Compute N to the buffer TO.  */
int
computeto (node_t *n, yo_buf_t *to)
{
    form_t *form = n->op.kind == opcall ? asform (n->owner) : NULL;
    int count = form ? n->count - form->nnums : 0;
    bool isready = form;

    for (int i = 0; i < count && isready; i++)
        isready = n->in[i]->buf;

    if (!isready)
        return launch (n->dev, n, to, NULL, 0, NULL);

    /* The kernel of the call is all that is needed.  */
    yo_buf_t *bufs[count + 2];
    int64_t bits[form->nnums + 1];

    for (int i = 0; i < count; i++)
        bufs[i] = n->in[i]->buf;

    for (int i = 0; i < form->nnums; i++)
        bits[i] = n->in[count + i]->op.num;

    return launchform (form, count, bufs, bits, 1, &to);
}

/* Compute N, so that it is in memory.  */
int
evaluate (node_t *n)
{
    const fact_t *out = &n->op.out;

    if (n->buf)
        return 0;

    if (!n->dev)
        return fail (PyExc_ValueError, "the array belongs to no device");

    yo_buf_t *buf
        = yo_bufnewv (asdev (n->dev)->ctx, out->type, out->rank, out->dims);

    if (!buf)
        return yofail (), -1;

    if (computeto (n, buf))
        return yo_buffree (buf), -1;

    for (int i = 0; i < n->count; i++)
        nodefree (n->in[i]);

    n->buf = buf;
    n->count = 0;
    n->depth = 0;
    n->most = countall (out);
    n->op.kind = opleaf;
    n->op.nitems = 0;
    free (n->op.items);
    n->op.items = NULL;
    Py_CLEAR (n->owner);

    return 0;
}

/* Compute the array O, unless it is a number.  */
static int
settle (PyObject *o, PyObject *dev)
{
    node_t *n = asarr (o)->node;

    if (n->op.kind == opnum)
        return 0;

    if (!n->dev)
        n->dev = Py_NewRef (dev);

    return evaluate (n);
}

/* Store V to the view PART of the array IN[0].  The other COUNT - 1 inputs of
   the view follow.  */
int
assign (const op_t *part, int count, PyObject *const *in, PyObject *v)
{
    arr_t *to = asarr (in[0]);
    PyObject *dev = to->node->dev;

    /* Only then can the value not use the memory in another shape.  */
    for (int i = 1; i < count; i++)
        if (settle (in[i], dev))
            return -1;

    if (settle (v, dev) || makeown (to))
        return -1;

    return launch (dev, asarr (v)->node, NULL, part, count, in);
}
