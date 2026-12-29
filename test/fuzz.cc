/* fuzz.cc - Random programs, which an interpreter computes too.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A program stores expressions of random types and positions into its
   arguments, also in a loop.  Its floats are small integers, so that no
   order of the operations changes the result.  The environment has

     FUZZ_SEED   the only program to run, from the message of a failure
     FUZZ_FIRST  the first program, 0 without it
     FUZZ_COUNT  the number of programs, 160 without it
     FUZZ_DEPTH  the depth of expressions, to look for a smaller failure.  */

#include "test.h"

#include <signal.h>

static constexpr int mostnodes = 2000;
static constexpr int mostaxes = 200;
static constexpr int nplaces = 4;
static constexpr int mostscope = 8;

/* The most evaluations of a part of an expression.  */
static constexpr int mostruns = 100000;

/* The kinds of expressions.  */
enum form
{
    fconst,
    faxis,
    fload,
    fview,
    funary,
    fbinary,
    fselect,
    fcast,
    fbits,
    freduce
};

typedef enum form form_t;

/* An axis, or the number of an iteration, and its present value.  */
struct axis
{
    val_t ten;
    int64_t size, now;
    bool isloop;
};

typedef struct axis axis_t;

/* An argument, and its elements in the interpreter.  */
struct place
{
    val_t ten;
    yo_type_t type;
    dims_t shape;
    void *now;
};

typedef struct place place_t;

/* An expression without a shape.  */
struct node
{
    form_t form;
    yo_type_t type;
    val_t ten;
    yo_unop_t unop;
    yo_binop_t binop;
    node *in[3];

    /* For FLOAD.  DATA is nullptr in a loop, where the place changes.  */
    const place_t *place;
    const void *data;

    /* The axes of FREDUCE and FVIEW, and for FVIEW their indices are in
       IN.  */
    int axes[2];

    /* The number of FAXIS, or the value of FCONST.  */
    int number;
    num_t value;

    /* The largest absolute value, for floats.  */
    double most;

    /* The value at the time of STAMP.  */
    uint64_t stamp;
    num_t memo;
};

typedef struct node node_t;

static node_t nodes[mostnodes];
static axis_t axes[mostaxes];
static place_t places[nplaces];
static int nnodes, naxes;
static uint64_t stamp, seed;
static yo_kern_t *kern;

/* The axes that an expression may use, and how often it is computed.  */
static int scope[mostscope], nscope;
static int64_t runs;

/* The first expression that may be used again, and whether a loop is open.  */
static int first;
static bool inloop;

static const yo_type_t types[]
    = { yo_bool, yo_i8,       yo_u8,       yo_i16,      yo_i32,
        yo_u32,  yo_i64,      yo_u64,      yo_f32,      yo_f64,
        yo_f16,  yo_uint (2), yo_sint (3), yo_uint (4), yo_sint (1) };

static const int64_t sizes[] = { 1, 2, 3, 7, 8, 9, 16, 17, 33, 40, 65, 130 };

/* The types and sizes of one program.  Few of them, so that its parts fit
   together.  */
static yo_type_t mytypes[3];
static int64_t mysizes[3];

static node_t *expression (yo_type_t t, int depth);
static num_t eval (node_t *n);

/* Return a random type, mostly one of the program.  */
static yo_type_t
anytype ()
{
    return between (0, 9) ? mytypes[rnd () % 3]
                          : types[rnd () % std::size (types)];
}

/* The interpreter.  */

/* Return the element of N, which is a tensor from other axes.  */
static num_t
evalview (node_t *n)
{
    int64_t old[2], at[2];

    for (int i = 0; i < 2; i++)
        at[i] = eval (n->in[i + 1]).i;

    for (int i = 0; i < 2; i++)
    {
        old[i] = axes[n->axes[i]].now;
        axes[n->axes[i]].now = at[i];
    }

    stamp++;

    num_t v = eval (n->in[0]);

    for (int i = 0; i < 2; i++)
        axes[n->axes[i]].now = old[i];

    stamp++;

    return v;
}

/* Return the reduction N.  */
static num_t
evalreduce (node_t *n)
{
    axis_t &a = axes[n->axes[0]];
    num_t total = { 0, 0 };

    for (int64_t i = 0; i < a.size; i++)
    {
        a.now = i;
        stamp++;

        num_t v = eval (n->in[0]);

        total = i ? apply2 (n->binop, n->type, total, v) : v;
    }

    stamp++;

    return total;
}

/* Return the element that N loads.  Abort if it is outside.  */
static num_t
evalload (node_t *n)
{
    long long i = eval (n->in[0]).i, j = eval (n->in[1]).i;
    const dims_t &shape = n->place->shape;

    if (i < 0 || j < 0 || i >= shape[0] || j >= shape[1])
    {
        printf ("mistake in the test: position %lld, %lld\n", i, j);
        abort ();
    }

    return load (n->data ? n->data : n->place->now, n->type, i * shape[1] + j);
}

/* Compute the value of N.  */
static num_t
compute (node_t *n)
{
    switch (n->form)
    {
    case fconst:
        return n->value;
    case faxis:
    {
        uint64_t now = axes[n->number].now;

        return { now, 0 };
    }
    case fload:
        return evalload (n);
    case fview:
        return evalview (n);
    case freduce:
        return evalreduce (n);
    case fselect:
        return eval (n->in[eval (n->in[0]).i ? 1 : 2]);
    default:
        break;
    }

    num_t a = eval (n->in[0]);

    if (n->form == funary)
        return apply1 (n->unop, n->type, a);

    if (n->form != fbinary)
        return convert (n->in[0]->type, n->type, a);

    num_t b = eval (n->in[1]);

    return apply2 (n->binop, n->in[0]->type, a, b);
}

/* Return the value of N for the present indices.  */
static num_t
eval (node_t *n)
{
    if (n->stamp != stamp)
    {
        num_t v = compute (n);

        n->memo = v;
        n->stamp = stamp;
    }

    return n->memo;
}

/* The generator.  */

/* Return a new expression of the form FORM and the type T, whose value in
   the kernel is TEN.  */
static node_t *
newnode (form_t form, yo_type_t t, val_t ten)
{
    node_t *n = &nodes[nnodes++];

    if (nnodes == mostnodes)
    {
        printf ("mistake in the test: too many expressions\n");
        abort ();
    }

    *n = node_t ();
    n->form = form;
    n->type = t;
    n->ten = ten;
    n->most = 8;

    return n;
}

/* Return A OP B.  */
static node_t *
binary (yo_binop_t op, node_t *a, node_t *b)
{
    yo_type_t t = a->type;

    if (op >= yo_op_eq)
        t = yo_bool;

    node_t *n = newnode (fbinary, t, binary (op, a->ten, b->ten));

    n->binop = op;
    n->in[0] = a;
    n->in[1] = b;
    n->most = op == yo_op_mul                      ? a->most * b->most
              : op == yo_op_add || op == yo_op_sub ? a->most + b->most
                                                   : fmax (a->most, b->most);

    return n;
}

/* Return the number X of type T.  */
static node_t *
constant (yo_type_t t, int64_t x)
{
    val_t like = cast (axis (kern, 1), t);
    node_t *n = newnode (fconst, t, like.num (x));

    long double real = x;

    n->value = { wrap (t, x), real };
    n->most = std::abs (real);

    return n;
}

/* Return A in the type T.  */
static node_t *
cast (node_t *a, yo_type_t t)
{
    node_t *n = newnode (fcast, t, cast (a->ten, t));
    int width = yo_width (a->type);

    n->in[0] = a;
    n->most = isreal (a->type) ? a->most : ldexp (1.0, width);

    return n;
}

/* Return A, limited to the numbers from LOW to HIGH.  */
static node_t *
limit (node_t *a, int64_t low, int64_t high)
{
    node_t *n = binary (yo_op_max, a, constant (a->type, low));

    n = binary (yo_op_min, n, constant (a->type, high));
    n->most = 8;

    return n;
}

/* Return A, or something with fewer digits if floats could round soon.  */
static node_t *
tame (node_t *a)
{
    double most = 0.25 / epsilon (a->type);

    return isreal (a->type) && a->most * 64 > most ? limit (a, -8, 8) : a;
}

/* Return the axis number I as an expression.  */
static node_t *
axisnode (int i)
{
    node_t *n = newnode (faxis, yo_index, axes[i].ten);

    n->number = i;

    return n;
}

/* Return the number of a new axis of length SIZE.  */
static int
newaxis (int64_t size)
{
    axes[naxes] = { axis (kern, size), size, 0, false };

    return naxes++;
}

/* Return a position in a dimension of length SIZE.  */
static node_t *
position (int64_t size, int depth)
{
    int i = scope[rnd () % nscope];
    int64_t left = size - axes[i].size;
    node_t *n;

    if (depth > 0 && between (0, 9) == 0)
    {
        n = cast (expression (yo_u8, depth - 1), yo_index);

        return binary (yo_op_rem, n, constant (yo_index, size));
    }

    if (left < 0)
        return constant (yo_index, between (0, size - 1));

    n = axisnode (i);

    if (between (0, 5) == 0)
        return binary (yo_op_sub, constant (yo_index, size - 1), n);

    if (left && between (0, 1))
        return binary (yo_op_add, n, constant (yo_index, between (0, left)));

    return n;
}

/* Return the element of P at the positions I and J.  */
static node_t *
loadnode (const place_t &p, node_t *i, node_t *j)
{
    node_t *n = newnode (fload, p.type, p.ten (i->ten, j->ten));

    n->in[0] = i;
    n->in[1] = j;
    n->place = &p;
    n->data = inloop ? nullptr : p.now;

    return n;
}

/* Return an element of an argument with the type T, or a number if there
   is none.  */
static node_t *
leaf (yo_type_t t, int depth)
{
    int at = rnd () % nplaces;

    if (between (0, 6) == 0)
        return constant (t, between (-3, 7));

    if (between (0, 6) == 0 && !isreal (t))
        return cast (axisnode (scope[rnd () % nscope]), t);

    for (int tries = 0; tries < nplaces && places[at].type != t; tries++)
        at = (at + 1) % nplaces;

    const place_t &p = places[at];
    node_t *i = position (p.shape[0], depth);
    node_t *j = position (p.shape[1], depth);
    node_t *n = loadnode (p, i, j);

    if (p.type == t)
        return n;

    /* Floats become integers only if the types have them.  */
    if (isreal (p.type) && !isreal (t))
    {
        int digits = yo_width (t) - hassign (t);
        int64_t most = digits < 3 ? (1 << digits) - 1 : 7;

        n = limit (n, hassign (t) ? -most - 1 : 0, most);
    }

    return tame (cast (n, t));
}

/* Return A OP B for integers, for an OP that is not always defined.  */
static node_t *
careful (yo_binop_t op, node_t *a, int depth)
{
    yo_type_t t = a->type;

    if (op == yo_op_shl || op == yo_op_shr)
    {
        int64_t most = yo_width (t) - 1;

        /* Small numbers with a sign do not have all distances.  */
        return binary (op, a, constant (t, between (0, most < 3 ? most : 3)));
    }

    if (yo_width (t) < 8)
        return binary (op, a, constant (t, 1));

    node_t *b = binary (yo_op_and, expression (t, depth - 1), constant (t, 7));

    return binary (op, a, binary (yo_op_or, b, constant (t, 1)));
}

/* Return a random operation of type T with two operands.  */
static node_t *
makebinary (yo_type_t t, int depth)
{
    static const yo_binop_t all[]
        = { yo_op_add, yo_op_sub, yo_op_mul, yo_op_min, yo_op_max, yo_op_and,
            yo_op_or,  yo_op_xor, yo_op_shl, yo_op_shr, yo_op_div, yo_op_rem };

    static const yo_binop_t comparisons[]
        = { yo_op_eq, yo_op_ne, yo_op_lt, yo_op_le };

    yo_binop_t op = all[rnd () % (isreal (t) ? 5 : std::size (all))];
    node_t *a = expression (t, depth - 1);

    if (t == yo_bool && between (0, 1))
    {
        a = expression (anytype (), depth - 1);
        op = comparisons[between (0, 3)];

        return binary (op, a, expression (a->type, depth - 1));
    }

    if (op == yo_op_shl || op == yo_op_shr || op == yo_op_div
        || op == yo_op_rem)
        return careful (op, a, depth);

    return tame (binary (op, a, expression (t, depth - 1)));
}

/* Return a random operation of type T with one operand.  */
static node_t *
makeunary (yo_type_t t, int depth)
{
    static const yo_unop_t ints[]
        = { yo_op_neg, yo_op_not, yo_op_abs, yo_op_popcount };

    static const yo_unop_t reals[]
        = { yo_op_neg, yo_op_abs, yo_op_floor, yo_op_round };

    yo_unop_t op = (isreal (t) ? reals : ints)[rnd () % 4];
    node_t *a = expression (t, depth - 1);
    node_t *n = newnode (funary, t, unary (op, a->ten));

    n->unop = op;
    n->in[0] = a;
    n->most = a->most;

    return n;
}

/* Return a random selection of type T.  */
static node_t *
makeselect (yo_type_t t, int depth)
{
    node_t *c = expression (yo_bool, depth - 1);
    node_t *a = expression (t, depth - 1), *b = expression (t, depth - 1);
    node_t *n = newnode (fselect, t, select (c->ten, a->ten, b->ten));

    n->in[0] = c;
    n->in[1] = a;
    n->in[2] = b;
    n->most = fmax (a->most, b->most);

    return n;
}

/* Another type and back to T, or the same bits with and without a sign.  */
static node_t *
makecast (yo_type_t t, int depth)
{
    yo_type_t from = anytype ();

    if (!isreal (t) && between (0, 2) == 0)
    {
        from = (t >> 24) == 2 ? yo_uint (yo_width (t)) : yo_sint (yo_width (t));

        node_t *a = expression (t, depth - 1);

        a = cast (a, from);

        node_t *n = newnode (fbits, t, bitcast (a->ten, t));

        n->in[0] = a;

        return n;
    }

    while (isreal (from) && !isreal (t))
        from = anytype ();

    return tame (cast (expression (from, depth - 1), t));
}

/* Return the reduction of A with OP over the axis number L.  */
static node_t *
reducenode (yo_binop_t op, node_t *a, int l)
{
    node_t *n
        = newnode (freduce, a->type, reduce (op, a->ten, { axes[l].ten }));

    n->binop = op;
    n->in[0] = a;
    n->axes[0] = l;
    n->most = op == yo_op_add ? a->most * axes[l].size : a->most;

    return tame (n);
}

/* Return a random reduction of type T.  */
static node_t *
makereduce (yo_type_t t, int depth)
{
    static const yo_binop_t ops[]
        = { yo_op_add, yo_op_min, yo_op_max, yo_op_xor,
            yo_op_mul, yo_op_and, yo_op_or };

    yo_binop_t op = ops[rnd () % (isreal (t) ? 3 : std::size (ops))];
    int64_t size = between (0, 2) ? mysizes[rnd () % 3] : between (1, 9);
    int64_t before = runs;

    if (runs * size > mostruns || nscope == mostscope)
        return leaf (t, depth);

    runs *= size;
    scope[nscope++] = newaxis (size);

    node_t *a = expression (t, depth - 1);

    runs = before;

    return reducenode (op, a, scope[--nscope]);
}

/* Return the element of P at the axes I and J, or at J and I.  */
static node_t *
element (const place_t &p, int i, int j, bool turn)
{
    node_t *a = axisnode (turn ? j : i), *b = axisnode (turn ? i : j);

    return loadnode (p, a, b);
}

/* Return an argument whose shape is that of the axes I and J, turned or
   not.  Return nullptr if there is none.  */
static const place_t *
findplace (int i, int j, bool turn)
{
    int64_t m = axes[turn ? j : i].size, n = axes[turn ? i : j].size;

    for (uint64_t e = rnd () % nplaces, left = nplaces; left; left--, e++)
    {
        const place_t &p = places[e % nplaces];

        if (p.shape[0] == m && p.shape[1] == n)
            return &p;
    }

    return nullptr;
}

/* An element of a matrix product, with random layouts of the operands.  */
static node_t *
makeproduct (yo_type_t t, int depth)
{
    int64_t size = mysizes[rnd () % 3];
    bool turna = rnd () & 1, turnb = rnd () & 1;
    int i = scope[nscope - 2 < 0 ? 0 : nscope - 2], j = scope[nscope - 1];

    if (nscope < 2 || axes[i].isloop || axes[j].isloop
        || runs * size > mostruns)
        return leaf (t, depth);

    int l = newaxis (size);
    const place_t *p = findplace (i, l, turna), *q = findplace (l, j, turnb);

    if (!p || !q || (!isreal (t) && (isreal (p->type) || isreal (q->type))))
        return leaf (t, depth);

    node_t *a = tame (cast (element (*p, i, l, turna), t));
    node_t *b = tame (cast (element (*q, l, j, turnb), t));

    a = tame (binary (yo_op_mul, a, b));

    return reducenode (yo_op_add, a, l);
}

/* An element of a tensor that is computed over two other axes.  */
static node_t *
makeview (yo_type_t t, int depth)
{
    int old[mostscope], count = nscope, pair[2];
    int64_t shape[2], before = runs;

    for (int i = 0; i < 2; i++)
        shape[i] = between (0, 1) ? mysizes[rnd () % 3] : between (1, 20);

    memcpy (old, scope, sizeof scope);

    for (int i = 0; i < 2; i++)
        pair[i] = scope[i] = newaxis (shape[i]);

    nscope = 2;
    runs = shape[0] * shape[1];

    node_t *a = expression (t, depth - 1);

    runs = before;
    memcpy (scope, old, sizeof scope);
    nscope = count;

    val_t all = bind (a->ten, { axes[pair[0]].ten, axes[pair[1]].ten });

    node_t *i = position (shape[0], 0), *j = position (shape[1], 0);
    node_t *n = newnode (fview, t, all (i->ten, j->ten));

    n->in[0] = a;
    n->in[1] = i;
    n->in[2] = j;
    memcpy (n->axes, pair, sizeof pair);
    n->most = a->most;

    return n;
}

/* Return whether all axes of N are in the scope.  */
static bool
isvisible (const node_t *n)
{
    if (n->form == faxis)
    {
        for (int i = 0; i < nscope; i++)
        {
            if (scope[i] == n->number)
                return true;
        }

        return false;
    }

    /* Parts with axes of their own are not used again.  */
    if (n->form == freduce || n->form == fview)
        return false;

    for (int i = 0; i < 3; i++)
    {
        if (n->in[i] && !isvisible (n->in[i]))
            return false;
    }

    return true;
}

/* Return a random expression of type T.  */
static node_t *
expression (yo_type_t t, int depth)
{
    if (depth <= 0 || nnodes > mostnodes / 2)
        return leaf (t, 0);

    /* The compiler sees shared parts, and values from before a store.  */
    if (between (0, 5) == 0 && nnodes > first)
    {
        for (int tries = 0; tries < 10; tries++)
        {
            node_t *n = &nodes[between (first, nnodes - 1)];

            if (n->type == t && isvisible (n))
                return n;
        }
    }

    switch (between (0, 12))
    {
    case 0:
        return leaf (t, depth);
    case 1:
    case 2:
        return makeunary (t, depth);
    case 3:
        return makeselect (t, depth);
    case 4:
    case 5:
        return makecast (t, depth);
    case 6:
        return makereduce (t, depth);
    case 7:
        return makeview (t, depth);
    case 8:
        return makeproduct (t, depth);
    default:
        return makebinary (t, depth);
    }
}

/* Statements.  */

/* A store of VALUE at the positions TO for each index of the axes PAIR, or
   an update with OP.  */
struct statement
{
    place_t *place;
    node_t *value, *to[2];
    int pair[2];
    bool isupdate;
    yo_binop_t op;
};

typedef struct statement statement_t;

/* Add a store of a random expression into a random part of an argument.  */
static statement_t
makestore (int depth)
{
    place_t &p = places[rnd () % nplaces];
    statement_t s = {};

    s.place = &p;
    s.isupdate = between (0, 5) == 0;

    bool ispart = between (0, 2) == 0;

    runs = 1;

    for (int d = 0; d < 2; d++)
    {
        int64_t size = p.shape[d];

        if (ispart || s.isupdate)
            size = between (1, size);

        scope[nscope++] = s.pair[d] = newaxis (size);
        runs *= size;
    }

    s.value = expression (p.type, depth);

    for (int d = 0; d < 2; d++)
    {
        int64_t shift = between (0, p.shape[d] - axes[s.pair[d]].size);
        node_t *n = axisnode (s.pair[d]);

        if (s.isupdate && between (0, 1))
            n = binary (yo_op_div, n, constant (yo_index, between (1, 4)));

        s.to[d] = shift ? binary (yo_op_add, n, constant (yo_index, shift)) : n;
    }

    val_t at = p.ten (s.to[0]->ten, s.to[1]->ten);

    if (s.isupdate)
    {
        static const yo_binop_t updates[] = { yo_op_add, yo_op_min, yo_op_max };

        s.op = updates[rnd () % 3];
        update (s.op, at, s.value->ten);
    }
    else
    {
        store (at, s.value->ten);
    }

    nscope -= 2;

    return s;
}

/* Do S in the interpreter.  All of it sees the elements from before.  */
static void
execute (const statement_t &s)
{
    place_t &p = *s.place;
    size_t size = bytes (p.type, p.shape[0] * p.shape[1]);
    void *next = allocate (size);
    axis_t &i = axes[s.pair[0]], &j = axes[s.pair[1]];

    memcpy (next, p.now, size);

    for (int64_t e = 0; e < i.size * j.size; e++)
    {
        i.now = e / j.size;
        j.now = e % j.size;
        stamp++;

        num_t v = eval (s.value);
        int64_t row = eval (s.to[0]).i, column = eval (s.to[1]).i;
        int64_t at = row * p.shape[1] + column;

        if (s.isupdate)
            v = apply2 (s.op, p.type, load (next, p.type, at), v);

        save (next, p.type, at, v);
    }

    p.now = next;
}

/* Begin a new kernel with random arguments, and add their buffers to B.  */
static void
start (bufs_t &b)
{
    nnodes = naxes = nscope = first = 0;
    inloop = false;
    stamp = 1;
    kern = yo_kernel (ctx, nullptr);

    for (int i = 0; i < 3; i++)
    {
        mytypes[i] = types[rnd () % std::size (types)];
        mysizes[i] = sizes[rnd () % std::size (sizes)];
    }

    for (place_t &p : places)
    {
        p.type = anytype ();
        p.shape = { 0, 0 };

        for (int64_t &length : p.shape)
            length = mysizes[rnd () % 3];

        p.ten = arg (kern, p.type, p.shape);
        p.now = some (p.type, p.shape[0] * p.shape[1]);
        b.push_back (newbuf (p.type, p.shape, p.now));
    }
}

/* Add a loop with stores, and do it in the interpreter.  */
static void
makeloop (int depth)
{
    statement_t body[3];
    int count = between (1, 3), number = naxes++;
    int64_t times = between (1, 5);
    axis_t &iteration = axes[number];

    iteration = { loop (kern, times), times, 0, true };
    inloop = true;
    scope[nscope++] = number;

    for (int i = 0; i < count; i++)
    {
        first = nnodes;
        body[i] = makestore (depth);
    }

    yo_endloop (kern);
    nscope--;
    inloop = false;
    first = nnodes;

    for (int64_t t = 0; t < times; t++)
    {
        iteration.now = t;

        for (int i = 0; i < count; i++)
            execute (body[i]);
    }
}

/* Floats grow in a loop and by updates, so make them small again.  */
static void
calm ()
{
    for (place_t &p : places)
    {
        int64_t n = p.shape[0] * p.shape[1];
        void *next = allocate (bytes (p.type, n));

        if (!isreal (p.type))
            continue;

        store (p.ten, min (max (p.ten, p.ten.num (-8)), p.ten.num (8)));

        for (int64_t e = 0; e < n; e++)
        {
            num_t v = load (p.now, p.type, e);

            v.f = v.f < -8 ? -8 : v.f > 8 ? 8 : v.f;
            save (next, p.type, e, v);
        }

        p.now = next;
    }
}

/* Build the program SEED, run it in both ways, and compare.  */
static void
program ()
{
    const char *fixed = getenv ("FUZZ_DEPTH");
    int before = failures;
    bufs_t b;

    state = seed * 1000003;
    start (b);

    int depth = between (1, 5);

    if (fixed)
        depth = atoi (fixed);

    for (int64_t left = between (1, 3); left; left--)
    {
        if (between (0, 3) == 0)
        {
            makeloop (depth > 3 ? 3 : depth);
        }
        else
        {
            statement_t s = makestore (depth);

            execute (s);
        }

        calm ();
    }

    if (run (__FILE__, __LINE__, kern, b))
    {
        for (int i = 0; i < nplaces; i++)
        {
            const place_t &p = places[i];
            int64_t n = p.shape[0] * p.shape[1];

            if (!NEAR (b[i], p.type, n, p.now, isreal (p.type) ? 1e-300 : 0))
                printf ("  argument %d of type 0x%x\n", i, p.type);
        }
    }

    for (yo_buf_t *buffer : b)
        yo_buffree (buffer);

    unsigned long long number = seed;

    if (failures > before)
        printf ("  FUZZ_SEED=%llu\n", number);
}

/* Say which program crashed, and crash with the signal NUMBER.  */
static void
crash (int number)
{
    char text[64];

    unsigned long long which = seed;
    int size = snprintf (text, sizeof text, "crash of FUZZ_SEED=%llu\n", which);

    if (write (STDOUT_FILENO, text, size) != size)
        _exit (1);

    signal (number, SIG_DFL);
    raise (number);
}

/* Run part I of 16 of the programs.  */
static void
part (int i)
{
    const char *count = getenv ("FUZZ_COUNT"), *one = getenv ("FUZZ_SEED");
    const char *begins = getenv ("FUZZ_FIRST");
    uint64_t low = begins ? strtoull (begins, nullptr, 10) / 16 * 16 : 0;
    uint64_t high = low + (count ? strtoull (count, nullptr, 10) : 160);

    for (int number : { SIGSEGV, SIGABRT, SIGFPE, SIGALRM })
        signal (number, crash);

    if (one)
    {
        seed = strtoull (one, nullptr, 10);

        if (seed % 16 == uint64_t (i))
            program ();

        return;
    }

    for (seed = low + i; seed < high; seed += 16)
    {
        program ();
        release ();
    }
}

/* Each of these runs one part, so that the parts run at the same time.  */
#define PART(n)                                                                \
    static void part##n ()                                                     \
    {                                                                          \
        part (n);                                                              \
    }                                                                          \
    static_assert (true)

PART (0);
PART (1);
PART (2);
PART (3);
PART (4);
PART (5);
PART (6);
PART (7);
PART (8);
PART (9);
PART (10);
PART (11);
PART (12);
PART (13);
PART (14);
PART (15);

MAIN (TEST (part0), TEST (part1), TEST (part2), TEST (part3), TEST (part4),
      TEST (part5), TEST (part6), TEST (part7), TEST (part8), TEST (part9),
      TEST (part10), TEST (part11), TEST (part12), TEST (part13), TEST (part14),
      TEST (part15))
