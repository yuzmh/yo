/* Random programs, which an interpreter in this file computes too.
   SPDX-License-Identifier: MIT

   A program stores expressions of random types and positions into its
   arguments, also in a loop.  Its floats are small integers, so that no order
   of the operations changes the result.  The environment has

     FUZZ_SEED   the only program to run, from the message of a failure
     FUZZ_FIRST  the first program, 0 without it
     FUZZ_COUNT  the number of programs, 160 without it
     FUZZ_DEPTH  the depth of expressions, to look for a smaller failure  */

#include "test.h"

#include <signal.h>

enum { MOSTNODES = 2000, MOSTAXES = 200, PLACES = 4 };

/* The most evaluations of a part of an expression.  */
enum { MOSTRUNS = 100000 };

/* The kinds of expressions.  */
enum form { CONST, AXIS, LOAD, VIEW, UNARY, BINARY, SELECT, CAST, BITS,
            REDUCE };

/* An axis, or the number of an iteration.  */
struct axis {
    Tensor ten;
    int64_t size, now;
    bool isloop;
};

/* An argument, and its elements in the interpreter.  */
struct place {
    Tensor ten;
    ElementType type;
    int64_t shape[2];
    void *now;
};

/* An expression without a shape.  */
struct node {
    enum form form;
    ElementType type;
    Tensor ten;
    int op;
    const struct node *in[3];

    /* For LOAD.  DATA is nullptr in a loop, where the place changes.  */
    const struct place *place;
    const void *data;

    /* The axes of REDUCE and VIEW, and for VIEW their indices are in IN.  */
    int axes[2];

    /* The number of AXIS, or the value of CONST.  */
    int axis;
    num value;

    /* The largest absolute value, for floats.  */
    double most;

    /* The value at the time of STAMP.  */
    uint64_t stamp;
    num memo;
};

/* The position of an element.  */
struct where {
    const struct node *at[2];
};

static struct node nodes[MOSTNODES];
static struct axis axes[MOSTAXES];
static struct place places[PLACES];
static int nodecount, axiscount;
static uint64_t stamp, seed;
static Kernel kern;

/* The axes that an expression may use, and how often it is computed.  */
static int scope[8], inscope;
static int64_t runs;

/* The first expression that may be used again, and whether a loop is open.  */
static int first;
static bool inloop;

static const ElementType types[] = {
    Bool, I8,  U8,   I16,  I32, U32,  I64, U64,
    F32,  F64, F16,  getUnsigned(2), getSigned(3), getUnsigned(4), getSigned(1)};
static const int64_t sizes[] = {1, 2, 3, 7, 8, 9, 16, 17, 33, 40, 65, 130};

/* The types and sizes of one program.  Few of them, so that its parts fit
   together.  */
static ElementType mytypes[3];
static int64_t mysizes[3];

static struct node *expression(ElementType t, int depth);

static ElementType anytype(void)
{
    return between(0, 9) ? mytypes[rnd() % 3] : types[rnd() % std::size(types)];
}

/* The interpreter.  */

static num eval(const struct node *n);

/* Return the element of N, which is a tensor from other axes.  */
static num evalview(const struct node *n)
{
    int64_t old[2], at[2];
    num v;

    for (int i = 0; i < 2; i++)
        at[i] = (int64_t)eval(n->in[i + 1]).i;
    for (int i = 0; i < 2; i++) {
        old[i] = axes[n->axes[i]].now;
        axes[n->axes[i]].now = at[i];
    }

    stamp++;
    v = eval(n->in[0]);
    for (int i = 0; i < 2; i++)
        axes[n->axes[i]].now = old[i];
    stamp++;

    return v;
}

static num evalreduce(const struct node *n)
{
    struct axis *axis = &axes[n->axes[0]];
    num sum = {0, 0};

    for (int64_t i = 0; i < axis->size; i++) {
        axis->now = i;
        stamp++;

        num v = eval(n->in[0]);
        sum = i ? refbin((BinaryOp)n->op, n->type, sum, v) : v;
    }
    stamp++;

    return sum;
}

static num evalload(const struct node *n)
{
    int64_t i = (int64_t)eval(n->in[0]).i, j = (int64_t)eval(n->in[1]).i;
    const int64_t *shape = n->place->shape;

    if (i < 0 || j < 0 || i >= shape[0] || j >= shape[1]) {
        printf("mistake in the test: position %lld, %lld\n", (long long)i,
               (long long)j);
        abort();
    }

    return load(n->data ? n->data : n->place->now, n->type, i * shape[1] + j);
}

static num evalnew(const struct node *n)
{
    num a, b;

    switch (n->form) {
    case CONST:
        return n->value;
    case AXIS:
        return num{(uint64_t)axes[n->axis].now, 0};
    case LOAD:
        return evalload(n);
    case VIEW:
        return evalview(n);
    case REDUCE:
        return evalreduce(n);
    case SELECT:
        return eval(n->in[eval(n->in[0]).i ? 1 : 2]);
    default:
        break;
    }

    a = eval(n->in[0]);
    if (n->form == UNARY)
        return refun((UnaryOp)n->op, n->type, a);
    if (n->form != BINARY)
        return refcast(n->in[0]->type, n->type, a);
    b = eval(n->in[1]);

    return refbin((BinaryOp)n->op, n->in[0]->type, a, b);
}

/* Return the value of N for the present indices.  */
static num eval(const struct node *n)
{
    struct node *own = &nodes[n - nodes];

    if (n->stamp != stamp) {
        num v = evalnew(n);

        own->memo = v;
        own->stamp = stamp;
    }

    return n->memo;
}

/* The generator.  */

static struct node *newnode(enum form form, ElementType t, Tensor ten)
{
    struct node *n = &nodes[nodecount++];

    if (nodecount == MOSTNODES) {
        printf("mistake in the test: too many expressions\n");
        abort();
    }
    *n = node();
    n->form = form;
    n->type = t;
    n->ten = ten;
    n->most = 8;

    return n;
}

static struct node *binary(BinaryOp op, struct node *a, struct node *b)
{
    ElementType t = op >= BinaryOp::Eq ? Bool : a->type;
    struct node *n = newnode(BINARY, t, binary(op, a->ten, b->ten));

    n->op = int(op);
    n->in[0] = a;
    n->in[1] = b;
    n->most = op == BinaryOp::Mul                   ? a->most * b->most
              : op == BinaryOp::Add || op == BinaryOp::Sub ? a->most + b->most
                                             : fmax(a->most, b->most);

    return n;
}

static struct node *number(ElementType t, int64_t x)
{
    Tensor like = cast(kern.createAxis(1), t);
    struct node *n = newnode(CONST, t, like.getInt(x));

    n->value = num{wrap(t, (uint64_t)x), (long double)x};
    n->most = fabs((double)x);

    return n;
}

static struct node *cast(struct node *a, ElementType t)
{
    struct node *n = newnode(CAST, t, cast(a->ten, t));

    n->in[0] = a;
    n->most = isreal(a->type) ? a->most : ldexp(1, (int)a->type.getWidth());

    return n;
}

/* Return A, limited to the numbers from LO to HI.  */
static struct node *limit(struct node *a, int64_t lo, int64_t hi)
{
    struct node *n = binary(BinaryOp::Max, a, number(a->type, lo));

    n = binary(BinaryOp::Min, n, number(a->type, hi));
    n->most = 8;

    return n;
}

/* Return A, or something with fewer digits if floats could round soon.  */
static struct node *tame(struct node *a)
{
    double most = 0.25 / epsilon(a->type);

    return isreal(a->type) && a->most * 64 > most ? limit(a, -8, 8) : a;
}

/* Return the axis number I as an expression.  */
static struct node *axisnode(int i)
{
    struct node *n = newnode(AXIS, Index, axes[i].ten);

    n->axis = i;

    return n;
}

static int newaxis(int64_t size)
{
    axes[axiscount] = axis{kern.createAxis(size), size, 0, false};

    return axiscount++;
}

/* Return a position in a dimension of length SIZE.  */
static struct node *position(int64_t size, int depth)
{
    int i = scope[rnd() % (uint64_t)inscope];
    int64_t left = size - axes[i].size;
    struct node *n;

    if (depth > 0 && between(0, 9) == 0) {
        n = cast(expression(U8, depth - 1), Index);
        return binary(BinaryOp::Rem, n, number(Index, size));
    }
    if (left < 0)
        return number(Index, between(0, size - 1));

    n = axisnode(i);
    if (between(0, 5) == 0)
        return binary(BinaryOp::Sub, number(Index, size - 1), n);
    if (left && between(0, 1))
        return binary(BinaryOp::Add, n, number(Index, between(0, left)));

    return n;
}

/* Return an element of an argument with the type T, or a number if there is
   none.  */
static struct node *leaf(ElementType t, int depth)
{
    struct place *p = &places[rnd() % PLACES];
    struct node *n, *i, *j;

    if (between(0, 6) == 0)
        return number(t, between(-3, 7));
    if (between(0, 6) == 0 && !isreal(t))
        return cast(axisnode(scope[rnd() % (uint64_t)inscope]), t);

    for (int tries = 0; tries < PLACES && p->type != t; tries++)
        p = &places[(p - places + 1) % PLACES];

    i = position(p->shape[0], depth);
    j = position(p->shape[1], depth);
    n = newnode(LOAD, p->type, p->ten(i->ten, j->ten));
    n->in[0] = i;
    n->in[1] = j;
    n->place = p;
    n->data = inloop ? nullptr : p->now;

    if (p->type == t)
        return n;

    /* Floats become integers only if the types have them.  */
    if (isreal(p->type) && !isreal(t)) {
        unsigned digits = t.getWidth() - hassign(t);
        int64_t most = digits < 3 ? (1 << digits) - 1 : 7;

        n = limit(n, hassign(t) ? -most - 1 : 0, most);
    }

    return tame(cast(n, t));
}

/* Return A OP B for integers, for an OP that is not always defined.  */
static struct node *careful(BinaryOp op, struct node *a, int depth)
{
    ElementType t = a->type;
    struct node *b;

    if (op == BinaryOp::Shl || op == BinaryOp::Shr) {
        int64_t most = t.getWidth() - 1;

        /* Small numbers with a sign do not have all distances.  */
        return binary(op, a, number(t, between(0, most < 3 ? most : 3)));
    }

    if (t.getWidth() < 8)
        return binary(op, a, number(t, 1));

    b = binary(BinaryOp::And, expression(t, depth - 1), number(t, 7));

    return binary(op, a, binary(BinaryOp::Or, b, number(t, 1)));
}

static struct node *mkbinary(ElementType t, int depth)
{
    static const BinaryOp all[] = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Min, BinaryOp::Max,
                                      BinaryOp::And, BinaryOp::Or,  BinaryOp::Xor, BinaryOp::Shl, BinaryOp::Shr,
                                      BinaryOp::Div, BinaryOp::Rem};
    BinaryOp op = all[rnd() % (isreal(t) ? 5 : std::size(all))];
    struct node *a = expression(t, depth - 1);

    if (t == Bool && between(0, 1)) {
        a = expression(anytype(), depth - 1);
        op = BinaryOp(between(int(BinaryOp::Eq), int(BinaryOp::Le)));
        return binary(op, a, expression(a->type, depth - 1));
    }

    if (op == BinaryOp::Shl || op == BinaryOp::Shr || op == BinaryOp::Div || op == BinaryOp::Rem)
        return careful(op, a, depth);

    return tame(binary(op, a, expression(t, depth - 1)));
}

static struct node *mkunary(ElementType t, int depth)
{
    static const UnaryOp ints[] = {UnaryOp::Neg, UnaryOp::Not, UnaryOp::Abs, UnaryOp::PopCount};
    static const UnaryOp reals[] = {UnaryOp::Neg, UnaryOp::Abs, UnaryOp::Floor, UnaryOp::Round};
    UnaryOp op = (isreal(t) ? reals : ints)[rnd() % 4];
    struct node *a = expression(t, depth - 1), *n;

    n = newnode(UNARY, t, unary(op, a->ten));
    n->op = int(op);
    n->in[0] = a;
    n->most = a->most;

    return n;
}

static struct node *mkselect(ElementType t, int depth)
{
    struct node *c = expression(Bool, depth - 1);
    struct node *a = expression(t, depth - 1), *b = expression(t, depth - 1);
    struct node *n = newnode(SELECT, t, select(c->ten, a->ten, b->ten));

    n->in[0] = c;
    n->in[1] = a;
    n->in[2] = b;
    n->most = fmax(a->most, b->most);

    return n;
}

/* Another type and back to T, or the same bits with and without a sign.  */
static struct node *mkcast(ElementType t, int depth)
{
    ElementType from = anytype();
    struct node *a, *n;

    if (!isreal(t) && between(0, 2) == 0) {
        from =
            (t.getKind() == ElementType::Signed ? getUnsigned(t.getWidth()) : getSigned(t.getWidth()));
        a = expression(t, depth - 1);
        a = cast(a, from);
        n = newnode(BITS, t, bitCast(a->ten, t));
        n->in[0] = a;
        return n;
    }

    while (isreal(from) && !isreal(t))
        from = anytype();

    return tame(cast(expression(from, depth - 1), t));
}

static struct node *mkreduce(ElementType t, int depth)
{
    static const BinaryOp ops[] = {BinaryOp::Add, BinaryOp::Min, BinaryOp::Max, BinaryOp::Xor,
                                      BinaryOp::Mul, BinaryOp::And, BinaryOp::Or};
    BinaryOp op = ops[rnd() % (isreal(t) ? 3 : std::size(ops))];
    int64_t size = between(0, 2) ? mysizes[rnd() % 3] : between(1, 9);
    int64_t before = runs;
    struct node *a, *n;

    if (runs * size > MOSTRUNS || inscope == int(std::size(scope)))
        return leaf(t, depth);

    runs *= size;
    scope[inscope++] = newaxis(size);
    a = expression(t, depth - 1);
    runs = before;

    n = newnode(REDUCE, t, reduce(op, a->ten, {axes[scope[--inscope]].ten}));
    n->op = int(op);
    n->in[0] = a;
    n->axes[0] = scope[inscope];
    n->most = op == BinaryOp::Add ? a->most * (double)size : a->most;

    return tame(n);
}

/* Return the element of P at the axes I and J, or at J and I.  */
static struct node *element(const struct place *p, int i, int j, bool turn)
{
    struct node *a = axisnode(turn ? j : i), *b = axisnode(turn ? i : j);
    struct node *n = newnode(LOAD, p->type, p->ten(a->ten, b->ten));

    n->in[0] = a;
    n->in[1] = b;
    n->place = p;
    n->data = inloop ? nullptr : p->now;

    return n;
}

/* Return an argument whose shape is that of the axes I and J, turned or not.
   Return nullptr if there is none.  */
static const struct place *findplace(int i, int j, bool turn)
{
    int64_t m = axes[turn ? j : i].size, n = axes[turn ? i : j].size;

    for (uint64_t e = rnd() % PLACES, left = PLACES; left; left--, e++) {
        const struct place *p = &places[e % PLACES];

        if (p->shape[0] == m && p->shape[1] == n)
            return p;
    }

    return nullptr;
}

/* An element of a matrix product, with random layouts of the operands.  */
static struct node *mkproduct(ElementType t, int depth)
{
    int64_t size = mysizes[rnd() % 3];
    bool turna = rnd() & 1, turnb = rnd() & 1;
    int i = scope[inscope - 2 < 0 ? 0 : inscope - 2], j = scope[inscope - 1];

    if (inscope < 2 || axes[i].isloop || axes[j].isloop ||
        runs * size > MOSTRUNS)
        return leaf(t, depth);

    int l = newaxis(size);
    const struct place *p = findplace(i, l, turna), *q = findplace(l, j, turnb);

    if (!p || !q || (!isreal(t) && (isreal(p->type) || isreal(q->type))))
        return leaf(t, depth);

    struct node *a = tame(cast(element(p, i, l, turna), t));
    struct node *b = tame(cast(element(q, l, j, turnb), t)), *n;

    a = tame(binary(BinaryOp::Mul, a, b));
    n = newnode(REDUCE, t, reduce(BinaryOp::Add, a->ten, {axes[l].ten}));
    n->op = int(BinaryOp::Add);
    n->in[0] = a;
    n->axes[0] = l;
    n->most = a->most * (double)size;

    return tame(n);
}

/* An element of a tensor that is computed over two other axes.  */
static struct node *mkview(ElementType t, int depth)
{
    int old[std::size(scope)], count = inscope, pair[2];
    int64_t shape[2], before = runs;
    struct node *a, *n;
    Tensor whole;

    for (int i = 0; i < 2; i++)
        shape[i] = between(0, 1) ? mysizes[rnd() % 3] : between(1, 20);

    memcpy(old, scope, sizeof scope);
    for (int i = 0; i < 2; i++)
        pair[i] = scope[i] = newaxis(shape[i]);
    inscope = 2;
    runs = shape[0] * shape[1];
    a = expression(t, depth - 1);
    runs = before;
    memcpy(scope, old, sizeof scope);
    inscope = count;

    whole = bind(a->ten, {axes[pair[0]].ten, axes[pair[1]].ten});
    struct node *i = position(shape[0], 0), *j = position(shape[1], 0);

    n = newnode(VIEW, t, whole(i->ten, j->ten));
    n->in[0] = a;
    n->in[1] = i;
    n->in[2] = j;
    memcpy(n->axes, pair, sizeof pair);
    n->most = a->most;

    return n;
}

/* Return whether all axes of N are in the scope.  */
static bool isvisible(const struct node *n)
{
    if (n->form == AXIS) {
        for (int i = 0; i < inscope; i++) {
            if (scope[i] == n->axis)
                return true;
        }
        return false;
    }

    /* Parts with axes of their own are not used again.  */
    if (n->form == REDUCE || n->form == VIEW)
        return false;
    for (int i = 0; i < 3; i++) {
        if (n->in[i] && !isvisible(n->in[i]))
            return false;
    }

    return true;
}

/* Return a random expression of type T.  */
static struct node *expression(ElementType t, int depth)
{
    if (depth <= 0 || nodecount > MOSTNODES / 2)
        return leaf(t, 0);

    /* The compiler sees shared parts, and values from before a store.  */
    if (between(0, 5) == 0 && nodecount > first) {
        for (int tries = 0; tries < 10; tries++) {
            struct node *n = &nodes[between(first, nodecount - 1)];

            if (n->type == t && isvisible(n))
                return n;
        }
    }

    switch (between(0, 12)) {
    case 0:
        return leaf(t, depth);
    case 1:
    case 2:
        return mkunary(t, depth);
    case 3:
        return mkselect(t, depth);
    case 4:
    case 5:
        return mkcast(t, depth);
    case 6:
        return mkreduce(t, depth);
    case 7:
        return mkview(t, depth);
    case 8:
        return mkproduct(t, depth);
    default:
        return mkbinary(t, depth);
    }
}

/* Statements.  */

struct statement {
    struct place *place;
    const struct node *value;
    struct where to;
    int pair[2];

    /* The operation of yo_update, or -1 for yo_store.  */
    int op;
};

/* Add a store of a random expression into a random part of an argument.  */
static struct statement mkstore(int depth)
{
    struct place *p = &places[rnd() % PLACES];
    statement s = statement();
    s.place = p;
    s.op = -1;
    bool isupdate = between(0, 5) == 0, ispart = between(0, 2) == 0;
    Tensor at;

    runs = 1;
    for (int d = 0; d < 2; d++) {
        int64_t size = p->shape[d];

        if (ispart || isupdate)
            size = between(1, size);
        scope[inscope++] = s.pair[d] = newaxis(size);
        runs *= size;
    }

    s.value = expression(p->type, depth);
    for (int d = 0; d < 2; d++) {
        int64_t shift = between(0, p->shape[d] - axes[s.pair[d]].size);
        struct node *n = axisnode(s.pair[d]);

        if (isupdate && between(0, 1))
            n = binary(BinaryOp::Div, n, number(Index, between(1, 4)));
        s.to.at[d] = shift ? binary(BinaryOp::Add, n, number(Index, shift)) : n;
    }

    at = p->ten(s.to.at[0]->ten, s.to.at[1]->ten);
    if (isupdate) {
        static const BinaryOp updates[] = {BinaryOp::Add, BinaryOp::Min,
                                             BinaryOp::Max};

        s.op = int(updates[rnd() % 3]);
        update((BinaryOp)s.op, at, s.value->ten);
    } else {
        store(at, s.value->ten);
    }
    inscope -= 2;

    return s;
}

/* Do S in the interpreter.  All of it sees the elements from before.  */
static void execute(const struct statement *s)
{
    struct place *p = s->place;
    size_t size = bytes(p->type, p->shape[0] * p->shape[1]);
    void *next = mem(size);
    struct axis *i = &axes[s->pair[0]], *j = &axes[s->pair[1]];

    memcpy(next, p->now, size);
    for (int64_t e = 0; e < i->size * j->size; e++) {
        i->now = e / j->size;
        j->now = e % j->size;
        stamp++;

        num v = eval(s->value);
        int64_t at = (int64_t)eval(s->to.at[0]).i * p->shape[1] +
                     (int64_t)eval(s->to.at[1]).i;

        if (s->op >= 0)
            v = refbin((BinaryOp)s->op, p->type, load(next, p->type, at), v);
        save(next, p->type, at, v);
    }
    p->now = next;
}

/* Begin a new kernel with random arguments.  */
static void begin(Buffer b[PLACES])
{
    nodecount = axiscount = inscope = first = 0;
    inloop = false;
    stamp = 1;
    kern = ctx->createKernel();

    for (int i = 0; i < 3; i++) {
        mytypes[i] = types[rnd() % std::size(types)];
        mysizes[i] = sizes[rnd() % std::size(sizes)];
    }

    for (int i = 0; i < PLACES; i++) {
        struct place *p = &places[i];

        p->type = anytype();
        for (int d = 0; d < 2; d++)
            p->shape[d] = mysizes[rnd() % 3];
        p->ten = kern.addArgument(p->type, p->shape);
        p->now = some(p->type, p->shape[0] * p->shape[1]);
        b[i] = mkbuf(p->type, p->shape, p->now);
    }
}

/* Add a loop with stores, and do it in the interpreter.  */
static void mkloop(int depth)
{
    struct statement body[3];
    int count = (int)between(1, 3), number = axiscount++;
    int64_t times = between(1, 5);
    struct axis *iteration = &axes[number];

    *iteration = axis{kern.beginLoop(times), times, 0, true};
    inloop = true;
    scope[inscope++] = number;

    for (int i = 0; i < count; i++) {
        first = nodecount;
        body[i] = mkstore(depth);
    }

    kern.endLoop();
    inscope--;
    inloop = false;
    first = nodecount;

    for (int64_t n = 0; n < times; n++) {
        iteration->now = n;
        for (int i = 0; i < count; i++)
            execute(&body[i]);
    }
}

/* Floats grow in a loop and by updates, so make them small again.  */
static void calm(void)
{
    for (int i = 0; i < PLACES; i++) {
        struct place *p = &places[i];
        int64_t n = p->shape[0] * p->shape[1];
        void *next = mem(bytes(p->type, n));

        if (!isreal(p->type))
            continue;

        store(p->ten, min(max(p->ten, p->ten.getInt(-8)), p->ten.getInt(8)));
        for (int64_t e = 0; e < n; e++) {
            num v = load(p->now, p->type, e);

            v.f = v.f < -8 ? -8 : v.f > 8 ? 8 : v.f;
            save(next, p->type, e, v);
        }
        p->now = next;
    }
}

/* Build the program SEED, run it in both ways, and compare.  */
static void program(void)
{
    const char *want = getenv("FUZZ_DEPTH");
    int before = failures, depth;
    Buffer b[PLACES];

    state = seed * 1000003;
    begin(b);
    depth = (int)between(1, 5);
    depth = want ? atoi(want) : depth;

    for (int64_t left = between(1, 3); left; left--) {
        if (between(0, 3) == 0) {
            mkloop(depth > 3 ? 3 : depth);
        } else {
            struct statement s = mkstore(depth);

            execute(&s);
        }
        calm();
    }

    if (run(__FILE__, __LINE__, kern, b)) {
        for (int i = 0; i < PLACES; i++) {
            const struct place *p = &places[i];
            int64_t n = p->shape[0] * p->shape[1];

            if (!NEAR(b[i], p->type, n, p->now, isreal(p->type) ? 1e-300 : 0))
                printf("  argument %d of type 0x%x\n", i, p->type.getRaw());
        }
    }

    for (int i = 0; i < PLACES; i++)
        b[i].release();
    if (failures > before)
        printf("  FUZZ_SEED=%llu\n", (unsigned long long)seed);
}

/* Say which program crashed.  */
static void crash(int number)
{
    char text[64];
    int size = snprintf(text, sizeof text, "crash of FUZZ_SEED=%llu\n",
                        (unsigned long long)seed);

    if (write(STDOUT_FILENO, text, (size_t)size) == size)
        signal(number, SIG_DFL);
    signal(number, SIG_DFL);
    raise(number);
}

/* Run part I of 16 of the programs.  */
static void part(int i)
{
    const char *count = getenv("FUZZ_COUNT"), *one = getenv("FUZZ_SEED");
    const char *begins = getenv("FUZZ_FIRST");
    uint64_t start = begins ? strtoull(begins, nullptr, 10) / 16 * 16 : 0;
    uint64_t end = start + (count ? strtoull(count, nullptr, 10) : 160);

    signal(SIGSEGV, crash);
    signal(SIGABRT, crash);
    signal(SIGFPE, crash);
    signal(SIGALRM, crash);

    if (one) {
        seed = strtoull(one, nullptr, 10);
        if (seed % 16 == (uint64_t)i)
            program();
        return;
    }

    for (seed = start + (uint64_t)i; seed < end; seed += 16) {
        program();
        while (blockcount)
            free(blocks[--blockcount]);
    }
}

#define PART(n)                                                                \
    static void part##n(void)                                                  \
    {                                                                          \
        part(n);                                                               \
    }

PART(0) PART(1) PART(2) PART(3) PART(4) PART(5) PART(6) PART(7)
PART(8) PART(9) PART(10) PART(11) PART(12) PART(13) PART(14) PART(15)

MAIN(TEST(part0), TEST(part1), TEST(part2), TEST(part3), TEST(part4),
     TEST(part5), TEST(part6), TEST(part7), TEST(part8), TEST(part9),
     TEST(part10), TEST(part11), TEST(part12), TEST(part13), TEST(part14),
     TEST(part15))
