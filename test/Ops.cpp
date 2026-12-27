/* Operations on elements of all types, against references in C.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* The elements of an operand: all pairs of edge values, and random ones.  An
   odd number, so that vectors do not fit.  */
#define EDGES 16
#define N (EDGES * EDGES + 35)

/* The most arguments of a kernel here.  */
#define MOST 64

static const ElementType types[] = {
    Bool, I8,  I16,  I32,  I64,  U8,   U16,
    U32,  U64, F16,  BF16, F32,  F64,  getUnsigned(4),
    getSigned(3), getUnsigned(17), getSigned(33)};

/* The operands: any numbers, a divisor for A, and a distance for shifts.  */
struct operands {
    void *a, *b, *divisor, *distance;
};

static const struct entry {
    const char *name;
    int unary, binary;
    bool forint, forreal;

    /* The tolerance as a multiple of the distance from 1 to the next float, or
       0.  With ISULP, it is the distance at the result instead.  */
    double tol;
    bool isulp;
} entries[] = {
    {"neg", int(UnaryOp::Neg), -1, true, true, 0, false},
    {"not", int(UnaryOp::Not), -1, true, false, 0, false},
    {"abs", int(UnaryOp::Abs), -1, true, true, 0, false},
    {"popcnt", int(UnaryOp::PopCount), -1, true, false, 0, false},
    {"sqrt", int(UnaryOp::Sqrt), -1, false, true, 0, false},
    {"exp", int(UnaryOp::Exp), -1, false, true, 5, true},
    {"log", int(UnaryOp::Log), -1, false, true, 4, false},
    {"sin", int(UnaryOp::Sin), -1, false, true, 4, false},
    {"cos", int(UnaryOp::Cos), -1, false, true, 4, false},
    {"tanh", int(UnaryOp::Tanh), -1, false, true, 5, true},
    {"floor", int(UnaryOp::Floor), -1, false, true, 0, false},
    {"ceil", int(UnaryOp::Ceil), -1, false, true, 0, false},
    {"round", int(UnaryOp::Round), -1, false, true, 0, false},
    {"trunc", int(UnaryOp::Trunc), -1, false, true, 0, false},
    {"rsqrt", int(UnaryOp::Rsqrt), -1, false, true, 4, true},
    {"cbrt", int(UnaryOp::Cbrt), -1, false, true, 4, true},
    {"exp2", int(UnaryOp::Exp2), -1, false, true, 4, true},
    {"expm1", int(UnaryOp::Expm1), -1, false, true, 5, true},
    {"log2", int(UnaryOp::Log2), -1, false, true, 4, false},
    {"log10", int(UnaryOp::Log10), -1, false, true, 4, false},
    {"log1p", int(UnaryOp::Log1p), -1, false, true, 4, false},
    {"tan", int(UnaryOp::Tan), -1, false, true, 4, false},
    {"asin", int(UnaryOp::Asin), -1, false, true, 5, false},
    {"acos", int(UnaryOp::Acos), -1, false, true, 5, false},
    {"atan", int(UnaryOp::Atan), -1, false, true, 4, false},
    {"sinh", int(UnaryOp::Sinh), -1, false, true, 5, true},
    {"cosh", int(UnaryOp::Cosh), -1, false, true, 5, true},
    {"asinh", int(UnaryOp::Asinh), -1, false, true, 4, false},
    {"acosh", int(UnaryOp::Acosh), -1, false, true, 4, false},
    {"atanh", int(UnaryOp::Atanh), -1, false, true, 4, false},
    {"erf", int(UnaryOp::Erf), -1, false, true, 5, false},
    {"erfc", int(UnaryOp::Erfc), -1, false, true, 5, false},
    {"clz", int(UnaryOp::Clz), -1, true, false, 0, false},
    {"ctz", int(UnaryOp::Ctz), -1, true, false, 0, false},
    {"isnan", int(UnaryOp::IsNaN), -1, false, true, 0, false},
    {"isinf", int(UnaryOp::IsInf), -1, false, true, 0, false},
    {"isfinite", int(UnaryOp::IsFinite), -1, false, true, 0, false},
    {"mulhi", -1, int(BinaryOp::MulHi), true, false, 0, false},
    {"pow", -1, int(BinaryOp::Pow), false, true, 5, true},
    {"atan2", -1, int(BinaryOp::Atan2), false, true, 5, false},
    {"copysign", -1, int(BinaryOp::CopySign), false, true, 0, false},
    {"add", -1, int(BinaryOp::Add), true, true, 0, false},
    {"mul", -1, int(BinaryOp::Mul), true, true, 0, false},
    {"min", -1, int(BinaryOp::Min), true, true, 0, false},
    {"max", -1, int(BinaryOp::Max), true, true, 0, false},
    {"and", -1, int(BinaryOp::And), true, false, 0, false},
    {"or", -1, int(BinaryOp::Or), true, false, 0, false},
    {"xor", -1, int(BinaryOp::Xor), true, false, 0, false},
    {"sub", -1, int(BinaryOp::Sub), true, true, 0, false},
    {"div", -1, int(BinaryOp::Div), true, true, 0, false},
    {"rem", -1, int(BinaryOp::Rem), true, true, 0, false},
    {"shl", -1, int(BinaryOp::Shl), true, false, 0, false},
    {"shr", -1, int(BinaryOp::Shr), true, false, 0, false},
    {"eq", -1, int(BinaryOp::Eq), true, true, 0, false},
    {"ne", -1, int(BinaryOp::Ne), true, true, 0, false},
    {"lt", -1, int(BinaryOp::Lt), true, true, 0, false},
    {"le", -1, int(BinaryOp::Le), true, true, 0, false}};

/* Return the type of the results of E on numbers of type T.  */
static ElementType resultof(const struct entry *e, ElementType t)
{
    return e->binary >= int(BinaryOp::Eq) || e->unary >= int(UnaryOp::IsNaN) ? Bool : t;
}

/* Return number I of the values of T that are likely to go wrong.  */
static num edge(ElementType t, int64_t i)
{
    static const double reals[EDGES] = {
        0, -0.0, 1, -1, 0.5, 1.5, 2.5, -2.5, INFINITY, -INFINITY, NAN,
        0x1p-24, 3.75, -1e-3, 100, 65504};
    static const int64_t ints[EDGES - 4] = {0, 1, 2, -1, 3, 7, -3, 5, -7, 10,
                                            85, 113};
    uint64_t top = (uint64_t)1 << (t.getWidth() - 1);
    uint64_t ends[4] = {top, top - 1, top + 1, top - 2};

    if (isreal(t))
        return num{0, fit(t, reals[i])};

    return num{wrap(t, i < 4 ? ends[i] : (uint64_t)ints[i - 4]), 0};
}

/* Return any number of type T.  Floats are not too large for functions.  */
static num any(ElementType t)
{
    long double x = (long double)between(-1000000, 1000000) / (1 << 16);

    return num{wrap(t, rnd()), fit(t, x)};
}

static struct operands mkoperands(ElementType t)
{
    size_t size = bytes(t, N);
    struct operands o = {mem(size), mem(size), mem(size), mem(size)};
    uint64_t least = wrap(t, (uint64_t)1 << (t.getWidth() - 1));

    for (int64_t i = 0; i < N; i++) {
        bool isedge = i < EDGES * EDGES;
        num a = isedge ? edge(t, i / EDGES) : any(t);
        num b = isedge ? edge(t, i % EDGES) : any(t);
        num d = b, s = {wrap(t, rnd() % t.getWidth()), 0};

        /* These divisions are mistakes of the program.  */
        if (!isreal(t) && (!d.i || (hassign(t) && ~d.i == 0 && a.i == least)))
            d.i = 1;
        if (hassign(t) && (int64_t)s.i < 0)
            s.i = 0;

        save(o.a, t, i, a);
        save(o.b, t, i, b);
        save(o.divisor, t, i, isreal(t) ? b : d);
        save(o.distance, t, i, s);
    }

    return o;
}

/* Return the second operand of E.  */
static int second(const struct entry *e)
{
    if (e->binary == int(BinaryOp::Div) || e->binary == int(BinaryOp::Rem))
        return 2;
    if (e->binary == int(BinaryOp::Shl) || e->binary == int(BinaryOp::Shr))
        return 3;

    return 1;
}

/* Check that the floats in B differ by at most E->tol from WANT, in units of
   the last digit.  */
static void checkulps(const struct entry *e, ElementType t, Buffer b,
                      int64_t n, const void *want)
{
    void *have = mem(bytes(t, n));
    long double worst = 0;
    bool good = CHECK(b.read(have));

    for (int64_t i = 0; i < n; i++) {
        num x = load(have, t, i), y = load(want, t, i);

        if (same(t, x, y, 1e-300))
            continue;
        if (!isfinite(x.f) || !isfinite(y.f))
            good = false;
        else
            worst = fmaxl(worst, fabsl(x.f - y.f) / ulp(t, y.f));
    }

    if (!CHECK(good && worst <= e->tol))
        printf("  %s of type 0x%x, with an error of %.2Lf ulp\n", e->name, t.getRaw(),
               worst);
}

static void checkentry(const struct entry *e, ElementType t, Buffer b,
                       const struct operands *o)
{
    const void *const from[] = {o->a, o->b, o->divisor, o->distance};
    ElementType to = resultof(e, t);
    void *want = mem(bytes(to, N));

    /* The interface does not order the two zeros.  */
    bool zeros = e->binary == int(BinaryOp::Min) || e->binary == int(BinaryOp::Max);
    double tol = zeros ? 1e-300 : e->tol * epsilon(t);

    for (int64_t i = 0; i < N; i++) {
        num x = load(o->a, t, i), y = load(from[second(e)], t, i);

        save(want, to, i,
             e->unary >= 0 ? refun((UnaryOp)e->unary, t, x)
                           : refbin((BinaryOp)e->binary, t, x, y));
    }

    if (e->isulp)
        checkulps(e, t, b, N, want);
    else if (!NEAR(b, to, N, want, isreal(to) ? tol : 0))
        printf("  %s of type 0x%x\n", e->name, t.getRaw());
}

/* Run the N entries LIST at once.  Return whether that was possible.  */
static bool runlist(ElementType t, const struct entry *const *list, int n,
                    const Buffer *in, const struct operands *o)
{
    Kernel k = ctx->createKernel();
    Tensor args[4], outs[MOST];
    Buffer b[MOST];
    bool good;

    for (int i = 0; i < 4; i++) {
        args[i] = k.addArgument(t, {N});
        b[i] = in[i];
    }

    for (int i = 0; i < n; i++) {
        ElementType to = resultof(list[i], t);

        outs[i] = k.addArgument(to, {N});
        b[4 + i] = mkbuf(to, {N}, nullptr);
    }

    for (int i = 0; i < n; i++) {
        const struct entry *e = list[i];

        store(outs[i], e->unary >= 0
                              ? unary((UnaryOp)e->unary, args[0])
                              : binary((BinaryOp)e->binary, args[0], args[second(e)]));
    }

    good = k.launch({b, size_t(4 + n)});
    if (!good && n == 1 && isgpu() && t == F64 && list[0]->tol > 0 &&
        strstr(getLastError(), "cannot compute this function")) {
        skip(list[0]->name);
    } else if (!good && n == 1) {
        printf("%s of type 0x%x: %s\n", list[0]->name, t.getRaw(), getLastError());
        failures++;
    }

    for (int i = 0; i < n; i++) {
        if (good)
            checkentry(list[i], t, b[4 + i], o);
        b[4 + i].release();
    }

    return good;
}

static void alloftype(ElementType t)
{
    struct operands o = mkoperands(t);
    Buffer in[] = {
        mkbuf(t, {N}, o.a), mkbuf(t, {N}, o.b),
        mkbuf(t, {N}, o.divisor), mkbuf(t, {N}, o.distance)};
    const struct entry *list[std::size(entries)];
    int n = 0;

    for (size_t i = 0; i < std::size(entries); i++) {
        if (isreal(t) ? entries[i].forreal : entries[i].forint)
            list[n++] = &entries[i];
    }

    /* One kernel is faster, but only single operations tell what is wrong.  */
    if (runlist(t, list, n, in, &o))
        return;
    for (int i = 0; i < n; i++)
        runlist(t, &list[i], 1, in, &o);
}

static void ints(void)
{
    for (size_t i = 0; i < 9; i++)
        alloftype(types[i]);
}

static void odd(void)
{
    for (size_t i = 13; i < std::size(types); i++)
        alloftype(types[i]);
}

static void f16(void)
{
    alloftype(F16);
}

static void bf16(void)
{
    alloftype(BF16);
}

static void f32(void)
{
    alloftype(F32);
}

static void f64(void)
{
    alloftype(F64);
}

/* Functions of many numbers from -LIMIT to LIMIT, also of very small ones.  */
static void sweep(const struct entry *e, float limit)
{
    enum { M = 100003 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F32, {M});
    float *a = mem(4 * M), *want = mem(4 * M);
    Buffer b;

    for (int i = 0; i < M; i++) {
        a[i] = limit * (float)(i - M / 2) / (M / 2);
        if (i % 5 == 0)
            a[i] = ldexpf(a[i], -(int)(rnd() % 40));
        want[i] = (float)refun((UnaryOp)e->unary, F32,
                               num{0, a[i]}).f;
    }

    b = mkbuf(F32, {M}, a);
    store(x, unary((UnaryOp)e->unary, x));
    if (RUN(k, b))
        checkulps(e, F32, b, M, want);
}

static void sweeps(void)
{
    for (size_t i = 0; i < std::size(entries); i++) {
        if (entries[i].unary == int(UnaryOp::Exp) || entries[i].unary == int(UnaryOp::Tanh))
            sweep(&entries[i], entries[i].unary == int(UnaryOp::Exp) ? 110 : 12);
    }
}

/* Convert the type FROM to all others in one kernel.  */
static void castfrom(ElementType from)
{
    Kernel k = ctx->createKernel();
    void *a = mkoperands(from).a;
    Tensor x = k.addArgument(from, {N}), y[std::size(types)];
    Buffer b[1 + std::size(types)] = {mkbuf(from, {N}, a)};

    for (size_t i = 0; i < std::size(types); i++) {
        y[i] = k.addArgument(types[i], {N});
        b[i + 1] = mkbuf(types[i], {N}, nullptr);
    }
    for (size_t i = 0; i < std::size(types); i++)
        store(y[i], cast(x, types[i]));

    if (!k.launch({b, size_t(1 + std::size(types))})) {
        printf("casts from 0x%x: %s\n", from.getRaw(), getLastError());
        failures++;
        return;
    }

    for (size_t i = 0; i < std::size(types); i++) {
        ElementType to = types[i];
        void *have = mem(bytes(to, N)), *want = mem(bytes(to, N));

        CHECK(b[i + 1].read(have));
        for (int64_t j = 0; j < N; j++) {
            num v = load(a, from, j);

            /* Not every integer type has each float.  */
            if (isreal(from) && !isreal(to) && !hasreal(to, v.f))
                save(have, to, j, num{0, 0});
            else
                save(want, to, j, refcast(from, to, v));
        }

        if (!compare(__FILE__, __LINE__, to, N, have, want, 0))
            printf("  cast from 0x%x to 0x%x\n", from.getRaw(), to.getRaw());
    }
}

static void casts(void)
{
    for (size_t i = 0; i < std::size(types); i++)
        castfrom(types[i]);
}

/* A conversion in the middle may lose digits, and this has to stay.  */
static void chains(void)
{
    static const ElementType way[][3] = {
        {I32, I8, I32},  {U8, I8, I32},
        {I8, U8, I32},   {I8, I32, U64},
        {I8, U16, F32},  {F64, F32, F64},
        {I64, F32, F64}, {I16, Bool, I16},
        {U32, I32, F64}, {F32, BF16, F16}};

    for (size_t i = 0; i < std::size(way); i++) {
        ElementType from = way[i][0], by = way[i][1], to = way[i][2];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(from, {N});
        Tensor y = k.addArgument(to, {N});
        void *a = mkoperands(from).a, *want = mem(bytes(to, N));
        Buffer b = mkbuf(to, {N}, nullptr);

        store(y, cast(cast(x, by), to));
        for (int64_t j = 0; j < N; j++)
            save(want, to, j,
                 refcast(by, to, refcast(from, by, load(a, from, j))));

        if (!RUN(k, mkbuf(from, {N}, a), b) ||
            !EXPECT(b, to, N, want))
            printf("  cast from 0x%x by 0x%x to 0x%x\n", from.getRaw(), by.getRaw(), to.getRaw());
    }
}

/* The same bits in another type, there and back.  */
static void bits(void)
{
    static const ElementType pair[][2] = {
        {F32, U32},  {I32, F32},  {F64, I64},
        {F16, U16},  {BF16, F16}, {I8, U8},
        {getUnsigned(4), getSigned(4)}};

    for (size_t i = 0; i < std::size(pair); i++) {
        ElementType from = pair[i][0], to = pair[i][1];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(from, {N});
        Tensor y = k.addArgument(to, {N});
        Tensor z = k.addArgument(from, {N});
        void *a = mkoperands(from).a;
        Buffer b[] = {mkbuf(from, {N}, a),
                       mkbuf(to, {N}, nullptr),
                       mkbuf(from, {N}, nullptr)};

        store(y, bitCast(x, to));
        store(z, bitCast(bitCast(x, to), from));

        if (!RUN(k, b[0], b[1], b[2]) || !EXPECT(b[1], to, N, a) ||
            !EXPECT(b[2], from, N, a))
            printf("  bits of 0x%x as 0x%x\n", from.getRaw(), to.getRaw());
    }
}

/* yo_select with tensors, and with scalars in each place.  */
static void selects(void)
{
    for (size_t i = 0; i < std::size(types); i++) {
        ElementType t = types[i];
        Kernel k = ctx->createKernel();
        Tensor c = k.addArgument(Bool, {N});
        Tensor x = k.addArgument(t, {N}), y = k.addArgument(t, {N});
        Tensor z = k.addArgument(t, {N}), w = k.addArgument(t, {N});
        void *cond = some(Bool, N), *a = some(t, N), *b = some(t, N);
        void *first = mem(bytes(t, N)), *last = mem(bytes(t, N));
        Buffer out[] = {mkbuf(t, {N}, nullptr),
                         mkbuf(t, {N}, nullptr)};

        store(z, select(c, x, y));
        store(w, select(c, x.getInt(1), y));

        for (int64_t j = 0; j < N; j++) {
            bool is = load(cond, Bool, j).i;

            save(first, t, j, load(is ? a : b, t, j));
            save(last, t, j,
                 is ? num{wrap(t, 1), 1} : load(b, t, j));
        }

        if (!RUN(k, mkbuf(Bool, {N}, cond),
                 mkbuf(t, {N}, a), mkbuf(t, {N}, b), out[0],
                 out[1]) ||
            !EXPECT(out[0], t, N, first) || !EXPECT(out[1], t, N, last))
            printf("  select of type 0x%x\n", t.getRaw());
    }
}

/* Constants as operands are simplified in other ways than memory.  */
static void constants(void)
{
    static const BinaryOp ops[] = {BinaryOp::Add, BinaryOp::Mul, BinaryOp::Sub, BinaryOp::Div, BinaryOp::Rem,
                                      BinaryOp::And, BinaryOp::Or,  BinaryOp::Min, BinaryOp::Lt};
    static const int64_t numbers[] = {0, 1, 2, 7, -1, -4};
    static const ElementType some3[] = {I32, U8, F32};

    for (size_t i = 0; i < std::size(some3) * std::size(ops) * std::size(numbers); i++) {
        ElementType t = some3[i % 3];
        BinaryOp op = ops[i / 3 % std::size(ops)];
        int64_t c = numbers[i / 3 / std::size(ops)];
        ElementType to = op == BinaryOp::Lt ? Bool : t;
        num y = {wrap(t, (uint64_t)c), (long double)c};

        if (isreal(t) ? op == BinaryOp::And || op == BinaryOp::Or
                      : c == 0 && (op == BinaryOp::Div || op == BinaryOp::Rem))
            continue;

        Kernel k = ctx->createKernel();
        Tensor a = k.addArgument(t, {37}),
               z = k.addArgument(to, {37});
        void *data = some(t, 37), *want = mem(bytes(to, 37));
        Buffer b = mkbuf(to, {37}, nullptr);

        store(z, binary(op, a, a.getInt(c)));
        for (int64_t j = 0; j < 37; j++)
            save(want, to, j, refbin(op, t, load(data, t, j), y));

        if (!RUN(k, mkbuf(t, {37}, data), b) ||
            !NEAR(b, to, 37, want, op == BinaryOp::Min && isreal(t) ? 1e-300 : 0))
            printf("  operation %d of type 0x%x with %lld\n", op, t.getRaw(),
                   (long long)c);
    }
}

/* Integers of up to 128 bits.  */
static void wide(void)
{
    static const BinaryOp ops[] = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div,
                                      BinaryOp::Rem, BinaryOp::Xor, BinaryOp::Max};
    enum { M = 19 };
    __int128 a[M], b[M], have[M];

    for (int i = 0; i < M; i++) {
        a[i] = (__int128)((unsigned __int128)rnd() << 64 | rnd());
        b[i] = (__int128)(int64_t)rnd() * (i % 2 ? 1 : 1 << 20) | 1;
    }

    for (size_t i = 0; i < std::size(ops); i++) {
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(getSigned(128), {M});
        Tensor y = k.addArgument(getSigned(128), {M});
        Tensor z = k.addArgument(getSigned(128), {M});
        Buffer c = mkbuf(getSigned(128), {M}, nullptr);
        bool good = true;

        store(z, binary(ops[i], x, y));
        if (!RUN(k, mkbuf(getSigned(128), {M}, a),
                 mkbuf(getSigned(128), {M}, b), c))
            continue;

        CHECK(c.read(have));
        for (int j = 0; j < M; j++) {
            unsigned __int128 p = (unsigned __int128)a[j];
            unsigned __int128 q = (unsigned __int128)b[j];
            __int128 want[] = {(__int128)(p + q), (__int128)(p - q),
                               (__int128)(p * q), a[j] / b[j], a[j] % b[j],
                               a[j] ^ b[j], a[j] > b[j] ? a[j] : b[j]};

            good &= have[j] == want[i];
        }

        if (!CHECK(good))
            printf("  operation %d with 128 bits\n", ops[i]);
    }
}

/* Large floats, where the device computes with them.  */
static void f80(void)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F80, {5});

    CHECK(sizeof(long double) == 16);
    store(x, add(x, x));
    if (!k.compile()) {
        CHECK(strstr(getLastError(), "no instructions"));
        skip("F80");
        return;
    }

    alloftype(F80);
}

/* Return a kernel that casts from T to TO.  */
static Kernel caster(ElementType t, ElementType to)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(t, {N}), y = k.addArgument(to, {N});

    store(y, cast(x, to));

    return k;
}

/* Every device moves the small floats, but only some convert them.  */
static void small(void)
{
    static const ElementType all[] = {
        F8E5M2,     F8E4M3,        F8E3M4,    F8E4M3FN,
        F8E5M2FNUZ, F8E4M3FNUZ,    F8E8M0FNU, F6E3M2FN,
        F6E2M3FN,   F8E4M3B11FNUZ, F4E2M1FN};

    for (size_t i = 0; i < std::size(all); i++) {
        ElementType t = all[i], u = getUnsigned(t.getWidth());
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {N}), y = k.addArgument(t, {N});
        Tensor z = k.addArgument(u, {N}), e = k.createAxis(N);
        Tensor c = k.createConstant(t, {N}, some(u, N));
        void *a = some(u, N), *both = mem(bytes(u, N)), *turned = mem(bytes(u, N));
        Buffer b = mkbuf(t, {N}, nullptr), d = mkbuf(u, {N}, nullptr);

        Tensor half = lt(e, e.getInt(N / 2));
        store(y(e), select(half, x(e), x.getInt(1)));
        store(z(e), bitNot(bitCast(x(e), u)));
        CHECK(c && c.getType() == t);

        if (!RUN(k, mkbuf(t, {N}, a), b, d))
            continue;
        CHECK(b.read(both));
        for (int64_t j = 0; j < N; j++) {
            save(turned, u, j, num{~load(a, u, j).i, 0});
            if (j < N / 2 && load(both, u, j).i != load(a, u, j).i)
                CHECK(!"an element changed");
        }
        EXPECT(d, u, N, turned);

        k = caster(t, F32);
        if (!k.compile())
            CHECK(strstr(getLastError(), "no instructions"));
        k = ctx->createKernel();
        x = k.addArgument(t, {N});
        store(x, add(x, x));
        CHECK(!k.compile() && strstr(getLastError(), "only casts"));
    }

    /* No device here computes with 128 bits.  */
    if (!caster(F128, F64).compile())
        CHECK(strstr(getLastError(), "no instructions"));
}

/* A product and a sum with a single rounding, and bounds.  */
static void joined(void)
{
    enum { M = 4099 };
    static const ElementType all[] = {F32, F64};

    for (size_t i = 0; i < std::size(all); i++) {
        ElementType t = all[i];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {M}), y = k.addArgument(t, {M});
        Tensor z = k.addArgument(t, {M}), w = k.addArgument(t, {M});
        void *a = mem(bytes(t, M)), *b = mem(bytes(t, M));
        void *p = mem(bytes(t, M)), *q = mem(bytes(t, M));
        Buffer c = mkbuf(t, {M}, nullptr), d = mkbuf(t, {M}, nullptr);

        store(z, fma(x, y, x.getFloat(-1)));
        store(w, clamp(x, x.getFloat(-2), x.getFloat(3)));

        for (int64_t j = 0; j < M; j++) {
            num u = any(t), v = any(t);
            long double exact = t == F64
                                    ? fma((double)u.f, (double)v.f, -1)
                                    : fmaf((float)u.f, (float)v.f, -1);

            save(a, t, j, u);
            save(b, t, j, v);
            save(p, t, j, num{0, exact});
            save(q, t, j, num{0, fminl(fmaxl(u.f, -2), 3)});
        }

        if (RUN(k, mkbuf(t, {M}, a), mkbuf(t, {M}, b), c, d)) {
            EXPECT(c, t, M, p);
            EXPECT(d, t, M, q);
        }
    }
}

MAIN(TEST(f80), TEST(small), TEST(joined), TEST(ints), TEST(odd), TEST(f16), TEST(bf16), TEST(f32), TEST(f64),
     TEST(sweeps), TEST(casts), TEST(chains), TEST(bits), TEST(selects),
     TEST(constants), TEST(wide))
