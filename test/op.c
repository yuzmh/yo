/* Operations on elements of all types, against references in C.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* The elements of an operand: all pairs of edge values, and random ones.  An
   odd number, so that vectors do not fit.  */
#define EDGES 16
#define N (EDGES * EDGES + 35)

/* The most arguments of a kernel here.  */
#define MOST 64

static const yo_dtype types[] = {
    YO_BOOL, YO_I8,  YO_I16,  YO_I32,  YO_I64,  YO_U8,   YO_U16,
    YO_U32,  YO_U64, YO_F16,  YO_BF16, YO_F32,  YO_F64,  YO_U(4),
    YO_I(3), YO_U(17), YO_I(33)};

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
    {"neg", YO_NEG, -1, true, true, 0, false},
    {"not", YO_NOT, -1, true, false, 0, false},
    {"abs", YO_ABS, -1, true, true, 0, false},
    {"popcnt", YO_POPCNT, -1, true, false, 0, false},
    {"sqrt", YO_SQRT, -1, false, true, 0, false},
    {"exp", YO_EXP, -1, false, true, 5, true},
    {"log", YO_LOG, -1, false, true, 4, false},
    {"sin", YO_SIN, -1, false, true, 4, false},
    {"cos", YO_COS, -1, false, true, 4, false},
    {"tanh", YO_TANH, -1, false, true, 5, true},
    {"floor", YO_FLOOR, -1, false, true, 0, false},
    {"ceil", YO_CEIL, -1, false, true, 0, false},
    {"round", YO_ROUND, -1, false, true, 0, false},
    {"trunc", YO_TRUNC, -1, false, true, 0, false},
    {"rsqrt", YO_RSQRT, -1, false, true, 4, true},
    {"cbrt", YO_CBRT, -1, false, true, 4, true},
    {"exp2", YO_EXP2, -1, false, true, 4, true},
    {"expm1", YO_EXPM1, -1, false, true, 5, true},
    {"log2", YO_LOG2, -1, false, true, 4, false},
    {"log10", YO_LOG10, -1, false, true, 4, false},
    {"log1p", YO_LOG1P, -1, false, true, 4, false},
    {"tan", YO_TAN, -1, false, true, 4, false},
    {"asin", YO_ASIN, -1, false, true, 5, false},
    {"acos", YO_ACOS, -1, false, true, 5, false},
    {"atan", YO_ATAN, -1, false, true, 4, false},
    {"sinh", YO_SINH, -1, false, true, 5, true},
    {"cosh", YO_COSH, -1, false, true, 5, true},
    {"asinh", YO_ASINH, -1, false, true, 4, false},
    {"acosh", YO_ACOSH, -1, false, true, 4, false},
    {"atanh", YO_ATANH, -1, false, true, 4, false},
    {"erf", YO_ERF, -1, false, true, 5, false},
    {"erfc", YO_ERFC, -1, false, true, 5, false},
    {"clz", YO_CLZ, -1, true, false, 0, false},
    {"ctz", YO_CTZ, -1, true, false, 0, false},
    {"isnan", YO_ISNAN, -1, false, true, 0, false},
    {"isinf", YO_ISINF, -1, false, true, 0, false},
    {"isfinite", YO_ISFINITE, -1, false, true, 0, false},
    {"mulhi", -1, YO_MULHI, true, false, 0, false},
    {"pow", -1, YO_POW, false, true, 5, true},
    {"atan2", -1, YO_ATAN2, false, true, 5, false},
    {"copysign", -1, YO_COPYSIGN, false, true, 0, false},
    {"add", -1, YO_ADD, true, true, 0, false},
    {"mul", -1, YO_MUL, true, true, 0, false},
    {"min", -1, YO_MIN, true, true, 0, false},
    {"max", -1, YO_MAX, true, true, 0, false},
    {"and", -1, YO_AND, true, false, 0, false},
    {"or", -1, YO_OR, true, false, 0, false},
    {"xor", -1, YO_XOR, true, false, 0, false},
    {"sub", -1, YO_SUB, true, true, 0, false},
    {"div", -1, YO_DIV, true, true, 0, false},
    {"rem", -1, YO_REM, true, true, 0, false},
    {"shl", -1, YO_SHL, true, false, 0, false},
    {"shr", -1, YO_SHR, true, false, 0, false},
    {"eq", -1, YO_EQ, true, true, 0, false},
    {"ne", -1, YO_NE, true, true, 0, false},
    {"lt", -1, YO_LT, true, true, 0, false},
    {"le", -1, YO_LE, true, true, 0, false}};

/* Return the type of the results of E on numbers of type T.  */
static yo_dtype resultof(const struct entry *e, yo_dtype t)
{
    return e->binary >= YO_EQ || e->unary >= YO_ISNAN ? YO_BOOL : t;
}

/* Return number I of the values of T that are likely to go wrong.  */
static num edge(yo_dtype t, int64_t i)
{
    static const double reals[EDGES] = {
        0, -0.0, 1, -1, 0.5, 1.5, 2.5, -2.5, INFINITY, -INFINITY, NAN,
        0x1p-24, 3.75, -1e-3, 100, 65504};
    static const int64_t ints[EDGES - 4] = {0, 1, 2, -1, 3, 7, -3, 5, -7, 10,
                                            85, 113};
    uint64_t top = (uint64_t)1 << (YO_BITSOF(t) - 1);
    uint64_t ends[4] = {top, top - 1, top + 1, top - 2};

    if (isreal(t))
        return (num){0, fit(t, reals[i])};

    return (num){wrap(t, i < 4 ? ends[i] : (uint64_t)ints[i - 4]), 0};
}

/* Return any number of type T.  Floats are not too large for functions.  */
static num any(yo_dtype t)
{
    long double x = (long double)between(-1000000, 1000000) / (1 << 16);

    return (num){wrap(t, rnd()), fit(t, x)};
}

static struct operands mkoperands(yo_dtype t)
{
    size_t size = bytes(t, N);
    struct operands o = {mem(size), mem(size), mem(size), mem(size)};
    uint64_t least = wrap(t, (uint64_t)1 << (YO_BITSOF(t) - 1));

    for (int64_t i = 0; i < N; i++) {
        bool isedge = i < EDGES * EDGES;
        num a = isedge ? edge(t, i / EDGES) : any(t);
        num b = isedge ? edge(t, i % EDGES) : any(t);
        num d = b, s = {wrap(t, rnd() % YO_BITSOF(t)), 0};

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
    if (e->binary == YO_DIV || e->binary == YO_REM)
        return 2;
    if (e->binary == YO_SHL || e->binary == YO_SHR)
        return 3;

    return 1;
}

/* Check that the floats in B differ by at most E->tol from WANT, in units of
   the last digit.  */
static void checkulps(const struct entry *e, yo_dtype t, yo_buf *b,
                      int64_t n, const void *want)
{
    void *have = mem(bytes(t, n));
    long double worst = 0;
    bool good = CHECK(!yo_read(b, have));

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
        printf("  %s of type 0x%x, with an error of %.2Lf ulp\n", e->name, t,
               worst);
}

static void checkentry(const struct entry *e, yo_dtype t, yo_buf *b,
                       const struct operands *o)
{
    const void *const from[] = {o->a, o->b, o->divisor, o->distance};
    yo_dtype to = resultof(e, t);
    void *want = mem(bytes(to, N));

    /* The interface does not order the two zeros.  */
    bool zeros = e->binary == YO_MIN || e->binary == YO_MAX;
    double tol = zeros ? 1e-300 : e->tol * epsilon(t);

    for (int64_t i = 0; i < N; i++) {
        num x = load(o->a, t, i), y = load(from[second(e)], t, i);

        save(want, to, i,
             e->unary >= 0 ? refun((enum yo_un)e->unary, t, x)
                           : refbin((enum yo_bin)e->binary, t, x, y));
    }

    if (e->isulp)
        checkulps(e, t, b, N, want);
    else if (!NEAR(b, to, N, want, isreal(to) ? tol : 0))
        printf("  %s of type 0x%x\n", e->name, t);
}

/* Run the N entries LIST at once.  Return whether that was possible.  */
static bool runlist(yo_dtype t, const struct entry *const *list, int n,
                    yo_buf *const *in, const struct operands *o)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *args[4], *outs[MOST];
    yo_buf *b[MOST];
    bool good;

    for (int i = 0; i < 4; i++) {
        args[i] = yo_arg(k, t, YO_SHAPE(N));
        b[i] = in[i];
    }

    for (int i = 0; i < n; i++) {
        yo_dtype to = resultof(list[i], t);

        outs[i] = yo_arg(k, to, YO_SHAPE(N));
        b[4 + i] = mkbuf(to, YO_SHAPE(N), NULL);
    }

    for (int i = 0; i < n; i++) {
        const struct entry *e = list[i];

        yo_store(outs[i], e->unary >= 0
                              ? yo_unary((enum yo_un)e->unary, args[0])
                              : yo_binary((enum yo_bin)e->binary, args[0],
                                          args[second(e)]));
    }

    good = !yo_launchn(k, 4 + n, b);
    if (!good && n == 1 && isgpu() && t == YO_F64 && list[0]->tol > 0 &&
        strstr(yo_error(), "cannot compute this function")) {
        skip(list[0]->name);
    } else if (!good && n == 1) {
        printf("%s of type 0x%x: %s\n", list[0]->name, t, yo_error());
        failures++;
    }

    for (int i = 0; i < n; i++) {
        if (good)
            checkentry(list[i], t, b[4 + i], o);
        yo_freebuf(b[4 + i]);
    }

    return good;
}

static void alloftype(yo_dtype t)
{
    struct operands o = mkoperands(t);
    yo_buf *in[] = {
        mkbuf(t, YO_SHAPE(N), o.a), mkbuf(t, YO_SHAPE(N), o.b),
        mkbuf(t, YO_SHAPE(N), o.divisor), mkbuf(t, YO_SHAPE(N), o.distance)};
    const struct entry *list[COUNT(entries)];
    int n = 0;

    for (size_t i = 0; i < COUNT(entries); i++) {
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
    for (size_t i = 13; i < COUNT(types); i++)
        alloftype(types[i]);
}

static void f16(void)
{
    alloftype(YO_F16);
}

static void bf16(void)
{
    alloftype(YO_BF16);
}

static void f32(void)
{
    alloftype(YO_F32);
}

static void f64(void)
{
    alloftype(YO_F64);
}

/* Functions of many numbers from -LIMIT to LIMIT, also of very small ones.  */
static void sweep(const struct entry *e, float limit)
{
    enum { M = 100003 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(M));
    float *a = mem(4 * M), *want = mem(4 * M);
    yo_buf *b;

    for (int i = 0; i < M; i++) {
        a[i] = limit * (float)(i - M / 2) / (M / 2);
        if (i % 5 == 0)
            a[i] = ldexpf(a[i], -(int)(rnd() % 40));
        want[i] = (float)refun((enum yo_un)e->unary, YO_F32,
                               (num){0, a[i]}).f;
    }

    b = mkbuf(YO_F32, YO_SHAPE(M), a);
    yo_store(x, yo_unary((enum yo_un)e->unary, x));
    if (RUN(k, b))
        checkulps(e, YO_F32, b, M, want);
}

static void sweeps(void)
{
    for (size_t i = 0; i < COUNT(entries); i++) {
        if (entries[i].unary == YO_EXP || entries[i].unary == YO_TANH)
            sweep(&entries[i], entries[i].unary == YO_EXP ? 110 : 12);
    }
}

/* Convert the type FROM to all others in one kernel.  */
static void castfrom(yo_dtype from)
{
    yo_kern *k = yo_newkern(ctx);
    void *a = mkoperands(from).a;
    yo_ten *x = yo_arg(k, from, YO_SHAPE(N)), *y[COUNT(types)];
    yo_buf *b[1 + COUNT(types)] = {mkbuf(from, YO_SHAPE(N), a)};

    for (size_t i = 0; i < COUNT(types); i++) {
        y[i] = yo_arg(k, types[i], YO_SHAPE(N));
        b[i + 1] = mkbuf(types[i], YO_SHAPE(N), NULL);
    }
    for (size_t i = 0; i < COUNT(types); i++)
        yo_store(y[i], yo_cast(x, types[i]));

    if (yo_launchn(k, 1 + COUNT(types), b)) {
        printf("casts from 0x%x: %s\n", from, yo_error());
        failures++;
        return;
    }

    for (size_t i = 0; i < COUNT(types); i++) {
        yo_dtype to = types[i];
        void *have = mem(bytes(to, N)), *want = mem(bytes(to, N));

        CHECK(!yo_read(b[i + 1], have));
        for (int64_t j = 0; j < N; j++) {
            num v = load(a, from, j);

            /* Not every integer type has each float.  */
            if (isreal(from) && !isreal(to) && !hasreal(to, v.f))
                save(have, to, j, (num){0, 0});
            else
                save(want, to, j, refcast(from, to, v));
        }

        if (!compare(__FILE__, __LINE__, to, N, have, want, 0))
            printf("  cast from 0x%x to 0x%x\n", from, to);
    }
}

static void casts(void)
{
    for (size_t i = 0; i < COUNT(types); i++)
        castfrom(types[i]);
}

/* A conversion in the middle may lose digits, and this has to stay.  */
static void chains(void)
{
    static const yo_dtype way[][3] = {
        {YO_I32, YO_I8, YO_I32},  {YO_U8, YO_I8, YO_I32},
        {YO_I8, YO_U8, YO_I32},   {YO_I8, YO_I32, YO_U64},
        {YO_I8, YO_U16, YO_F32},  {YO_F64, YO_F32, YO_F64},
        {YO_I64, YO_F32, YO_F64}, {YO_I16, YO_BOOL, YO_I16},
        {YO_U32, YO_I32, YO_F64}, {YO_F32, YO_BF16, YO_F16}};

    for (size_t i = 0; i < COUNT(way); i++) {
        yo_dtype from = way[i][0], by = way[i][1], to = way[i][2];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, from, YO_SHAPE(N));
        yo_ten *y = yo_arg(k, to, YO_SHAPE(N));
        void *a = mkoperands(from).a, *want = mem(bytes(to, N));
        yo_buf *b = mkbuf(to, YO_SHAPE(N), NULL);

        yo_store(y, yo_cast(yo_cast(x, by), to));
        for (int64_t j = 0; j < N; j++)
            save(want, to, j,
                 refcast(by, to, refcast(from, by, load(a, from, j))));

        if (!RUN(k, mkbuf(from, YO_SHAPE(N), a), b) ||
            !EXPECT(b, to, N, want))
            printf("  cast from 0x%x by 0x%x to 0x%x\n", from, by, to);
    }
}

/* The same bits in another type, there and back.  */
static void bits(void)
{
    static const yo_dtype pair[][2] = {
        {YO_F32, YO_U32},  {YO_I32, YO_F32},  {YO_F64, YO_I64},
        {YO_F16, YO_U16},  {YO_BF16, YO_F16}, {YO_I8, YO_U8},
        {YO_U(4), YO_I(4)}};

    for (size_t i = 0; i < COUNT(pair); i++) {
        yo_dtype from = pair[i][0], to = pair[i][1];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, from, YO_SHAPE(N));
        yo_ten *y = yo_arg(k, to, YO_SHAPE(N));
        yo_ten *z = yo_arg(k, from, YO_SHAPE(N));
        void *a = mkoperands(from).a;
        yo_buf *b[] = {mkbuf(from, YO_SHAPE(N), a),
                       mkbuf(to, YO_SHAPE(N), NULL),
                       mkbuf(from, YO_SHAPE(N), NULL)};

        yo_store(y, yo_bits(x, to));
        yo_store(z, yo_bits(yo_bits(x, to), from));

        if (!RUN(k, b[0], b[1], b[2]) || !EXPECT(b[1], to, N, a) ||
            !EXPECT(b[2], from, N, a))
            printf("  bits of 0x%x as 0x%x\n", from, to);
    }
}

/* yo_select with tensors, and with scalars in each place.  */
static void selects(void)
{
    for (size_t i = 0; i < COUNT(types); i++) {
        yo_dtype t = types[i];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *c = yo_arg(k, YO_BOOL, YO_SHAPE(N));
        yo_ten *x = yo_arg(k, t, YO_SHAPE(N)), *y = yo_arg(k, t, YO_SHAPE(N));
        yo_ten *z = yo_arg(k, t, YO_SHAPE(N)), *w = yo_arg(k, t, YO_SHAPE(N));
        void *cond = some(YO_BOOL, N), *a = some(t, N), *b = some(t, N);
        void *first = mem(bytes(t, N)), *last = mem(bytes(t, N));
        yo_buf *out[] = {mkbuf(t, YO_SHAPE(N), NULL),
                         mkbuf(t, YO_SHAPE(N), NULL)};

        yo_store(z, yo_select(c, x, y));
        yo_store(w, yo_select(c, yo_int(x, 1), y));

        for (int64_t j = 0; j < N; j++) {
            bool is = load(cond, YO_BOOL, j).i;

            save(first, t, j, load(is ? a : b, t, j));
            save(last, t, j,
                 is ? (num){wrap(t, 1), 1} : load(b, t, j));
        }

        if (!RUN(k, mkbuf(YO_BOOL, YO_SHAPE(N), cond),
                 mkbuf(t, YO_SHAPE(N), a), mkbuf(t, YO_SHAPE(N), b), out[0],
                 out[1]) ||
            !EXPECT(out[0], t, N, first) || !EXPECT(out[1], t, N, last))
            printf("  select of type 0x%x\n", t);
    }
}

/* Constants as operands are simplified in other ways than memory.  */
static void constants(void)
{
    static const enum yo_bin ops[] = {YO_ADD, YO_MUL, YO_SUB, YO_DIV, YO_REM,
                                      YO_AND, YO_OR,  YO_MIN, YO_LT};
    static const int64_t numbers[] = {0, 1, 2, 7, -1, -4};
    static const yo_dtype some3[] = {YO_I32, YO_U8, YO_F32};

    for (size_t i = 0; i < COUNT(some3) * COUNT(ops) * COUNT(numbers); i++) {
        yo_dtype t = some3[i % 3];
        enum yo_bin op = ops[i / 3 % COUNT(ops)];
        int64_t c = numbers[i / 3 / COUNT(ops)];
        yo_dtype to = op == YO_LT ? YO_BOOL : t;
        num y = {wrap(t, (uint64_t)c), c};

        if (isreal(t) ? op == YO_AND || op == YO_OR
                      : c == 0 && (op == YO_DIV || op == YO_REM))
            continue;

        yo_kern *k = yo_newkern(ctx);
        yo_ten *a = yo_arg(k, t, YO_SHAPE(37)),
               *z = yo_arg(k, to, YO_SHAPE(37));
        void *data = some(t, 37), *want = mem(bytes(to, 37));
        yo_buf *b = mkbuf(to, YO_SHAPE(37), NULL);

        yo_store(z, yo_binary(op, a, yo_int(a, c)));
        for (int64_t j = 0; j < 37; j++)
            save(want, to, j, refbin(op, t, load(data, t, j), y));

        if (!RUN(k, mkbuf(t, YO_SHAPE(37), data), b) ||
            !NEAR(b, to, 37, want, op == YO_MIN && isreal(t) ? 1e-300 : 0))
            printf("  operation %d of type 0x%x with %lld\n", op, t,
                   (long long)c);
    }
}

/* Integers of up to 128 bits.  */
static void wide(void)
{
    static const enum yo_bin ops[] = {YO_ADD, YO_SUB, YO_MUL, YO_DIV,
                                      YO_REM, YO_XOR, YO_MAX};
    enum { M = 19 };
    __int128 a[M], b[M], have[M];

    for (int i = 0; i < M; i++) {
        a[i] = (__int128)((unsigned __int128)rnd() << 64 | rnd());
        b[i] = (__int128)(int64_t)rnd() * (i % 2 ? 1 : 1 << 20) | 1;
    }

    for (size_t i = 0; i < COUNT(ops); i++) {
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, YO_I(128), YO_SHAPE(M));
        yo_ten *y = yo_arg(k, YO_I(128), YO_SHAPE(M));
        yo_ten *z = yo_arg(k, YO_I(128), YO_SHAPE(M));
        yo_buf *c = mkbuf(YO_I(128), YO_SHAPE(M), NULL);
        bool good = true;

        yo_store(z, yo_binary(ops[i], x, y));
        if (!RUN(k, mkbuf(YO_I(128), YO_SHAPE(M), a),
                 mkbuf(YO_I(128), YO_SHAPE(M), b), c))
            continue;

        CHECK(!yo_read(c, have));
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
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F80, YO_SHAPE(5));

    CHECK(sizeof(long double) == 16);
    yo_store(x, yo_add(x, x));
    if (yo_compile(k)) {
        CHECK(strstr(yo_error(), "no instructions"));
        skip("YO_F80");
        return;
    }

    alloftype(YO_F80);
}

/* Return a kernel that casts from T to TO.  */
static yo_kern *caster(yo_dtype t, yo_dtype to)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, t, YO_SHAPE(N)), *y = yo_arg(k, to, YO_SHAPE(N));

    yo_store(y, yo_cast(x, to));

    return k;
}

/* Every device moves the small floats, but only some convert them.  */
static void small(void)
{
    static const yo_dtype all[] = {
        YO_F8E5M2,     YO_F8E4M3,        YO_F8E3M4,    YO_F8E4M3FN,
        YO_F8E5M2FNUZ, YO_F8E4M3FNUZ,    YO_F8E8M0FNU, YO_F6E3M2FN,
        YO_F6E2M3FN,   YO_F8E4M3B11FNUZ, YO_F4E2M1FN};

    for (size_t i = 0; i < COUNT(all); i++) {
        yo_dtype t = all[i], u = YO_U(YO_BITSOF(t));
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(N)), *y = yo_arg(k, t, YO_SHAPE(N));
        yo_ten *z = yo_arg(k, u, YO_SHAPE(N)), *e = yo_axis(k, N);
        yo_ten *c = yo_const(k, t, YO_SHAPE(N), some(u, N));
        void *a = some(u, N), *both = mem(bytes(u, N)), *turned = mem(bytes(u, N));
        yo_buf *b = mkbuf(t, YO_SHAPE(N), NULL), *d = mkbuf(u, YO_SHAPE(N), NULL);

        yo_ten *half = yo_lt(e, yo_int(e, N / 2));
        yo_store(yo_at(y, e), yo_select(half, yo_at(x, e), yo_int(x, 1)));
        yo_store(yo_at(z, e), yo_not(yo_bits(yo_at(x, e), u)));
        CHECK(c && yo_typeof(c) == t);

        if (!RUN(k, mkbuf(t, YO_SHAPE(N), a), b, d))
            continue;
        CHECK(!yo_read(b, both));
        for (int64_t j = 0; j < N; j++) {
            save(turned, u, j, (num){~load(a, u, j).i, 0});
            if (j < N / 2 && load(both, u, j).i != load(a, u, j).i)
                CHECK(!"an element changed");
        }
        EXPECT(d, u, N, turned);

        k = caster(t, YO_F32);
        if (yo_compile(k))
            CHECK(strstr(yo_error(), "no instructions"));
        k = yo_newkern(ctx);
        x = yo_arg(k, t, YO_SHAPE(N));
        yo_store(x, yo_add(x, x));
        CHECK(yo_compile(k) && strstr(yo_error(), "only casts"));
    }

    /* No device here computes with 128 bits.  */
    if (yo_compile(caster(YO_F128, YO_F64)))
        CHECK(strstr(yo_error(), "no instructions"));
}

/* A product and a sum with a single rounding, and bounds.  */
static void joined(void)
{
    enum { M = 4099 };
    static const yo_dtype all[] = {YO_F32, YO_F64};

    for (size_t i = 0; i < COUNT(all); i++) {
        yo_dtype t = all[i];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(M)), *y = yo_arg(k, t, YO_SHAPE(M));
        yo_ten *z = yo_arg(k, t, YO_SHAPE(M)), *w = yo_arg(k, t, YO_SHAPE(M));
        void *a = mem(bytes(t, M)), *b = mem(bytes(t, M));
        void *p = mem(bytes(t, M)), *q = mem(bytes(t, M));
        yo_buf *c = mkbuf(t, YO_SHAPE(M), NULL), *d = mkbuf(t, YO_SHAPE(M), NULL);

        yo_store(z, yo_fma(x, y, yo_float(x, -1)));
        yo_store(w, yo_clamp(x, yo_float(x, -2), yo_float(x, 3)));

        for (int64_t j = 0; j < M; j++) {
            num u = any(t), v = any(t);
            long double exact = t == YO_F64
                                    ? fma((double)u.f, (double)v.f, -1)
                                    : fmaf((float)u.f, (float)v.f, -1);

            save(a, t, j, u);
            save(b, t, j, v);
            save(p, t, j, (num){0, exact});
            save(q, t, j, (num){0, fminl(fmaxl(u.f, -2), 3)});
        }

        if (RUN(k, mkbuf(t, YO_SHAPE(M), a), mkbuf(t, YO_SHAPE(M), b), c, d)) {
            EXPECT(c, t, M, p);
            EXPECT(d, t, M, q);
        }
    }
}

MAIN(TEST(f80), TEST(small), TEST(joined), TEST(ints), TEST(odd), TEST(f16), TEST(bf16), TEST(f32), TEST(f64),
     TEST(sweeps), TEST(casts), TEST(chains), TEST(bits), TEST(selects),
     TEST(constants), TEST(wide))
