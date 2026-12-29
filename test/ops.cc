/* ops.cc - Every operation on every type.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* The elements of an operand: all pairs of edge values, and random ones.
   An odd number, so that vectors do not fit.  */
static constexpr int edges = 16;
static constexpr int size = edges * edges + 35;

/* The most arguments of a kernel here.  */
static constexpr int most = 64;

static const yo_type_t types[]
    = { yo_bool, yo_i8,       yo_i16,      yo_i32,       yo_i64,      yo_u8,
        yo_u16,  yo_u32,      yo_u64,      yo_f16,       yo_bf16,     yo_f32,
        yo_f64,  yo_uint (4), yo_sint (3), yo_uint (17), yo_sint (33) };

/* The operands: any numbers, a divisor for A, and a distance for shifts.  */
struct operands
{
    void *a, *b, *divisor, *distance;
};

typedef struct operands operands_t;

/* An operation, the types that have it, and how exact it is.  */
struct entry
{
    const char *name;
    bool istwo;
    yo_unop_t unop;
    yo_binop_t binop;
    bool forint, forreal;

    /* The tolerance as a multiple of the distance from 1 to the next float,
       or 0.  With ISULP, it is the distance at the result instead.  */
    double tol;
    bool isulp;
};

typedef struct entry entry_t;

#define one(op, ints, reals, tol, isulp)                                       \
    { #op, false, yo_op_##op, yo_op_add, ints, reals, tol, isulp }
#define two(op, ints, reals, tol, isulp)                                       \
    { #op, true, yo_op_neg, yo_op_##op, ints, reals, tol, isulp }

static const entry_t entries[] = { one (neg, true, true, 0, false),
                                   one (not, true, false, 0, false),
                                   one (abs, true, true, 0, false),
                                   one (popcount, true, false, 0, false),
                                   one (sqrt, false, true, 0, false),
                                   one (exp, false, true, 5, true),
                                   one (log, false, true, 4, false),
                                   one (sin, false, true, 4, false),
                                   one (cos, false, true, 4, false),
                                   one (tanh, false, true, 5, true),
                                   one (floor, false, true, 0, false),
                                   one (ceil, false, true, 0, false),
                                   one (round, false, true, 0, false),
                                   one (trunc, false, true, 0, false),
                                   one (rsqrt, false, true, 4, true),
                                   one (cbrt, false, true, 4, true),
                                   one (exp2, false, true, 4, true),
                                   one (expm1, false, true, 5, true),
                                   one (log2, false, true, 4, false),
                                   one (log10, false, true, 4, false),
                                   one (log1p, false, true, 4, false),
                                   one (tan, false, true, 4, false),
                                   one (asin, false, true, 5, false),
                                   one (acos, false, true, 5, false),
                                   one (atan, false, true, 4, false),
                                   one (sinh, false, true, 5, true),
                                   one (cosh, false, true, 5, true),
                                   one (asinh, false, true, 4, false),
                                   one (acosh, false, true, 4, false),
                                   one (atanh, false, true, 4, false),
                                   one (erf, false, true, 5, false),
                                   one (erfc, false, true, 5, false),
                                   one (clz, true, false, 0, false),
                                   one (ctz, true, false, 0, false),
                                   one (isnan, false, true, 0, false),
                                   one (isinf, false, true, 0, false),
                                   one (isfinite, false, true, 0, false),
                                   two (mulhi, true, false, 0, false),
                                   two (pow, false, true, 5, true),
                                   two (atan2, false, true, 5, false),
                                   two (copysign, false, true, 0, false),
                                   two (add, true, true, 0, false),
                                   two (mul, true, true, 0, false),
                                   two (min, true, true, 0, false),
                                   two (max, true, true, 0, false),
                                   two (and, true, false, 0, false),
                                   two (or, true, false, 0, false),
                                   two (xor, true, false, 0, false),
                                   two (sub, true, true, 0, false),
                                   two (div, true, true, 0, false),
                                   two (rem, true, true, 0, false),
                                   two (shl, true, false, 0, false),
                                   two (shr, true, false, 0, false),
                                   two (eq, true, true, 0, false),
                                   two (ne, true, true, 0, false),
                                   two (lt, true, true, 0, false),
                                   two (le, true, true, 0, false) };

/* Return the type of the results of E on numbers of type T.  */
static yo_type_t
resulttype (const entry_t &e, yo_type_t t)
{
    bool isbool = e.istwo ? e.binop >= yo_op_eq : e.unop >= yo_op_isnan;

    if (isbool)
        return yo_bool;

    return t;
}

/* Return number I of the values of T that are likely to go wrong.  */
static num_t
edge (yo_type_t t, int i)
{
    static const double reals[edges]
        = { 0,        -0.0,      1,   -1,      0.5,  1.5,   2.5, -2.5,
            INFINITY, -INFINITY, NAN, 0x1p-24, 3.75, -1e-3, 100, 65504 };

    static const int64_t ints[edges - 4]
        = { 0, 1, 2, -1, 3, 7, -3, 5, -7, 10, 85, 113 };

    uint64_t top = UINT64_C (1) << (yo_width (t) - 1);
    uint64_t ends[4] = { top, top - 1, top + 1, top - 2 };

    if (isreal (t))
        return { 0, fit (t, reals[i]) };

    return { wrap (t, i < 4 ? ends[i] : ints[i - 4]), 0 };
}

/* Return any number of type T.  Floats are not too large for functions.  */
static num_t
anyvalue (yo_type_t t)
{
    long double x = between (-1000000, 1000000);

    return { wrap (t, rnd ()), fit (t, x / (1 << 16)) };
}

/* Return operands of type T: first all pairs of the values at the edges,
   then random ones.  */
static operands_t
makeoperands (yo_type_t t)
{
    size_t n = bytes (t, size);
    operands_t o = { allocate (n), allocate (n), allocate (n), allocate (n) };
    uint64_t least = wrap (t, UINT64_C (1) << (yo_width (t) - 1));

    for (int i = 0; i < size; i++)
    {
        bool isedge = i < edges * edges;
        num_t a = isedge ? edge (t, i / edges) : anyvalue (t);
        num_t b = isedge ? edge (t, i % edges) : anyvalue (t);
        num_t d = b, s = { wrap (t, rnd () % yo_width (t)), 0 };

        /* These divisions are mistakes of the program.  */
        if (!isreal (t) && (!d.i || (hassign (t) && ~d.i == 0 && a.i == least)))
            d.i = 1;

        save (o.a, t, i, a);
        save (o.b, t, i, b);
        save (o.divisor, t, i, isreal (t) ? b : d);
        save (o.distance, t, i, s);
    }

    return o;
}

/* Return the second operand of E.  */
static int
second (const entry_t &e)
{
    if (e.istwo && (e.binop == yo_op_div || e.binop == yo_op_rem))
        return 2;

    if (e.istwo && (e.binop == yo_op_shl || e.binop == yo_op_shr))
        return 3;

    return 1;
}

/* Check that the floats in B differ by at most E.tol from WANT, in units of
   the last digit.  */
static void
checkulps (const entry_t &e, yo_type_t t, yo_buf_t *b, int n, const void *want)
{
    void *have = allocate (bytes (t, n));

    long double worst = 0;
    bool good = CHECK (bufget (b, have));

    for (int i = 0; i < n; i++)
    {
        num_t x = load (have, t, i), y = load (want, t, i);

        if (same (t, x, y, 1e-300))
            continue;

        if (!isfinite (x.f) || !isfinite (y.f))
            good = false;
        else
            worst = fmaxl (worst, fabsl (x.f - y.f) / ulp (t, y.f));
    }

    if (!CHECK (good && worst <= e.tol))
        printf ("  %s of type 0x%x, with an error of %.2Lf ulp\n", e.name, t,
                worst);
}

/* Check the results in B of the operation E on the operands O of type T.  */
static void
checkentry (const entry_t &e, yo_type_t t, yo_buf_t *b, const operands_t &o)
{
    const void *const from[] = { o.a, o.b, o.divisor, o.distance };
    yo_type_t to = resulttype (e, t);
    void *want = allocate (bytes (to, size));

    /* The interface does not order the two zeros.  */
    bool zeros = e.istwo && (e.binop == yo_op_min || e.binop == yo_op_max);
    double tol = zeros ? 1e-300 : e.tol * epsilon (t);

    for (int i = 0; i < size; i++)
    {
        num_t x = load (o.a, t, i), y = load (from[second (e)], t, i);

        save (want, to, i,
              e.istwo ? apply2 (e.binop, t, x, y) : apply1 (e.unop, t, x));
    }

    if (e.isulp)
        checkulps (e, t, b, size, want);
    else if (!NEAR (b, to, size, want, isreal (to) ? tol : 0))
        printf ("  %s of type 0x%x\n", e.name, t);
}

/* Run the N entries LIST at once.  Return whether that was possible.  */
static bool
runlist (yo_type_t t, const entry_t *const *list, int n, const bufs_t &in,
         const operands_t &o)
{
    yo_kern_t *k = yo_kernel (ctx, nullptr);
    val_t args[4], outs[most];
    bufs_t b = in;

    for (int i = 0; i < 4; i++)
        args[i] = arg (k, t, { size });

    for (int i = 0; i < n; i++)
    {
        yo_type_t to = resulttype (*list[i], t);

        outs[i] = arg (k, to, { size });

        b.push_back (newbuf (to, { size }));
    }

    for (int i = 0; i < n; i++)
    {
        const entry_t &e = *list[i];

        store (outs[i], e.istwo ? binary (e.binop, args[0], args[second (e)])
                                : unary (e.unop, args[0]));
    }

    bool good = launch (k, b);

    if (!good && n == 1 && isgpu () && t == yo_f64 && list[0]->tol > 0
        && strstr (yo_lasterr (), "cannot compute this function"))
    {
        skip (list[0]->name);
    }
    else if (!good && n == 1)
    {
        printf ("%s of type 0x%x: %s\n", list[0]->name, t, yo_lasterr ());
        failures++;
    }

    for (int i = 0; i < n; i++)
    {
        if (good)
            checkentry (*list[i], t, b[4 + i], o);

        yo_buffree (b[4 + i]);
    }

    return good;
}

/* Check all operations that the type T has.  */
static void
alloftype (yo_type_t t)
{
    operands_t o = makeoperands (t);

    bufs_t in
        = { newbuf (t, { size }, o.a), newbuf (t, { size }, o.b),
            newbuf (t, { size }, o.divisor), newbuf (t, { size }, o.distance) };

    const entry_t *list[std::size (entries)];
    int n = 0;

    for (const entry_t &e : entries)
    {
        if (isreal (t) ? e.forreal : e.forint)
            list[n++] = &e;
    }

    /* One kernel is faster, but only single operations tell what is wrong.  */
    if (runlist (t, list, n, in, o))
        return;

    for (int i = 0; i < n; i++)
        runlist (t, &list[i], 1, in, o);
}

/* The integers of the usual widths.  */
static void
ints ()
{
    for (int i = 0; i < 9; i++)
        alloftype (types[i]);
}

/* The integers of other widths.  */
static void
odd ()
{
    for (size_t i = 13; i < std::size (types); i++)
        alloftype (types[i]);
}

/* Floats of 16 bits.  */
static void
f16 ()
{
    alloftype (yo_f16);
}

/* The other floats of 16 bits.  */
static void
bf16 ()
{
    alloftype (yo_bf16);
}

/* Floats of 32 bits.  */
static void
f32 ()
{
    alloftype (yo_f32);
}

/* Floats of 64 bits.  */
static void
f64 ()
{
    alloftype (yo_f64);
}

/* Functions of many numbers from -LIMIT to LIMIT, also of very small ones.  */
static void
sweep (const entry_t &e, float limit)
{
    constexpr int n = 100003;
    yo_kern_t *k = yo_kernel (ctx, nullptr);
    val_t x = arg (k, yo_f32, { n });

    float *a = allocate (4 * n), *want = allocate (4 * n);

    for (int i = 0; i < n; i++)
    {
        float step = i - n / 2;

        a[i] = limit * step / (n / 2);

        if (i % 5 == 0)
        {
            int shift = rnd () % 40;

            a[i] = ldexpf (a[i], -shift);
        }

        want[i] = apply1 (e.unop, yo_f32, { 0, a[i] }).f;
    }

    yo_buf_t *b = newbuf (yo_f32, { n }, a);

    store (x, unary (e.unop, x));

    if (RUN (k, b))
        checkulps (e, yo_f32, b, n, want);
}

/* The functions whose errors were large somewhere.  */
static void
sweeps ()
{
    for (const entry_t &e : entries)
    {
        float limit = e.unop == yo_op_exp    ? 110
                      : e.unop == yo_op_tanh ? 12
                      : e.unop == yo_op_cbrt ? 3.4e38f
                                             : 0;

        if (!e.istwo && limit > 0)
            sweep (e, limit);
    }
}

/* Convert the type FROM to all others in one kernel.  */
static void
castfrom (yo_type_t from)
{
    yo_kern_t *k = yo_kernel (ctx, nullptr);
    void *a = makeoperands (from).a;
    val_t x = arg (k, from, { size }), y[std::size (types)];
    bufs_t b = { newbuf (from, { size }, a) };

    for (size_t i = 0; i < std::size (types); i++)
    {
        y[i] = arg (k, types[i], { size });

        b.push_back (newbuf (types[i], { size }));
    }

    for (size_t i = 0; i < std::size (types); i++)
        store (y[i], cast (x, types[i]));

    if (!launch (k, b))
    {
        printf ("casts from 0x%x: %s\n", from, yo_lasterr ());
        failures++;

        return;
    }

    for (size_t i = 0; i < std::size (types); i++)
    {
        yo_type_t to = types[i];
        void *have = allocate (bytes (to, size)),
             *want = allocate (bytes (to, size));

        CHECK (bufget (b[i + 1], have));

        for (int j = 0; j < size; j++)
        {
            num_t v = load (a, from, j);

            /* Not every integer type has each float.  */
            if (isreal (from) && !isreal (to) && !hasreal (to, v.f))
                save (have, to, j, { 0, 0 });
            else
                save (want, to, j, convert (from, to, v));
        }

        if (!compare (__FILE__, __LINE__, to, size, have, want, 0))
            printf ("  cast from 0x%x to 0x%x\n", from, to);
    }
}

/* Conversions between all types.  */
static void
casts ()
{
    for (yo_type_t t : types)
        castfrom (t);
}

/* A conversion in the middle may lose digits, and this has to stay.  */
static void
chains ()
{
    static const yo_type_t ways[][3]
        = { { yo_i32, yo_i8, yo_i32 },  { yo_u8, yo_i8, yo_i32 },
            { yo_i8, yo_u8, yo_i32 },   { yo_i8, yo_i32, yo_u64 },
            { yo_i8, yo_u16, yo_f32 },  { yo_f64, yo_f32, yo_f64 },
            { yo_i64, yo_f32, yo_f64 }, { yo_i16, yo_bool, yo_i16 },
            { yo_u32, yo_i32, yo_f64 }, { yo_f32, yo_bf16, yo_f16 } };

    for (const auto &way : ways)
    {
        yo_type_t from = way[0], by = way[1], to = way[2];
        yo_kern_t *k = yo_kernel (ctx, nullptr);
        val_t x = arg (k, from, { size }), y = arg (k, to, { size });

        void *a = makeoperands (from).a, *want = allocate (bytes (to, size));
        yo_buf_t *b = newbuf (to, { size });

        store (y, cast (cast (x, by), to));

        for (int j = 0; j < size; j++)
            save (want, to, j,
                  convert (by, to, convert (from, by, load (a, from, j))));

        if (!RUN (k, newbuf (from, { size }, a), b)
            || !EXPECT (b, to, size, want))
            printf ("  cast from 0x%x by 0x%x to 0x%x\n", from, by, to);
    }
}

/* The same bits in another type, there and back.  */
static void
bits ()
{
    static const yo_type_t pairs[][2]
        = { { yo_f32, yo_u32 },          { yo_i32, yo_f32 },
            { yo_f64, yo_i64 },          { yo_f16, yo_u16 },
            { yo_bf16, yo_f16 },         { yo_i8, yo_u8 },
            { yo_uint (4), yo_sint (4) } };

    for (const auto &pair : pairs)
    {
        yo_type_t from = pair[0], to = pair[1];
        yo_kern_t *k = yo_kernel (ctx, nullptr);
        val_t x = arg (k, from, { size }), y = arg (k, to, { size });

        val_t z = arg (k, from, { size });

        void *a = makeoperands (from).a;
        yo_buf_t *b = newbuf (from, { size }, a), *c = newbuf (to, { size });

        yo_buf_t *d = newbuf (from, { size });

        store (y, bitcast (x, to));
        store (z, bitcast (bitcast (x, to), from));

        if (!RUN (k, b, c, d) || !EXPECT (c, to, size, a)
            || !EXPECT (d, from, size, a))
            printf ("  bits of 0x%x as 0x%x\n", from, to);
    }
}

/* yo_select with tensors, and with scalars in each place.  */
static void
selects ()
{
    for (yo_type_t t : types)
    {
        yo_kern_t *k = yo_kernel (ctx, nullptr);
        val_t c = arg (k, yo_bool, { size });

        val_t x = arg (k, t, { size }), y = arg (k, t, { size });

        val_t z = arg (k, t, { size }), w = arg (k, t, { size });

        void *cond = some (yo_bool, size), *a = some (t, size),
             *b = some (t, size);

        void *first = allocate (bytes (t, size)),
             *last = allocate (bytes (t, size));

        yo_buf_t *out = newbuf (t, { size }), *other = newbuf (t, { size });

        store (z, select (c, x, y));
        store (w, select (c, x.num (1), y));

        for (int j = 0; j < size; j++)
        {
            bool is = load (cond, yo_bool, j).i;

            save (first, t, j, load (is ? a : b, t, j));
            save (last, t, j, is ? num_t{ wrap (t, 1), 1 } : load (b, t, j));
        }

        if (!RUN (k, newbuf (yo_bool, { size }, cond), newbuf (t, { size }, a),
                  newbuf (t, { size }, b), out, other)
            || !EXPECT (out, t, size, first) || !EXPECT (other, t, size, last))
            printf ("  select of type 0x%x\n", t);
    }
}

/* Constants as operands are simplified in other ways than memory.  */
static void
constants ()
{
    static const yo_binop_t ops[]
        = { yo_op_add, yo_op_mul, yo_op_sub, yo_op_div, yo_op_rem,
            yo_op_and, yo_op_or,  yo_op_min, yo_op_lt };

    static const int64_t numbers[] = { 0, 1, 2, 7, -1, -4 };
    static const yo_type_t three[] = { yo_i32, yo_u8, yo_f32 };
    constexpr int n = 37;

    for (size_t i = 0;
         i < std::size (three) * std::size (ops) * std::size (numbers); i++)
    {
        yo_type_t t = three[i % 3];
        yo_binop_t op = ops[i / 3 % std::size (ops)];

        long long c = numbers[i / 3 / std::size (ops)];
        yo_type_t to = t;

        long double real = c;
        num_t y = { wrap (t, c), real };

        if (op == yo_op_lt)
            to = yo_bool;

        if (isreal (t) ? op == yo_op_and || op == yo_op_or
                       : c == 0 && (op == yo_op_div || op == yo_op_rem))
            continue;

        yo_kern_t *k = yo_kernel (ctx, nullptr);
        val_t a = arg (k, t, { n }), z = arg (k, to, { n });

        void *from = some (t, n), *want = allocate (bytes (to, n));
        yo_buf_t *b = newbuf (to, { n });

        store (z, binary (op, a, a.num (numbers[i / 3 / std::size (ops)])));

        for (int j = 0; j < n; j++)
            save (want, to, j, apply2 (op, t, load (from, t, j), y));

        if (!RUN (k, newbuf (t, { n }, from), b)
            || !NEAR (b, to, n, want,
                      op == yo_op_min && isreal (t) ? 1e-300 : 0))
            printf ("  operation %d of type 0x%x with %lld\n", op, t, c);
    }
}

/* Integers of up to 128 bits.  */
static void
wide ()
{
    static const yo_binop_t ops[]
        = { yo_op_add, yo_op_sub, yo_op_mul, yo_op_div,
            yo_op_rem, yo_op_xor, yo_op_max };

    constexpr int n = 19;
    yo_type_t t = yo_sint (128);
    __int128 a[n], b[n], have[n];

    for (int i = 0; i < n; i++)
    {
        unsigned __int128 high = rnd ();
        int64_t low;

        a[i] = high << 64 | rnd ();
        low = rnd ();
        b[i] = __int128{ low } * (i % 2 ? 1 : 1 << 20) | 1;
    }

    for (size_t i = 0; i < std::size (ops); i++)
    {
        yo_kern_t *k = yo_kernel (ctx, nullptr);
        val_t x = arg (k, t, { n }), y = arg (k, t, { n });

        val_t z = arg (k, t, { n });

        yo_buf_t *c = newbuf (t, { n });

        bool good = true;

        store (z, binary (ops[i], x, y));

        if (!RUN (k, newbuf (t, { n }, a), newbuf (t, { n }, b), c))
            continue;

        CHECK (bufget (c, have));

        for (int j = 0; j < n; j++)
        {
            unsigned __int128 p = a[j], q = b[j];
            __int128 sum = p + q, difference = p - q, times = p * q;
            __int128 want[] = { sum,
                                difference,
                                times,
                                a[j] / b[j],
                                a[j] % b[j],
                                a[j] ^ b[j],
                                a[j] > b[j] ? a[j] : b[j] };

            good &= have[j] == want[i];
        }

        if (!CHECK (good))
            printf ("  operation %d with 128 bits\n", ops[i]);
    }
}

/* Large floats, where the device computes with them.  */
static void
f80 ()
{
    yo_kern_t *k = yo_kernel (ctx, nullptr);
    val_t x = arg (k, yo_f80, { 5 });

    static_assert (sizeof (long double) == 16);
    store (x, x + x);

    if (yo_compile (k))
    {
        CHECK (strstr (yo_lasterr (), "no instructions"));
        skip ("yo_f80");

        return;
    }

    alloftype (yo_f80);
}

/* Return a kernel that casts from T to TO.  */
static yo_kern_t *
caster (yo_type_t t, yo_type_t to)
{
    yo_kern_t *k = yo_kernel (ctx, nullptr);
    val_t x = arg (k, t, { size }), y = arg (k, to, { size });

    store (y, cast (x, to));

    return k;
}

/* Every device moves the small floats, but only some convert them.  */
static void
small ()
{
    static const yo_type_t all[]
        = { yo_f8e5m2,     yo_f8e4m3,        yo_f8e3m4,    yo_f8e4m3fn,
            yo_f8e5m2fnuz, yo_f8e4m3fnuz,    yo_f8e8m0fnu, yo_f6e3m2fn,
            yo_f6e2m3fn,   yo_f8e4m3b11fnuz, yo_f4e2m1fn };

    for (yo_type_t t : all)
    {
        yo_type_t u = yo_uint (yo_width (t));
        yo_kern_t *k = yo_kernel (ctx, nullptr);
        val_t x = arg (k, t, { size }), y = arg (k, t, { size });

        val_t z = arg (k, u, { size }), e = axis (k, size);
        val_t c = data (k, t, { size }, some (u, size));
        void *a = some (u, size), *both = allocate (bytes (u, size)),
             *turned = allocate (bytes (u, size));

        yo_buf_t *b = newbuf (t, { size }), *d = newbuf (u, { size });

        val_t half = e < size / 2;

        store (y (e), select (half, x (e), x.num (1)));
        store (z (e), ~bitcast (x (e), u));
        CHECK (c && c.type () == t);

        if (!RUN (k, newbuf (t, { size }, a), b, d))
            continue;

        CHECK (bufget (b, both));

        for (int j = 0; j < size; j++)
        {
            save (turned, u, j, { ~load (a, u, j).i, 0 });

            if (j < size / 2 && load (both, u, j).i != load (a, u, j).i)
                CHECK (!"an element changed");
        }

        EXPECT (d, u, size, turned);

        if (yo_compile (caster (t, yo_f32)))
            CHECK (strstr (yo_lasterr (), "no instructions"));

        k = yo_kernel (ctx, nullptr);
        x = arg (k, t, { size });

        store (x, x + x);
        CHECK (yo_compile (k) && strstr (yo_lasterr (), "only casts"));
    }

    /* No device here computes with 128 bits.  */
    if (yo_compile (caster (yo_f128, yo_f64)))
        CHECK (strstr (yo_lasterr (), "no instructions"));
}

/* A product and a sum with a single rounding, and bounds.  */
static void
joined ()
{
    constexpr int n = 4099;

    for (yo_type_t t : { yo_f32, yo_f64 })
    {
        yo_kern_t *k = yo_kernel (ctx, nullptr);
        val_t x = arg (k, t, { n }), y = arg (k, t, { n });

        val_t z = arg (k, t, { n }), w = arg (k, t, { n });

        void *a = allocate (bytes (t, n)), *b = allocate (bytes (t, n));
        void *p = allocate (bytes (t, n)), *q = allocate (bytes (t, n));
        yo_buf_t *c = newbuf (t, { n }), *d = newbuf (t, { n });

        store (z, fma (x, y, x.num (-1)));
        store (w, clamp (x, x.num (-2), x.num (3)));

        for (int j = 0; j < n; j++)
        {
            num_t u = anyvalue (t), v = anyvalue (t);
            double g = u.f, h = v.f;
            float r = u.f, s = v.f;

            long double exact = t == yo_f64 ? fma (g, h, -1) : fmaf (r, s, -1);

            save (a, t, j, u);
            save (b, t, j, v);
            save (p, t, j, { 0, exact });

            save (q, t, j, { 0, fminl (fmaxl (u.f, -2), 3) });
        }

        if (RUN (k, newbuf (t, { n }, a), newbuf (t, { n }, b), c, d))
        {
            EXPECT (c, t, n, p);
            EXPECT (d, t, n, q);
        }
    }
}

MAIN (TEST (f80), TEST (small), TEST (joined), TEST (ints), TEST (odd),
      TEST (f16), TEST (bf16), TEST (f32), TEST (f64), TEST (sweeps),
      TEST (casts), TEST (chains), TEST (bits), TEST (selects),
      TEST (constants), TEST (wide))
