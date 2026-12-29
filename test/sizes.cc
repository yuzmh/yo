/* sizes.cc - Lengths that only a launch knows.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Each kernel is built twice: with known lengths, and once with unknown
   ones.  Both have to compute the same.  */

#include "test.h"

/* A kernel that grows, and its arguments.  TYPE is for the builders that
   work with several types.  */
struct builder
{
    yo_kern_t *f;
    yo_type_t type;
    std::vector<yo_type_t> types;
    std::vector<dims_t> shapes;
};

typedef struct builder builder_t;

/* The lengths of one launch.  */
struct lengths
{
    int64_t n, m, l;
};

typedef struct lengths lengths_t;

typedef void build_t (builder_t &b, int64_t n, int64_t m, int64_t l);

/* Add to the kernel of B an argument, and note its type and SHAPE.  */
static val_t
arg (builder_t &b, yo_type_t type, const dims_t &shape)
{
    b.types.push_back (type);
    b.shapes.push_back (shape);

    return arg (b.f, type, shape);
}

/* Return small whole numbers, for which the order of a sum does not
   matter.  */
static void *
numbers (yo_type_t t, int64_t n)
{
    if (!isreal (t))
        return some (t, n);

    void *out = allocate (bytes (t, n));

    for (int64_t i = 0; i < n; i++)
    {
        long double x = between (-4, 4);

        save (out, t, i, { 0, x });
    }

    return out;
}

/* Compare the kernel that BUILD adds for all lengths of ALL.  */
static void
both (const char *what, build_t *build, const std::vector<lengths_t> &all,
      yo_type_t type = 0)
{
    builder_t open = { yo_kernel (ctx, nullptr), type, {}, {} };
    int64_t n = yo_dyn (open.f), m = yo_dyn (open.f), l = yo_dyn (open.f);

    /* Every length needs a place, even if this kernel does not use it.  */
    arg (open, yo_u8, { n, m, l });

    build (open, n, m, l);

    if (!CHECK (!yo_compile (open.f)))
    {
        printf ("  %s: %s\n", what, yo_lasterr ());

        return;
    }

    for (const lengths_t &now : all)
    {
        builder_t fixed = { yo_kernel (ctx, nullptr), type, {}, {} };

        arg (fixed, yo_u8, { now.n, now.m, now.l });

        build (fixed, now.n, now.m, now.l);

        bufs_t a, b;

        for (size_t i = 0; i < fixed.types.size (); i++)
        {
            yo_type_t t = fixed.types[i];
            const dims_t &shape = fixed.shapes[i];
            void *from = numbers (t, product (shape));

            a.push_back (bufnew (ctx, t, shape));
            CHECK (bufput (a.back (), from));
            b.push_back (bufnew (ctx, t, shape));
            CHECK (bufput (b.back (), from));
        }

        bool good = CHECK (launch (fixed.f, a)) && CHECK (launch (open.f, b));

        for (size_t i = 0; i < a.size () && good; i++)
        {
            size_t size = bufsize (a[i]);

            std::vector<char> x (size), y (size);

            good = CHECK (bufget (a[i], x.data ()))
                   && CHECK (bufget (b[i], y.data ())) && CHECK (x == y);

            if (!good)
                printf ("  argument %zu\n", i);
        }

        if (!good)
        {
            long long p = now.n, q = now.m, r = now.l;

            printf ("  %s with lengths %lld, %lld, %lld: %s\n", what, p, q, r,
                    yo_lasterr ());

            return;
        }
    }
}

static const std::vector<lengths_t> usual
    = { { 1, 1, 1 },    { 7, 8, 9 },     { 16, 1, 33 },
        { 2, 65, 3 },   { 48, 48, 48 },  { 100, 40, 7 },
        { 3, 200, 70 }, { 130, 67, 35 }, { 257, 129, 90 } };

static const std::vector<lengths_t> thin
    = { { 1, 1, 1 },     { 31, 1, 2 },     { 1000, 2, 1 },
        { 3, 20011, 1 }, { 100003, 1, 1 }, { 1 << 20, 1, 1 } };

/* y = 3 x + y.  */
static void
sumoftwo (builder_t &b, int64_t n, int64_t, int64_t)
{
    val_t x = arg (b, yo_f32, { n }), y = arg (b, yo_f32, { n });

    store (y, x * x.num (3) + y);
}

/* A matrix times a row, plus a column and the difference of the
   positions.  */
static void
rowsandcolumns (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_i32, { n, m }), row = arg (b, yo_i32, { m });

    val_t col = arg (b, yo_i32, { n }), out = arg (b, yo_i32, { n, m });

    val_t i = axis (b.f, n), j = axis (b.f, m);

    store (out (i, j), x (i, j) * row (j) + (col (i) + cast (j - i, yo_i32)));
}

/* Rows of a known length.  */
static void
knownrows (builder_t &b, int64_t n, int64_t, int64_t)
{
    val_t x = arg (b, yo_f64, { n, 13 }), out = arg (b, yo_f64, { n, 13 });

    store (out, x * x);
}

/* Elements of several types, one result turned.  */
static void
mixed (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_i8, { n, m }), y = arg (b, yo_i64, { n, m });

    val_t z = arg (b, yo_u16, { m, n });

    val_t i = axis (b.f, n), j = axis (b.f, m);

    store (y (i, j), cast (x (i, j), yo_i64) * y (i, j));
    store (z (j, i), cast (y (i, j), yo_u16));
}

/* Computations element by element.  */
static void
elements ()
{
    both ("sum of two", sumoftwo, thin);
    both ("rows and columns", rowsandcolumns, usual);
    both ("known rows", knownrows, usual);
    both ("types", mixed, usual);
}

/* A stencil of four neighbors, copied back into its grid.  */
static void
stencil (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_i32, { n + 2, m + 2 }), y = arg (b, yo_i32, { n, m });

    val_t i = axis (b.f, n), j = axis (b.f, m);
    val_t one = i.num (1), two = i.num (2);
    val_t p = i + one, q = j + one;

    store (y (i, j), (x (i, q) + x (i + two, q)) + (x (p, j) + x (p, j + two)));
    store (x (p, q), y (i, j));
}

/* Rows in reverse order, plus the number of rows.  */
static void
reversed (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_f32, { n, m }), y = arg (b, yo_f32, { n, m });

    val_t i = axis (b.f, n), j = axis (b.f, m);
    val_t last = len (b.f, m) - j.num (1);

    store (y (i, j), x (i, last - j) + cast (len (b.f, n), yo_f32));
}

/* Lengths with constants, and the length itself as a number.  */
static void
parts ()
{
    both ("stencil", stencil, usual);
    both ("reversed", reversed, usual);
}

/* The product of two vectors.  */
static void
dot (builder_t &b, int64_t n, int64_t, int64_t)
{
    val_t x = arg (b, yo_f32, { n }), y = arg (b, yo_f32, { n });

    val_t s = arg (b, yo_f32, {});

    val_t i = axis (b.f, n);

    store (s, sum (x (i) * y (i), { i }));
}

/* Sums along rows and columns, and the largest element.  */
static void
alongandacross (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_f32, { n, m }), rows = arg (b, yo_f32, { n });

    val_t cols = arg (b, yo_f32, { m }), most = arg (b, yo_f32, {});

    val_t i = axis (b.f, n), j = axis (b.f, m);

    store (rows (i), sum (x (i, j), { j }));
    store (cols (j), sum (x (i, j), { i }));
    store (most, reduce (yo_op_max, x (i, j), { i, j }));
}

/* Each element less the sum of its row.  */
static void
lessrowsum (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_i32, { n, m });

    val_t i = axis (b.f, n), j = axis (b.f, m);
    val_t k = axis (b.f, m);

    store (x (i, j), x (i, j) - sum (x (i, k), { k }));
}

/* Sums and maxima.  */
static void
reductions ()
{
    both ("sum", dot, thin);
    both ("along and across", alongandacross, usual);
    both ("less than the sum of a row", lessrowsum, usual);
}

/* The product of an N x L and an L x M matrix of the type of B.  */
static void
matrices (builder_t &b, int64_t n, int64_t m, int64_t l)
{
    yo_type_t t = b.type, to = t;

    if (t == yo_i8)
        to = yo_i32;

    val_t x = arg (b, t, { n, l }), y = arg (b, t, { l, m });

    val_t z = arg (b, to, { n, m });

    val_t i = axis (b.f, n), j = axis (b.f, m);
    val_t k = axis (b.f, l);
    val_t v = x (i, k), w = y (k, j);

    if (t == yo_i8)
    {
        v = cast (v, yo_i32);
        w = cast (w, yo_i32);
    }

    store (z (i, j), sum (v * w, { k }));
}

/* The product of two turned matrices, added to the result.  */
static void
turnedmatrices (builder_t &b, int64_t n, int64_t m, int64_t l)
{
    val_t x = arg (b, yo_f32, { l, n }), y = arg (b, yo_f32, { m, l });

    val_t z = arg (b, yo_f32, { n, m });

    val_t i = axis (b.f, n), j = axis (b.f, m);
    val_t k = axis (b.f, l);

    store (z (i, j), z (i, j) + sum (x (k, i) * y (j, k), { k }));
}

/* A product with one unknown length.  */
static void
onedynamic (builder_t &b, int64_t n, int64_t, int64_t)
{
    val_t x = arg (b, yo_f32, { n, 64 }), y = arg (b, yo_f32, { 64, 96 });

    val_t z = arg (b, yo_f32, { n, 96 });

    val_t i = axis (b.f, n), j = axis (b.f, 96);
    val_t k = axis (b.f, 64);

    store (z (i, j), sum (x (i, k) * y (k, j), { k }));
}

/* A matrix and its transpose times vectors.  */
static void
matvec (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_f32, { n, m }), y = arg (b, yo_f32, { m });

    val_t z = arg (b, yo_f32, { n }), w = arg (b, yo_f32, { m });

    val_t i = axis (b.f, n), j = axis (b.f, m);

    store (z (i), sum (x (i, j) * y (j), { j }));
    store (w (j), sum (x (i, j) * z (i), { i }));
}

/* Matrix products.  */
static void
products ()
{
    for (yo_type_t t : { yo_f32, yo_f64, yo_i32, yo_i8 })
        both ("product", matrices, usual, t);

    both ("turned product", turnedmatrices, usual);
    both ("one dynamic length", onedynamic, usual);
    both ("matrix and vector", matvec, usual);
}

/* A tensor with its dimensions in reverse order.  */
static void
transposition (builder_t &b, int64_t n, int64_t m, int64_t l)
{
    val_t x = arg (b, b.type, { n, m, l }), y = arg (b, b.type, { l, m, n });

    val_t i = axis (b.f, n), j = axis (b.f, m);
    val_t k = axis (b.f, l);

    store (y (k, j, i), x (i, j, k));
}

/* Transpositions of several types.  */
static void
turns ()
{
    for (yo_type_t t : { yo_u8, yo_f32, yo_f64 })
        both ("transposition", transposition, usual, t);
}

/* A large transposition.  */
static void
largeturn (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_f32, { m, n }), y = arg (b, yo_f32, { n, m });

    val_t i = axis (b.f, n), j = axis (b.f, m);

    store (y (i, j), x (j, i));
}

/* A large result of another type than the operand.  */
static void
largesum (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_u8, { n, m }), y = arg (b, yo_i32, { n, m });

    store (y, cast (x, yo_i32) * 3 + 1);
}

/* Results that are too large for the caches, in rows of whole lines or
   not.  */
static void
large ()
{
    both ("large transposition", largeturn,
          { { 2064, 2048, 1 },
            { 2048, 2057, 1 },
            { 4500, 1008, 1 },
            { 100, 96, 1 } });

    both ("large sum", largesum,
          { { 3001, 4096, 1 }, { 3000, 4099, 1 }, { 7, 64, 1 } });
}

/* Return element I of the memory P of small whole numbers.  */
static int
whole (const void *p, yo_type_t t, int64_t i)
{
    num_t v = load (p, t, i);
    int64_t integer = v.i;

    if (isreal (t))
        return v.f;

    return integer;
}

/* Products whose last blocks are not whole, against plain loops.  */
static void
edges ()
{
    static const lengths_t all[] = { { 13, 300, 200 },
                                     { 100, 100, 100 },
                                     { 131, 77, 301 },
                                     { 3, 5, 700 },
                                     { 200, 130, 129 } };

    for (const auto &[n, m, l] : all)
    {
        for (yo_type_t t : { yo_f32, yo_i8 })
        {
            yo_type_t to = t;

            if (t == yo_i8)
                to = yo_i32;

            void *x = numbers (t, n * l), *y = numbers (t, l * m);

            std::vector<int> want (n * m);

            for (int64_t i = 0; i < n; i++)
                for (int64_t k = 0; k < l; k++)
                    for (int64_t j = 0; j < m; j++)
                        want[i * m + j] += whole (x, t, i * l + k)
                                           * whole (y, t, k * m + j);

            for (bool isopen : { false, true })
            {
                /* The second kernel adds to its result.  */
                for (bool adds : { false, true })
                {
                    yo_kern_t *f = yo_kernel (ctx, nullptr);
                    int64_t a = n, b = m, c = l;

                    if (isopen)
                    {
                        a = yo_dyn (f);
                        b = yo_dyn (f);
                        c = yo_dyn (f);
                    }

                    val_t p = arg (f, t, { a, c }), q = arg (f, t, { c, b });

                    val_t z = arg (f, to, { a, b });

                    val_t i = axis (f, a), j = axis (f, b), h = axis (f, c);
                    val_t v = sum (cast (p (i, h), to) * cast (q (h, j), to),
                                   { h });

                    store (z (i, j), adds ? z (i, j) + v : v);

                    bufs_t bufs = { bufnew (ctx, t, { n, l }),
                                    bufnew (ctx, t, { l, m }),
                                    bufnew (ctx, to, { n, m }) };

                    CHECK (bufput (bufs[0], x) && bufput (bufs[1], y)
                           && !yo_buffill (bufs[2], 0));

                    for (int time = 0; time < 2; time++)
                        CHECK (launch (f, bufs));

                    std::vector<char> got (bufsize (bufs[2]));

                    CHECK (bufget (bufs[2], got.data ()));

                    bool good = true;

                    for (size_t e = 0; e < want.size (); e++)
                        good &= whole (got.data (), to, e)
                                == want[e] * (adds ? 2 : 1);

                    if (!CHECK (good))
                    {
                        long long u = n, w = m, r = l;

                        printf ("  %lld x %lld x %lld, dynamic %d, adds %d\n",
                                u, w, r, isopen, adds);
                    }
                }
            }
        }
    }
}

/* Return N random bits of one byte each.  */
static void *
randombits (int64_t n)
{
    void *p = allocate (bytes (yo_bool, n));

    for (int64_t i = 0; i < n; i++)
    {
        uint64_t bit = between (0, 1);

        save (p, yo_bool, i, { bit, 0 });
    }

    return p;
}

/* Products of bits whose sums do not end at a whole word.  */
static void
words ()
{
    constexpr int n = 130, m = 128;

    for (int l : { 64, 100, 700, 1000 })
    {
        void *a = randombits (n * l), *b = randombits (l * m);
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t p = arg (f, yo_bool, { n, l }), q = arg (f, yo_bool, { l, m });

        val_t z = arg (f, yo_i32, { n, m });

        val_t i = axis (f, n), j = axis (f, m), h = axis (f, l);

        store (z (i, j), sum (cast (p (i, h) & q (h, j), yo_i32), { h }));

        bufs_t bufs = { bufnew (ctx, yo_bool, { n, l }),
                        bufnew (ctx, yo_bool, { l, m }),
                        bufnew (ctx, yo_i32, { n, m }) };

        CHECK (bufput (bufs[0], a) && bufput (bufs[1], b));
        CHECK (launch (f, bufs));

        int got[n * m];

        CHECK (bufget (bufs[2], got));

        bool good = true;

        for (int r = 0; r < n; r++)
        {
            for (int c = 0; c < m; c++)
            {
                int want = 0;

                for (int t = 0; t < l; t++)
                    want += whole (a, yo_bool, r * l + t)
                            & whole (b, yo_bool, t * m + c);

                good &= got[r * m + c] == want;
            }
        }

        CHECK (good);
    }
}

/* The counts of the bytes of a matrix.  */
static void
histogram (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_u8, { n, m }), bins = arg (b, yo_i32, { 256 });

    val_t i = axis (b.f, n), j = axis (b.f, m);

    update (yo_op_add, bins (cast (x (i, j), yo_index)), bins.num (1));
}

/* Sums of numbers in groups.  */
static void
groups (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_u32, { n }), y = arg (b, yo_i32, { m });

    val_t i = axis (b.f, n);
    val_t at = cast (x (i), yo_index) % len (b.f, m);

    updateif (yo_op_add, at >= 0, y (at), cast (x (i), yo_i32));
}

/* Updates of elements.  */
static void
updates ()
{
    both ("histogram", histogram, usual);
    both ("sums of groups", groups, usual);
}

/* A loop with two variables that change each other.  */
static void
exchange (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_i32, { n, m });

    val_t v = var (b.f, yo_i32, { n, m });

    val_t w = var (b.f, yo_i32, { m, n });

    val_t i = axis (b.f, n), j = axis (b.f, m);

    store (v, x);

    val_t step = loop (b.f, 5);

    store (w (j, i), v (i, j) + cast (step, yo_i32));
    store (v (i, j), w (j, i) * v.num (3));
    yo_endloop (b.f);
    store (x, x + v);
}

/* A loop with an unknown end, and a condition after it.  */
static void
halving (builder_t &b, int64_t n, int64_t, int64_t)
{
    val_t x = arg (b, yo_i64, { n });

    val_t i = axis (b.f, n);

    store (x (i), x (i) & x.num (1023));
    whilst (reduce (yo_op_max, x (i), { i }) > 3);
    store (x, x >> x.num (1));
    yo_endloop (b.f);

    yo_if (b.f, eq (reduce (yo_op_max, x (i), { i }), x.num (3)).v);
    store (x (i), x (len (b.f, n) - i.num (1) - i) + x (i));
    yo_endif (b.f);
}

/* Memory that only the launch can place, in loops and in conditions.  */
static void
loops ()
{
    both ("exchange", exchange, usual);
    both ("while", halving, usual);
}

/* Elements of one and four bits.  */
static void
packed (builder_t &b, int64_t n, int64_t m, int64_t)
{
    val_t x = arg (b, yo_i32, { n, m }), y = arg (b, yo_bool, { n, m });

    val_t z = arg (b, yo_uint (4), { m, n }), s = arg (b, yo_i32, { n });

    val_t i = axis (b.f, n), j = axis (b.f, m);

    store (y (i, j), (x (i, j) > 0) ^ y (i, j));
    store (z (j, i), cast (x (i, j), yo_uint (4)));
    store (s (i), sum (cast (y (i, j), yo_i32), { j }));
}

/* Elements that are smaller than a byte.  */
static void
bits ()
{
    both ("bits", packed, usual);
}

/* Launch F with buffers of A and of B x C elements.  It has to work, or to
   fail with TEXT in the error.  */
static void
launched (yo_kern_t *f, int64_t a, int64_t b, int64_t c, const char *text)
{
    bool good
        = launch (f, { newbuf (yo_i32, { a }), newbuf (yo_i32, { b, c }) });

    if (!CHECK (text ? !good && strstr (yo_lasterr (), text) : good))
        printf ("  %s\n", yo_lasterr ());
}

typedef void mistake_t (yo_kern_t *f, int64_t n, val_t x);

/* Check that a kernel with the mistake of BUILD is refused.  */
static void
refused (const char *text, mistake_t *build)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    int64_t n = yo_dyn (f);

    build (f, n, arg (f, yo_i32, { n }));

    if (!CHECK (yo_compile (f) && strstr (yo_lasterr (), text)))
        printf ("  %s\n", yo_lasterr ());
}

/* A position beyond the end.  */
static void
beyond (yo_kern_t *f, int64_t n, val_t x)
{
    val_t i = axis (f, n);

    store (x (i + i.num (1)), x (i));
}

/* An axis of a length that cannot be.  */
static void
twice (yo_kern_t *f, int64_t n, val_t)
{
    axis (f, 2 * n);
}

/* A length that no argument has.  */
static void
unused (yo_kern_t *f, int64_t, val_t)
{
    yo_dyn (f);
}

/* Shapes that differ for some lengths.  */
static void
longer (yo_kern_t *f, int64_t n, val_t x)
{
    store (x, x + var (f, yo_i32, { n + 1 }));
}

/* What the launch or the builder has to refuse.  */
static void
mistakes ()
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    int64_t n = yo_dyn (f), m = yo_dyn (f);
    val_t x = arg (f, yo_i32, { n }), y = arg (f, yo_i32, { n + 1, m });

    val_t i = axis (f, n), j = axis (f, m);

    CHECK (x.count () == -1 && x.dim (0) == n && y.dim (1) == m);
    store (x (i), sum (x (j), { j }));

    launched (f, 4, 5, 1, nullptr);
    launched (f, 4, 4, 1, "should have 5");
    launched (f, 4, 1, 1, "too short");
    launched (f, 4, 5, 5, "reaches position 4 of a dimension of length 4");
    launched (f, 9, 10, 1, nullptr);

    /* The kernel can be saved like others.  */
    std::string all = tobytes (f);
    yo_kern_t *again = yo_kload (ctx, all.data (), all.size ());

    if (CHECK (again))
    {
        CHECK (launch (again,
                       { newbuf (yo_i32, { 3 }), newbuf (yo_i32, { 4, 1 }) }));

        CHECK (!launch (again,
                        { newbuf (yo_i32, { 3 }), newbuf (yo_i32, { 4, 9 }) }));
    }

    refused ("reaches position N0", beyond);
    refused ("positive", twice);
    refused ("no argument", unused);
    refused ("different shapes", longer);
}

MAIN (TEST (elements), TEST (parts), TEST (reductions), TEST (products),
      TEST (turns), TEST (large), TEST (edges), TEST (words), TEST (updates),
      TEST (loops), TEST (bits), TEST (mistakes))
