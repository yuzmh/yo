/* reduce.cc - Reductions.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* An operation and a type that go together.  */
static bool
goes (yo_binop_t Op, yo_type_t T)
{
    return !isReal (T) || Op < yo_op_and;
}

/* Return N elements for a reduction with OP that floats do without
   rounding.  */
static void *
input (yo_binop_t Op, yo_type_t T, int64_t N)
{
    void *P = some (T, N);

    for (int64_t I = 0; I < N && isReal (T); I++)
    {
        Num V = { 0, (long double)between (0, 1) };

        /* Large products and sums of small floats have too many digits.  */
        if (Op == yo_op_mul)
            V.F = between (0, 20) ? 1 : between (0, 1) ? 2 : -0.5;

        if (Op < yo_op_min)
            save (P, T, I, V);
    }

    return P;
}

/* All elements of a row become one.  */
static void
whole (yo_binop_t Op, yo_type_t T, int64_t N)
{
    fn K = Ctx->kernel ();
    val X = K.arg (T, { N }), Y = K.arg (T, {});

    val I = K.axis (N);
    void *A = input (Op, T, N), *Want = allocate (bytes (T, 1));
    buf B = makeBuffer (T, {}, nullptr), C = makeBuffer (T, { N }, A);
    Num Sum = load (A, T, 0);

    store (Y, reduce (Op, X (I), { I }));

    for (int64_t J = 1; J < N; J++)
        Sum = computeBinary (Op, T, Sum, load (A, T, J));

    save (Want, T, 0, Sum);

    /* The order of the two zeros is not defined.  */
    if (!RUN (K, C, B) || !NEAR (B, T, 1, Want, isReal (T) ? 1e-300 : 0))
        printf ("  operation %d of %lld elements of type 0x%x\n", int (Op),
                (long long)N, T);

    B.free ();
    C.free ();
}

static void
kinds ()
{
    static const yo_type_t Types[]
        = { yo_bool, yo_i8,  yo_u8,  yo_i16, yo_i32,
            yo_u32,  yo_i64, yo_f16, yo_f32, yo_f64 };

    for (int Number = int (yo_op_add); Number <= int (yo_op_xor); Number++)
    {
        yo_binop_t Op = yo_binop_t (Number);

        for (size_t I = 0; I < std::size (Types); I++)
        {
            if (goes (Op, Types[I]))
                whole (Op, Types[I], Types[I] == yo_f16 ? 203 : 1003);
        }
    }
}

static void
sizes ()
{
    static const int64_t All[] = { 1,  2,  3,  7,  8,   9,   15,  16,   17,
                                   31, 33, 64, 65, 127, 129, 255, 4095, 4097 };

    for (size_t I = 0; I < std::size (All); I++)
    {
        whole (yo_op_add, yo_f32, All[I]);
        whole (yo_op_min, yo_i16, All[I]);
    }
}

/* Large ones run on several threads.  */
static void
large ()
{
    static const int64_t All[]
        = { (1 << 17) - 1, 1 << 17, (1 << 17) + 1, 1000003 };

    for (size_t I = 0; I < std::size (All); I++)
    {
        whole (yo_op_add, yo_f32, All[I]);
        whole (yo_op_add, yo_i64, All[I]);
        whole (yo_op_xor, yo_u8, All[I]);
        whole (yo_op_max, yo_f64, All[I]);
    }
}

/* Each set of the axes of a tensor with three dimensions.  */
static void
axes (int Set, const int64_t Dims[3])
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { Dims, 3 }), I[3], In[3], Out[3], V, Y;
    int64_t N = product ({ Dims, 3 }), Kept[3], M;
    int NumIns = 0, NumOuts = 0;
    float *A = some (yo_f32, N), *Want;
    buf B;

    for (int D = 0; D < 3; D++)
    {
        I[D] = K.axis (Dims[D]);

        if (Set >> D & 1)
        {
            In[NumIns++] = I[D];
        }
        else
        {
            Kept[NumOuts] = Dims[D];
            Out[NumOuts++] = I[D];
        }
    }

    M = product ({ Kept, size_t (NumOuts) });

    Want = allocate (bytes (yo_f32, M));

    Y = K.arg (yo_f32, { Kept, size_t (NumOuts) });

    B = makeBuffer (yo_f32, { Kept, size_t (NumOuts) }, nullptr);
    V = reduce (yo_op_add, X (I[0], I[1], I[2]), { In, size_t (NumIns) });

    store (NumOuts ? Y.get (ids ({ Out, size_t (NumOuts) })) : Y, V);

    for (int64_t E = 0; E < N; E++)
    {
        int64_t At[3]
            = { E / Dims[2] / Dims[1], E / Dims[2] % Dims[1], E % Dims[2] };

        int64_t Place = 0;

        for (int D = 0; D < 3; D++)
            Place = Set >> D & 1 ? Place : Place * Dims[D] + At[D];

        Want[Place] += A[E];
    }

    if (!RUN (K, makeBuffer (yo_f32, { Dims, 3 }, A), B)
        || !NEAR (B, yo_f32, M, Want, 1e-300))
        printf ("  axes %d of %lld x %lld x %lld\n", Set, (long long)Dims[0],
                (long long)Dims[1], (long long)Dims[2]);
}

static void
several ()
{
    static const int64_t Shapes[][3]
        = { { 3, 5, 7 }, { 16, 8, 32 }, { 33, 1, 17 }, { 61, 40, 53 } };

    for (size_t S = 0; S < std::size (Shapes); S++)
    {
        for (int Set = 1; Set < 8; Set++)
            axes (Set, Shapes[S]);
    }
}

/* A reduction inside of another, used twice: the variance of rows.  */
static void
nested ()
{
    constexpr int SizeM = 14, SizeN = 64;
    fn K = Ctx->kernel ();
    val X = K.arg (yo_f64, { SizeM, SizeN });

    val Y = K.arg (yo_f64, { SizeM });

    val I = K.axis (SizeM), J = K.axis (SizeN), V = X (I, J);
    val N = X.num (SizeN), Mean = div (reduce (yo_op_add, V, { J }), N);
    val Far = sub (V, Mean);
    double (*A)[SizeN] = some (yo_f64, SizeM * SizeN), Want[SizeM];
    buf B = makeBuffer (yo_f64, { SizeM }, nullptr);

    store (Y (I), div (reduce (yo_op_add, mul (Far, Far), { J }), N));

    for (int P = 0; P < SizeM; P++)
    {
        double Sum = 0, Squares = 0;

        for (int Q = 0; Q < SizeN; Q++)
            Sum += A[P][Q];

        for (int Q = 0; Q < SizeN; Q++)
            Squares += (A[P][Q] - Sum / SizeN) * (A[P][Q] - Sum / SizeN);

        Want[P] = Squares / SizeN;
    }

    if (RUN (K, makeBuffer (yo_f64, { SizeM, SizeN }, A), B))
        NEAR (B, yo_f64, SizeM, Want, 1e-14);
}

/* A number that does not depend on the axis counts for each index.  */
static void
unused ()
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { 6 });

    val Y = K.arg (yo_i32, {});

    val Z = K.arg (yo_i32, { 6 }), I = K.axis (6);
    val J = K.axis (10);
    int32_t A[6] = { 1, -2, 3, 4, 5, 6 }, All = 0, Each[6];
    buf B = makeBuffer (yo_i32, {}, nullptr);
    buf C = makeBuffer (yo_i32, { 6 }, nullptr);

    store (Y, reduce (yo_op_add, X (I), { I, J }));
    store (Z (I), reduce (yo_op_add, X (I), { J }));

    for (int E = 0; E < 6; E++)
    {
        All += 10 * A[E];
        Each[E] = 10 * A[E];
    }

    if (RUN (K, makeBuffer (yo_i32, { 6 }, A), B, C))
    {
        EXPECT (B, yo_i32, 1, &All);
        EXPECT (C, yo_i32, 6, Each);
    }
}

/* NaN in one element goes to the minimum and the maximum.  */
static void
nans ()
{
    enum
    {
        SizeN = 77
    };

    for (int At = 0; At < SizeN; At += 19)
    {
        fn K = Ctx->kernel ();
        val X = K.arg (yo_f32, { SizeN }), I = K.axis (SizeN);
        val Y = K.arg (yo_f32, {});

        val Z = K.arg (yo_f32, {});

        float *A = some (yo_f32, SizeN), Want = NAN;
        buf B = makeBuffer (yo_f32, {}, nullptr);
        buf C = makeBuffer (yo_f32, {}, nullptr);

        A[At] = NAN;
        store (Y, reduce (yo_op_min, X (I), { I }));
        store (Z, reduce (yo_op_max, X (I), { I }));

        if (RUN (K, makeBuffer (yo_f32, { SizeN }, A), B, C))
        {
            EXPECT (B, yo_f32, 1, &Want);
            EXPECT (C, yo_f32, 1, &Want);
        }
    }
}

/* The position of the largest element, by two reductions.  */
static void
argMax ()
{
    enum
    {
        SizeN = 501
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { SizeN }), I = K.axis (SizeN);
    val Y = K.arg (yo_index, {}), V = X (I);
    val Most = reduce (yo_op_max, V, { I }), N = cast (I, yo_i64);
    val At = select (eq (V, Most), N, N.num (SizeN));
    float *A = some (yo_f32, SizeN);
    int64_t Want = 0;
    buf B = makeBuffer (yo_index, {}, nullptr);

    store (Y, cast (reduce (yo_op_min, At, { I }), yo_index));

    for (int E = 0; E < SizeN; E++)
        Want = A[E] > A[Want] ? E : Want;

    if (RUN (K, makeBuffer (yo_f32, { SizeN }, A), B))
        EXPECT (B, yo_index, 1, &Want);
}

/* Sums of the position itself, which pieces and lanes have to keep.  */
static void
positions ()
{
    for (bool IsOpen : { false, true })
    {
        for (int64_t N : { 1, 40, 700, 9001, 300007 })
        {
            constexpr int64_t Rows = 3;
            fn K = Ctx->kernel ();
            int64_t Size = IsOpen ? K.dyn () : N;
            val X = K.arg (yo_i32, { Rows, Size });

            val Out = K.arg (yo_i64, { Rows });

            val R = K.axis (Rows), I = K.axis (Size);
            val Weight = add (mul (I, I.num (5)), R);
            store (Out (R),
                   sum (mul (cast (X (R, I), yo_i64), cast (Weight, yo_i64)),
                        { I }));

            std::vector<int32_t> Data (size_t (Rows * N));
            std::vector<int64_t> Want (Rows), Got (Rows);

            for (int64_t J = 0; J < Rows * N; ++J)
            {
                Data[size_t (J)] = int32_t (getRandom () % 2001) - 1000;
                Want[size_t (J / N)] += Data[size_t (J)] * (J % N * 5 + J / N);
            }

            buf A = makeBuffer (yo_i32, { Rows, N }, Data.data ());
            buf B = Ctx->bufnew (yo_i64, { Rows });

            CHECK (K.launch ({ A, B }) && B.read (Got.data ()));
            CHECK (Got == Want);
        }
    }
}

/* The logarithm of a sum of exponentials, with axes of a single element
   left.  A loop that computes several values then has some that nobody
   needs.  */
static void
singles ()
{
    constexpr int64_t N = 100;
    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { N }), Out = K.arg (yo_f32);
    val I = K.axis (N), J = K.axis (1), Zero = K.num (yo_index, 0);
    val Top = bind (reduce (yo_op_max, X (I), { I }), { J });

    val E = bind (exp (X (I) - Top (Zero)), { I });

    val Sum = log (bind (sum (E (I), { I }), { J })) + Top;
    store (Out, reduce (yo_op_max, Sum (J), { J }));

    std::vector<float> Data (N);
    double Want = 0;

    for (float &V : Data)
    {
        V = float (getRandom () % 1000) / 100;
        Want += std::exp (double (V));
    }

    buf A = makeBuffer (yo_f32, { N }, Data.data ());
    buf B = Ctx->bufnew (yo_f32, {});

    float Got = 0;
    CHECK (K.launch ({ A, B }) && B.read (&Got));
    CHECK (std::fabs (Got - std::log (Want)) < 1e-4);
}

MAIN (TEST (positions), TEST (kinds), TEST (sizes), TEST (large),
      TEST (several), TEST (nested), TEST (unused), TEST (nans), TEST (argMax),
      TEST (singles))
