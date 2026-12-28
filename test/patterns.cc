/* patterns.cc - What the compiler treats specially.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The compiler has loops of its own for these.  Sizes are chosen so that
   tiles do not fit, and so that some kernels are too small for them.  */

#include "test.h"
#include <array>
#include <limits>
#include <vector>

/* The softmax of M rows of N numbers, also into the memory of the input.  */
static void
softmax (int64_t M, int64_t N, bool InPlace)
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { M, N });

    val Y = InPlace ? X : K.arg (yo_f32, { M, N });

    val I = K.axis (M), J = K.axis (N), V = X (I, J);
    val E = exp (sub (V, reduce (yo_op_max, V, { J })));
    float *A = some (yo_f32, M * N), *Want = allocate (bytes (yo_f32, M * N));
    store (Y (I, J), div (E, reduce (yo_op_add, E, { J })));

    for (int64_t P = 0; P < M; ++P)
    {
        double Most = -HUGE_VAL, Sum = 0;

        for (int64_t Q = 0; Q < N; ++Q)
        {
            A[P * N + Q] *= 0.01f;
            Most = std::fmax (Most, A[P * N + Q]);
        }

        for (int64_t Q = 0; Q < N; ++Q)
            Sum += std::exp (A[P * N + Q] - Most);

        for (int64_t Q = 0; Q < N; ++Q)
            Want[P * N + Q] = float (std::exp (A[P * N + Q] - Most) / Sum);
    }

    buf In = makeBuffer (yo_f32, { M, N }, A);
    buf Out = InPlace ? In : makeBuffer (yo_f32, { M, N }, nullptr);
    bool Good = InPlace ? RUN (K, In) : RUN (K, In, Out);

    if (!Good || !NEAR (Out, yo_f32, M * N, Want, 1e-5))
        printf ("  %lld x %lld, in place %d\n", (long long)M, (long long)N,
                InPlace);
}

static void
softmaxes ()
{
    for (bool InPlace : { false, true })
    {
        softmax (1, 100, InPlace);
        softmax (15, 33, InPlace);
        softmax (16, 1, InPlace);
        softmax (67, 129, InPlace);
        softmax (300, 1000, InPlace);
        softmax (20, 5000, InPlace);
    }
}

/* Rows of a tensor with three dimensions, less their mean and divided by
   their deviation, and the sum of the squares.  */
static void
normalize ()
{
    constexpr int SizeL = 7, SizeM = 5, SizeN = 41,
                  Size = SizeL * SizeM * SizeN;

    fn K = Ctx->kernel ();
    val X = K.arg (yo_f64, { SizeL, SizeM, SizeN });

    val Y = K.arg (yo_f64, { SizeL, SizeM, SizeN });

    val Z = K.arg (yo_f64, { SizeL, SizeM });

    val H = K.axis (SizeL), I = K.axis (SizeM);
    val J = K.axis (SizeN), V = X (H, I, J);
    val D = V - reduce (yo_op_add, V, { J }) / double (SizeN);
    val Squares = reduce (yo_op_add, D * D, { J });

    store (Y (H, I, J), D / sqrt (Squares / double (SizeN) + 1.0));
    store (Z (H, I), Squares);

    double *A = some (yo_f64, Size), *Want = allocate (bytes (yo_f64, Size));
    double Sums[SizeL * SizeM] = {};

    for (int P = 0; P < SizeL * SizeM; ++P)
    {
        double Mean = 0;

        for (int Q = 0; Q < SizeN; ++Q)
            Mean += A[P * SizeN + Q] / SizeN;

        for (int Q = 0; Q < SizeN; ++Q)
            Sums[P] += std::pow (A[P * SizeN + Q] - Mean, 2);

        for (int Q = 0; Q < SizeN; ++Q)
            Want[P * SizeN + Q]
                = (A[P * SizeN + Q] - Mean) / std::sqrt (Sums[P] / SizeN + 1);
    }

    buf B = makeBuffer (yo_f64, { SizeL, SizeM, SizeN }, nullptr);
    buf C = makeBuffer (yo_f64, { SizeL, SizeM }, nullptr);

    if (RUN (K, makeBuffer (yo_f64, { SizeL, SizeM, SizeN }, A), B, C))
    {
        NEAR (B, yo_f64, Size, Want, 1e-9);
        NEAR (C, yo_f64, SizeL * SizeM, Sums, 1e-9);
    }
}

/* A matrix times a vector.  */
static void
matVec (yo_type_t T, int64_t M, int64_t N)
{
    fn K = Ctx->kernel ();
    val A = K.arg (T, { M, N }), X = K.arg (T, { N });

    val Y = K.arg (T, { M });

    val I = K.axis (M), J = K.axis (N);
    store (Y (I), sum (A (I, J) * X (J), { J }));

    void *P = some (T, M * N), *Q = some (T, N),
         *Want = allocate (bytes (T, M));

    for (int64_t R = 0; R < M; ++R)
    {
        Num Sum = { 0, 0 };

        for (int64_t C = 0; C < N; ++C)
            Sum = computeBinary (yo_op_add, T, Sum,
                                 computeBinary (yo_op_mul, T,
                                                load (P, T, R * N + C),
                                                load (Q, T, C)));

        save (Want, T, R, Sum);
    }

    buf B = makeBuffer (T, { M }, nullptr);

    if (!RUN (K, makeBuffer (T, { M, N }, P), makeBuffer (T, { N }, Q), B)
        || !NEAR (B, T, M, Want, isReal (T) ? 1e-3 : 0))
        printf ("  %lld x %lld of type 0x%x\n", (long long)M, (long long)N, T);
}

static void
matVecs ()
{
    for (yo_type_t T : { yo_f32, yo_f64, yo_i32, yo_u8 })
    {
        for (int64_t M : { 1, 4, 7, 130 })
        {
            for (int64_t N : { 31, 32, 45, 300 })
                matVec (T, M, N);
        }
    }
}

/* A stencil in a box, so that only the border is copied in each iteration.  */
static void
border (int64_t Steps)
{
    enum
    {
        SizeL = 9,
        SizeM = 12,
        SizeN = 31,
        Size = SizeL * SizeM * SizeN
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeL, SizeM, SizeN });

    K.loop (Steps,
            [&] (val)
            {
                val H = K.axis (SizeL - 3), I = K.axis (SizeM - 2);
                val J = K.axis (SizeN - 5);
                store (X (H + 1, I + 2, J + 3),
                       X (H, I, J) + X (H + 3, I + 1, J + 5) * 3);
            });

    std::vector<int32_t> Now (Size), Next;
    void *A = some (yo_i32, Size);
    memcpy (Now.data (), A, sizeof (int32_t) * Size);
    auto At = [&] (std::vector<int32_t> &V, int H, int I, int J) -> int32_t &
    {
        return V[size_t ((H * SizeM + I) * SizeN + J)];
    };

    for (int64_t Step = 0; Step < Steps; ++Step)
    {
        Next = Now;

        for (int H = 0; H < SizeL - 3; ++H)
            for (int I = 0; I < SizeM - 2; ++I)
                for (int J = 0; J < SizeN - 5; ++J)
                    At (Next, H + 1, I + 2, J + 3) = int32_t (
                        uint32_t (At (Now, H, I, J))
                        + 3 * uint32_t (At (Now, H + 3, I + 1, J + 5)));

        Now = Next;
    }

    buf B = makeBuffer (yo_i32, { SizeL, SizeM, SizeN }, A);

    if (!RUN (K, B) || !EXPECT (B, yo_i32, Size, Now.data ()))
        printf ("  %lld steps\n", (long long)Steps);
}

static void
borders ()
{
    for (int64_t Steps : { 1, 2, 5 })
        border (Steps);
}

/* Many updates of few elements, with two axes and something left over.  */
static void
manyUpdates (yo_binop_t Op, yo_type_t T)
{
    enum
    {
        SizeM = 1003,
        SizeN = 101,
        Size = SizeM * SizeN,
        Bins = 13
    };

    fn K = Ctx->kernel ();
    val X = K.arg (T, { SizeM, SizeN }), Y = K.arg (T, { 2, Bins });

    val I = K.axis (SizeM), J = K.axis (SizeN);
    update (Op, Y (rem (I, I.num (2)), rem (I + J, I.num (Bins))), X (I, J));

    void *A = some (T, Size), *Want = some (T, 2 * Bins);

    if (isReal (T))
        for (int E = 0; E < Size; ++E)
            save (A, T, E, Num{ 0, (long double)between (-50, 50) });

    buf B = makeBuffer (T, { 2, Bins }, Want);

    for (int P = 0; P < SizeM; ++P)
    {
        for (int Q = 0; Q < SizeN; ++Q)
        {
            int At = P % 2 * Bins + (P + Q) % Bins;
            save (Want, T, At,
                  computeBinary (Op, T, load (Want, T, At),
                                 load (A, T, P * SizeN + Q)));
        }
    }

    if (!RUN (K, makeBuffer (T, { SizeM, SizeN }, A), B)
        || !NEAR (B, T, 2 * Bins, Want, isReal (T) ? 1e-3 : 0))
        printf ("  operation %d on type 0x%x\n", int (Op), T);
}

static void
updates ()
{
    for (yo_binop_t Op : { yo_op_add, yo_op_min, yo_op_max })
    {
        for (yo_type_t T : { yo_f32, yo_f64, yo_i32, yo_u8, yo_i64 })
            manyUpdates (Op, T);
    }

    manyUpdates (yo_op_mul, yo_i32);
    manyUpdates (yo_op_xor, yo_u16);
}

/* The largest and smallest number of rows, which may have a NaN.  */
static void
extremes ()
{
    enum
    {
        SizeM = 40,
        SizeN = 77
    };

    for (yo_type_t T : { yo_f32, yo_f64 })
    {
        for (yo_binop_t Op : { yo_op_max, yo_op_min })
        {
            fn K = Ctx->kernel ();
            val X = K.arg (T, { SizeM, SizeN });

            val Y = K.arg (T, { SizeM });

            val I = K.axis (SizeM), J = K.axis (SizeN);
            store (Y (I), reduce (Op, X (I, J), { J }));

            void *A = some (T, SizeM * SizeN),
                 *Want = allocate (bytes (T, SizeM));

            for (int P = 0; P < SizeM; P += 3)
                save (A, T, P * SizeN + between (0, SizeN - 1), Num{ 0, NAN });

            for (int P = 0; P < SizeM; ++P)
            {
                Num Best = load (A, T, P * SizeN);

                for (int Q = 1; Q < SizeN; ++Q)
                    Best = computeBinary (Op, T, Best,
                                          load (A, T, P * SizeN + Q));

                save (Want, T, P, Best);
            }

            buf B = makeBuffer (T, { SizeM }, nullptr);

            if (RUN (K, makeBuffer (T, { SizeM, SizeN }, A), B))
                EXPECT (B, T, SizeM, Want);
        }
    }
}

/* Products of matrices with single bits.  TURNED says whether the sum runs
   along the rows of B, and FLIP counts equal bits.  */
static void
bitProduct (yo_type_t To, int64_t M, int64_t Z, int64_t N, bool Turned,
            bool Flip)
{
    fn K = Ctx->kernel ();
    val A = K.arg (yo_bool, { M, Z });

    val B = K.arg (yo_bool, { Turned ? N : Z, Turned ? Z : N });

    val C = K.arg (To, { M, N });

    val I = K.axis (M), J = K.axis (N), L = K.axis (Z);
    val X = A (I, L), Y = Turned ? B (J, L) : B (L, J);
    val V = Flip ? cast (bnot (bxor (X, Y)), To) : cast (X, To) * cast (Y, To);
    store (C (I, J), sum (V, { L }));

    void *P = some (yo_bool, M * Z), *Q = some (yo_bool, N * Z);
    void *Want = allocate (bytes (To, M * N));

    for (int64_t R = 0; R < M; ++R)
    {
        for (int64_t S = 0; S < N; ++S)
        {
            uint64_t Sum = 0;

            for (int64_t T = 0; T < Z; ++T)
            {
                bool E = load (P, yo_bool, R * Z + T).I & 1;
                bool F
                    = load (Q, yo_bool, Turned ? S * Z + T : T * N + S).I & 1;

                Sum += Flip ? E == F : E && F;
            }

            save (Want, To, R * N + S, Num{ Sum, 0 });
        }
    }

    buf Out = makeBuffer (To, { M, N }, nullptr);

    if (!RUN (K, makeBuffer (yo_bool, { M, Z }, P),
              makeBuffer (yo_bool, { Turned ? N : Z, Turned ? Z : N }, Q), Out)
        || !EXPECT (Out, To, M * N, Want))
        printf ("  %lld x %lld x %lld, turned %d, flip %d, type 0x%x\n",
                (long long)M, (long long)Z, (long long)N, Turned, Flip, To);
}

static void
bitProducts ()
{
    for (bool Turned : { false, true })
    {
        for (bool Flip : { false, true })
        {
            bitProduct (yo_u32, 17, 128, 64, Turned, Flip);
            bitProduct (yo_u32, 40, 2048, 128, Turned, Flip);
            bitProduct (yo_u8, 9, 64, 192, Turned, Flip);
            bitProduct (yo_u64, 12, 192, 65, Turned, Flip);
            bitProduct (yo_u32, 64, 100, 64, Turned, Flip);
            bitProduct (yo_u32, 33, 50, 128, Turned, Flip);
        }
    }
}

/* Bits that come from numbers, and choose between numbers.  */
static void
masks (yo_type_t T, int64_t M, int64_t N)
{
    fn K = Ctx->kernel ();
    val X = K.arg (T, { M, N }), Y = K.arg (T, { M, N });

    val Less = K.arg (yo_bool, { M, N }), Z = K.arg (T, { M, N });

    val I = K.axis (M), J = K.axis (N);
    val Old = Less (I, J);
    store (Z (I, J), select (Old, X (I, J), Y (I, J)));
    store (Less (I, J), lt (X (I, J), Y (I, J)));

    int64_t Size = M * N;
    void *A = some (T, Size), *B = some (T, Size), *C = some (yo_bool, Size);
    void *WantLess = allocate (bytes (yo_bool, Size)),
         *WantZ = allocate (bytes (T, Size));

    for (int64_t E = 0; E < Size; ++E)
    {
        save (WantZ, T, E, load ((load (C, yo_bool, E).I & 1) ? A : B, T, E));
        save (WantLess, yo_bool, E,
              computeBinary (yo_op_lt, T, load (A, T, E), load (B, T, E)));
    }

    buf Bits = makeBuffer (yo_bool, { M, N }, C),
        Out = makeBuffer (T, { M, N }, nullptr);

    if (!RUN (K, makeBuffer (T, { M, N }, A), makeBuffer (T, { M, N }, B), Bits,
              Out)
        || !EXPECT (Bits, yo_bool, Size, WantLess)
        || !EXPECT (Out, T, Size, WantZ))
        printf ("  %lld x %lld of type 0x%x\n", (long long)M, (long long)N, T);
}

static void
allMasks ()
{
    for (yo_type_t T : { yo_f32, yo_f64, yo_i8, yo_u16, yo_i64 })
    {
        for (int64_t N : { 40, 64, 77, 200, 1000, 70001 })
            masks (T, 1, N);

        for (int64_t N : { 64, 72, 77, 136 })
            masks (T, 5, N);
    }
}

/* Products so large that one operand is copied to panels.  TURNED says
   whether the sum runs along the rows of B, and MORE adds a bias.  */
static void
largeProduct (yo_type_t T, yo_type_t To, int64_t M, int64_t Z, int64_t N,
              bool Turned, bool More)
{
    fn K = Ctx->kernel ();
    val A = K.arg (T, { M, Z });

    val B = K.arg (T, { Turned ? N : Z, Turned ? Z : N });

    val C = K.arg (To, { M, N }), D = K.arg (To, { N });

    val I = K.axis (M), J = K.axis (N), L = K.axis (Z);
    val Y = Turned ? B (J, L) : B (L, J);
    val V = sum (cast (A (I, L), To) * cast (Y, To), { L });

    store (C (I, J), More ? max (V + D (J), V.num (0)) : V);

    /* Small whole numbers, whose sums have no error.  */
    std::vector<int> P (size_t (M * Z)), Q (size_t (N * Z)), R (size_t (N * M));
    void *X = allocate (bytes (T, M * Z)), *W = allocate (bytes (T, N * Z));
    void *Bias = allocate (bytes (To, N)), *Want = allocate (bytes (To, M * N));
    auto Set = [] (void *To, yo_type_t T, int64_t I, int64_t V)
    {
        save (To, T, I, Num{ uint64_t (V), (long double)V });
    };

    for (int64_t E = 0; E < M * Z; ++E)
        Set (X, T, E, P[size_t (E)] = int (between (-9, 9)));

    for (int64_t E = 0; E < N * Z; ++E)
        Set (W, T, E, Q[size_t (E)] = int (between (-9, 9)));

    for (int64_t E = 0; E < N; ++E)
        Set (Bias, To, E, E % 7 - 3);

    for (int64_t E = 0; E < M; ++E)
    {
        int *Row = &R[size_t (E * N)];

        for (int64_t F = 0; F < Z; ++F)
        {
            for (int64_t G = 0; G < N; ++G)
                Row[G] += P[size_t (E * Z + F)]
                          * Q[size_t (Turned ? G * Z + F : F * N + G)];
        }

        for (int64_t G = 0; G < N; ++G)
            Set (Want, To, E * N + G,
                 More ? std::max<int64_t> (Row[G] + G % 7 - 3, 0) : Row[G]);
    }

    buf Out = makeBuffer (To, { M, N }, nullptr);

    if (!RUN (K, makeBuffer (T, { M, Z }, X),
              makeBuffer (T, { Turned ? N : Z, Turned ? Z : N }, W), Out,
              makeBuffer (To, { N }, Bias))
        || !EXPECT (Out, To, M * N, Want))
        printf ("  %lld x %lld x %lld, turned %d, more %d, type 0x%x\n",
                (long long)M, (long long)Z, (long long)N, Turned, More, T);
}

static void
largeProducts ()
{
    for (bool Turned : { false, true })
    {
        for (bool More : { false, true })
        {
            largeProduct (yo_f32, yo_f32, 300, 700, 512, Turned, More);
            largeProduct (yo_f32, yo_f32, 257, 256, 1040, Turned, More);
            largeProduct (yo_f64, yo_f64, 256, 515, 264, Turned, More);
        }
    }

    largeProduct (yo_i8, yo_i32, 259, 1025, 1040, false, false);
    largeProduct (yo_f32, yo_f32, 1001, 1100, 272, false, false);
}

/* The products of an attention: the weights have two dimensions for the
   results, or for the sum.  */
static void
headProducts ()
{
    enum
    {
        M = 260,
        D = 512,
        H = 4,
        E = 128,
        Size = D * H * E
    };

    for (bool Joins : { false, true })
    {
        fn K = Ctx->kernel ();
        val A = Joins ? K.arg (yo_f32, { M, H, E }) : K.arg (yo_f32, { M, D });

        val W
            = Joins ? K.arg (yo_f32, { H, E, D }) : K.arg (yo_f32, { D, H, E });

        val C = Joins ? K.arg (yo_f32, { M, D }) : K.arg (yo_f32, { M, H, E });

        val I = K.axis (M), J = K.axis (D);
        val G = K.axis (H), F = K.axis (E);

        if (Joins)
            store (C (I, J),
                   sum (max (A (I, G, F), A.num (0)) * W (G, F, J), { G, F }));
        else
            store (C (I, G, F), sum (A (I, J) * W (J, G, F), { J }));

        /* Both are the product of an M x D and a D x D matrix.  */
        static_assert (H * E == D);
        float *X = static_cast<float *> (allocate (bytes (yo_f32, M * D)));
        float *Y = static_cast<float *> (allocate (bytes (yo_f32, Size)));
        float *Want = static_cast<float *> (allocate (bytes (yo_f32, M * D)));

        for (int64_t P = 0; P < M * D; ++P)
            X[P] = float (between (-9, 9));

        for (int64_t P = 0; P < Size; ++P)
            Y[P] = float (between (-9, 9));

        for (int64_t P = 0; P < M; ++P)
        {
            for (int64_t Q = 0; Q < D; ++Q)
            {
                float V = X[P * D + Q];

                if (Joins && V < 0)
                    continue;

                for (int64_t R = 0; R < D; ++R)
                    Want[P * D + R] += V * Y[Q * D + R];
            }
        }

        buf Out = Joins ? makeBuffer (yo_f32, { M, D }, nullptr)
                        : makeBuffer (yo_f32, { M, H, E }, nullptr);

        buf In = Joins ? makeBuffer (yo_f32, { M, H, E }, X)
                       : makeBuffer (yo_f32, { M, D }, X);

        buf Weights = Joins ? makeBuffer (yo_f32, { H, E, D }, Y)
                            : makeBuffer (yo_f32, { D, H, E }, Y);

        if (RUN (K, In, Weights, Out))
            EXPECT (Out, yo_f32, M * D, Want);
    }
}

/* Transpositions in squares, whose sizes are no multiples of a cache line.  */
template <class T>
static void
turn (yo_type_t Ty, int64_t M, int64_t N)
{
    fn K = Ctx->kernel ();
    val A = K.arg (Ty, { M, N }), C = K.arg (Ty, { N, M });

    val I = K.axis (M), J = K.axis (N);
    store (C (J, I), A (I, J));
    T *X = static_cast<T *> (allocate (bytes (Ty, M * N)));
    T *Want = static_cast<T *> (allocate (bytes (Ty, M * N)));

    for (int64_t P = 0; P < M; ++P)
    {
        for (int64_t Q = 0; Q < N; ++Q)
            Want[Q * M + P] = X[P * N + Q] = T ((P * 31 + Q * 7) % 251);
    }

    buf Out = makeBuffer (Ty, { N, M }, nullptr);

    if (!RUN (K, makeBuffer (Ty, { M, N }, X), Out)
        || !EXPECT (Out, Ty, M * N, Want))
        printf ("  %lld x %lld\n", (long long)M, (long long)N);
}

static void
turns ()
{
    turn<float> (yo_f32, 1003, 1201);
    turn<float> (yo_f32, 1024, 33);
    turn<float> (yo_f32, 40, 1027);
    turn<double> (yo_f64, 777, 600);
    turn<uint8_t> (yo_u8, 1001, 131);
    turn<uint8_t> (yo_u8, 640, 1000);
    turn<uint16_t> (yo_u16, 517, 523);
}

/* A launch with the buffers of the last one skips the checks.  It must not
   use memory that is gone, or miss that a buffer changed.  */
static void
launchAgain ()
{
    enum
    {
        N = 5000
    };

    fn K = Ctx->kernel (), Big = Ctx->kernel ();
    val A = K.arg (yo_i32, { N }), C = K.arg (yo_i32, { N });

    val I = K.axis (N);
    store (C (I), A (I) + A.num (1));

    /* Its temporary values need more memory than those before.  */
    val D = Big.arg (yo_i32, { N }), E = Big.arg (yo_i32, { N });

    val J = Big.axis (N), L = Big.axis (N);
    val T = bind (D (J) * D.num (3), { J });

    store (E (L), T (L) + T (L.num (N - 1) - L));

    std::vector<int32_t> X (N), Want (N), Twice (N);

    for (int Round = 0; Round < 4; ++Round)
    {
        for (int P = 0; P < N; ++P)
            X[size_t (P)] = P * (Round + 1),
                     Want[size_t (P)] = P * (Round + 1) + 1;

        for (int P = 0; P < N; ++P)
            Twice[size_t (P)] = 3 * (X[size_t (P)] + X[size_t (N - 1 - P)]);

        buf In = makeBuffer (yo_i32, { N }, X.data ());
        buf Out = makeBuffer (yo_i32, { N }, nullptr);
        buf Other = makeBuffer (yo_i32, { N }, nullptr);

        for (int Time = 0; Time < 3; ++Time)
        {
            if (RUN (K, In, Out))
                EXPECT (Out, yo_i32, N, Want.data ());

            if (RUN (Big, In, Other))
                EXPECT (Other, yo_i32, N, Twice.data ());
        }

        /* These are errors, also right after a launch that worked.  */
        CHECK (!K.launch ({ In, In }));
        CHECK (!K.launch ({ In }));

        if (RUN (K, In, Out))
            EXPECT (Out, yo_i32, N, Want.data ());

        In.free (), Out.free (), Other.free ();
    }
}

/* The product of an M x Z matrix of S and a Z x N matrix of T, whose sums
   have 32 bits.  The numbers are often the largest and the smallest ones.  */
template <class S, class T>
static void
smallProduct (yo_type_t A, yo_type_t B, int64_t M, int64_t Z, int64_t N)
{
    fn K = Ctx->kernel ();
    val X = K.arg (A, { M, Z }), Y = K.arg (B, { Z, N });

    val C = K.arg (yo_i32, { M, N });

    val I = K.axis (M), J = K.axis (N), L = K.axis (Z);
    store (C (I, J),
           sum (cast (X (I, L), yo_i32) * cast (Y (L, J), yo_i32), { L }));

    std::vector<S> P (size_t (M * Z));
    std::vector<T> Q (size_t (Z * N));
    std::vector<uint32_t> Want (size_t (M * N));
    auto Fill = [] (auto &All)
    {
        using E = std::numeric_limits<std::decay_t<decltype (All[0])>>;

        for (auto &V : All)
        {
            int Kind = int (between (0, 3));
            V = Kind == 0   ? E::min ()
                : Kind == 1 ? E::max ()
                            : std::decay_t<decltype (V)> (between (-128, 255));
        }
    };

    Fill (P), Fill (Q);

    for (int64_t R = 0; R < M; ++R)
    {
        for (int64_t E = 0; E < Z; ++E)
        {
            for (int64_t F = 0; F < N; ++F)
                Want[size_t (R * N + F)]
                    += uint32_t (int32_t (P[size_t (R * Z + E)]))
                       * uint32_t (int32_t (Q[size_t (E * N + F)]));
        }
    }

    buf Out = makeBuffer (yo_i32, { M, N }, nullptr);

    if (!RUN (K, makeBuffer (A, { M, Z }, P.data ()),
              makeBuffer (B, { Z, N }, Q.data ()), Out)
        || !EXPECT (Out, yo_i32, M * N, Want.data ()))
        printf ("  %lld x %lld x %lld, 0x%x and 0x%x\n", (long long)M,
                (long long)Z, (long long)N, A, B);
}

static void
smallProducts ()
{
    for (auto [M, Z, N] : { std::array<int64_t, 3>{ 6, 2, 16 },
                            { 13, 65, 48 },
                            { 64, 64, 64 },
                            { 49, 33, 41 },
                            { 200, 515, 64 },
                            { 200, 1301, 272 } })
    {
        smallProduct<int8_t, int8_t> (yo_i8, yo_i8, M, Z, N);
        smallProduct<uint8_t, int8_t> (yo_u8, yo_i8, M, Z, N);
        smallProduct<uint8_t, uint8_t> (yo_u8, yo_u8, M, Z, N);
        smallProduct<int16_t, int16_t> (yo_i16, yo_i16, M, Z, N);
        smallProduct<uint16_t, int16_t> (yo_u16, yo_i16, M, Z, N);
        smallProduct<int16_t, int8_t> (yo_i16, yo_i8, M, Z, N);
    }
}

/* Results that are too large for the caches, which are written past them.
   The next step reads them at once.  */
static void
hugeResults ()
{
    enum
    {
        N = 6'000'011,
        M = 3001,
        Z = 2003
    };

    std::vector<float> X (N), Want (N);

    for (int I = 0; I < N; ++I)
        X[size_t (I)] = float (I % 1021),
                 Want[size_t (I)] = float (I % 1021 * 3 + 2);

    fn K = Ctx->kernel ();
    val A = K.arg (yo_f32, { N }), B = K.arg (yo_f32, { N });

    val C = K.arg (yo_f32, { 1 }), O = K.axis (1);
    val I = K.axis (N), J = K.axis (N);
    store (B (I), A (I) * A.num (3) + A.num (2));
    store (C (O), reduce (yo_op_max, B (J), { J }));
    buf In = makeBuffer (yo_f32, { N }, X.data ());
    buf Out = makeBuffer (yo_f32, { N }, nullptr);
    buf Top = makeBuffer (yo_f32, { 1 }, nullptr);
    float Most = 1020 * 3 + 2;

    for (int Time = 0; Time < 3; ++Time)
    {
        if (RUN (K, In, Out, Top))
        {
            EXPECT (Out, yo_f32, N, Want.data ());
            EXPECT (Top, yo_f32, 1, &Most);
        }
    }

    turn<float> (yo_f32, M, Z);
    turn<float> (yo_f32, 4096, 1200);
    turn<uint8_t> (yo_u8, 6007, 4099);
}

/* Products and sums whose sizes do not fit the tiles, also with something
   added to the old result, and with a function of the sum.  */
static void
oddTiles ()
{
    for (auto [M, Z, N] : { std::array<int64_t, 3>{ 1, 7, 3 },
                            { 5, 1, 9 },
                            { 33, 40, 65 },
                            { 130, 17, 258 },
                            { 255, 64, 257 },
                            { 301, 90, 1001 },
                            { 1024, 33, 700 } })
    {
        std::vector<float> A (size_t (M * Z)), B (size_t (Z * N)),
            C (size_t (M * N));

        std::vector<float> Plain (C.size ()), More (C.size ()),
            Rows ((size_t)M);

        for (float &X : A)
            X = float (between (-4, 4));

        for (float &X : B)
            X = float (between (-4, 4));

        for (float &X : C)
            X = float (between (-9, 9));

        for (int64_t I = 0; I < M; ++I)
        {
            for (int64_t J = 0; J < N; ++J)
            {
                float Sum = 0;

                for (int64_t L = 0; L < Z; ++L)
                    Sum += A[size_t (I * Z + L)] * B[size_t (L * N + J)];

                size_t At = size_t (I * N + J);
                Plain[At] = std::max (Sum, 0.0f) + 1;
                More[At] = C[At] + Sum;
                Rows[size_t (I)] += Plain[At];
            }
        }

        /* The third product has the columns of the second matrix in its rows.
         */
        for (int Kind = 0; Kind < 3; ++Kind)
        {
            fn K = Ctx->kernel ();
            val X = K.arg (yo_f32, { M, Z });

            val Y = K.arg (yo_f32, { Z, N });

            val R = K.arg (yo_f32, { M, N }), S = K.arg (yo_f32, { M });

            val I = K.axis (M), J = K.axis (N), L = K.axis (Z);
            val Turned = Y;

            if (Kind == 2)
            {
                val V = K.var (yo_f32, { N, Z });

                store (V (J, L), Y (L, J));
                Turned = V;
            }

            val Sum = sum (X (I, L) * (Kind == 2 ? Turned (J, L) : Y (L, J)),
                           { L });

            if (Kind == 1)
                store (R (I, J), R (I, J) + Sum);
            else
                store (R (I, J), max (Sum, Sum.num (0)) + 1);

            store (S (I), sum (R (I, J), { J }));
            buf Out = makeBuffer (yo_f32, { M, N }, C.data ());
            buf Sums = makeBuffer (yo_f32, { M }, nullptr);
            RUN (K, makeBuffer (yo_f32, { M, Z }, A.data ()),
                 makeBuffer (yo_f32, { Z, N }, B.data ()), Out, Sums);

            EXPECT (Out, yo_f32, M * N,
                    Kind == 1 ? More.data () : Plain.data ());

            if (Kind != 1)
                EXPECT (Sums, yo_f32, M, Rows.data ());
        }

        turn<float> (yo_f32, M, N);
        turn<double> (yo_f64, N, M);
    }
}

MAIN (TEST (softmaxes), TEST (normalize), TEST (matVecs), TEST (borders),
      TEST (updates), TEST (extremes), TEST (bitProducts), TEST (allMasks),
      TEST (largeProducts), TEST (headProducts), TEST (turns),
      TEST (launchAgain), TEST (smallProducts), TEST (hugeResults),
      TEST (oddTiles))
