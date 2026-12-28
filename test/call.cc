/* call.cc - Functions that kernels call.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return a definition of a b + c on scalars of type T.  */
static fn
makeFMA (yo_type_t T)
{
    fn D = Ctx->func ();
    val A = D.arg (T, {}), B = D.arg (T, {});

    val C = D.arg (T, {});

    D.ret (add (mul (A, B), C));

    return D;
}

/* Return a definition of the product of an M x K and a K x N matrix.  */
static fn
makeMul (int64_t M, int64_t K, int64_t N)
{
    fn D = Ctx->func ();
    val A = D.arg (yo_f32, { M, K });

    val B = D.arg (yo_f32, { K, N });

    val I = D.axis (M), J = D.axis (N), L = D.axis (K);
    val V = reduce (yo_op_add, mul (A (I, L), B (L, J)), { L });

    D.ret (bind (V, { I, J }));

    return D;
}

static void
multiply (int M, int K, int N, const float *A, const float *B, float *C)
{
    for (int E = 0; E < M * N; E++)
    {
        C[E] = 0;

        for (int L = 0; L < K; L++)
            C[E] += A[E / N * K + L] * B[L * N + E % N];
    }
}

/* Scalars that depend on axes are arguments.  */
static void
scalars ()
{
    enum
    {
        SizeN = 45
    };

    fn Fma = makeFMA (yo_f32);
    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { SizeN });

    val Y = K.arg (yo_f32, { SizeN });

    val I = K.axis (SizeN), V = X (I);
    float *A = some (yo_f32, SizeN), B[SizeN];
    buf C = makeBuffer (yo_f32, { SizeN }, nullptr);

    /* ((x + 2) x - 3) x + i.  */
    V = Fma (X.num (1), V, X.num (2));
    V = Fma (V, X (I), X.num (-3));
    V = Fma (V, X (I), cast (I, yo_f32));
    store (Y (I), V);

    for (int E = 0; E < SizeN; E++)
        B[E] = ((A[E] + 2) * A[E] - 3) * A[E] + (float)E;

    if (RUN (K, makeBuffer (yo_f32, { SizeN }, A), C))
        NEAR (C, yo_f32, SizeN, B, 1e-300);
}

/* A definition with tensors, called several times with its own results.  */
static void
tensors ()
{
    enum
    {
        SizeN = 21
    };

    fn Mul = makeMul (SizeN, SizeN, SizeN);
    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { SizeN, SizeN });

    val Y = K.arg (yo_f32, { SizeN, SizeN }), Two = Mul (X, X);
    float *A = some (yo_f32, SizeN * SizeN), B[SizeN * SizeN], C[SizeN * SizeN];
    buf Out = makeBuffer (yo_f32, { SizeN, SizeN }, nullptr);

    store (Y, add (Mul (Two, X), Two));
    multiply (SizeN, SizeN, SizeN, A, A, B);
    multiply (SizeN, SizeN, SizeN, B, A, C);

    for (int E = 0; E < SizeN * SizeN; E++)
        C[E] += B[E];

    if (RUN (K, makeBuffer (yo_f32, { SizeN, SizeN }, A), Out))
        NEAR (Out, yo_f32, SizeN * SizeN, C, 1e-300);
}

/* c = max (a b / 2 + 1, 0) for an M x N matrix A and a square matrix B.  */
static void
relu (int M, int N, const float *A, const float *B, float *C)
{
    multiply (M, N, N, A, B, C);

    for (int E = 0; E < M * N; E++)
        C[E] = C[E] / 2 + 1 > 0 ? C[E] / 2 + 1 : 0;
}

/* A network: a definition that calls two others, in one kernel twice.  */
static void
nested ()
{
    enum
    {
        SizeB = 9,
        SizeM = 24,
        SizeN = 24
    };

    fn Mul = makeMul (SizeB, SizeM, SizeN), Fma = makeFMA (yo_f32),
       Layer = Ctx->func ();

    val X = Layer.arg (yo_f32, { SizeB, SizeM });

    val W = Layer.arg (yo_f32, { SizeM, SizeN });

    val I = Layer.axis (SizeB), J = Layer.axis (SizeN), V, Y, Z;
    fn K = Ctx->kernel ();
    float *A = some (yo_f32, SizeB * SizeM), *B = some (yo_f32, SizeM * SizeN),
          C[SizeB * SizeN];

    float D[SizeB * SizeN];
    buf Out = makeBuffer (yo_f32, { SizeB, SizeN }, nullptr);

    V = Mul (X, W) (I, J);
    V = Fma (V, V.num (0.5), V.num (1));
    Layer.ret (bind (max (V, V.num (0)), { I, J }));

    Y = K.arg (yo_f32, { SizeB, SizeM });

    Z = K.arg (yo_f32, { SizeM, SizeN });

    V = K.arg (yo_f32, { SizeB, SizeN });

    store (V, Layer (Layer (Y, Z), Z));

    relu (SizeB, SizeM, A, B, C);
    relu (SizeB, SizeN, C, B, D);

    if (RUN (K, makeBuffer (yo_f32, { SizeB, SizeM }, A),
             makeBuffer (yo_f32, { SizeM, SizeN }, B), Out))
        NEAR (Out, yo_f32, SizeB * SizeN, D, 1e-300);
}

/* A definition without axes in its arguments, whose axes meet those of the
   caller: each call sums a table of its own.  */
static void
capture ()
{
    enum
    {
        SizeN = 30,
        SizeM = 8
    };

    fn D = Ctx->func ();
    val X = D.arg (yo_i32, {}), L = D.axis (SizeM);
    fn K = Ctx->kernel ();
    val Y = K.arg (yo_i32, { SizeN }), I = K.axis (SizeN);
    val N = cast (I, yo_i32);
    int32_t Want[SizeN];
    buf B = makeBuffer (yo_i32, { SizeN }, nullptr);

    /* The sum of x^2 + l is 8 x^2 + 28.  */
    D.ret (reduce (yo_op_add, add (mul (X, X), cast (L, yo_i32)), { L }));
    store (Y (I), D (add (D (N), N)));

    for (int E = 0; E < SizeN; E++)
    {
        int32_t V = 8 * E * E + 28 + E;

        Want[E] = 8 * V * V + 28;
    }

    if (RUN (K, B))
        EXPECT (B, yo_i32, SizeN, Want);
}

/* A deep chain of definitions, each of which calls the one before twice.  */
static void
deep ()
{
    enum
    {
        SizeN = 10
    };

    fn Before = Ctx->func ();
    val X = Before.arg (yo_u32, { SizeN });

    fn K = Ctx->kernel ();
    uint32_t *A = some (yo_u32, SizeN), B[SizeN];
    buf C;

    Before.ret (add (X, X.num (1)));

    for (int S = 0; S < 6; S++)
    {
        fn D = Ctx->func ();

        X = D.arg (yo_u32, { SizeN });

        D.ret (Before (Before (X)));
        Before = D;
    }

    for (int E = 0; E < SizeN; E++)
        B[E] = A[E] + 64;

    X = K.arg (yo_u32, { SizeN });

    store (X, Before (X));
    C = makeBuffer (yo_u32, { SizeN }, A);

    if (RUN (K, C))
        EXPECT (C, yo_u32, SizeN, B);
}

/* A definition in two kernels, in a loop, and with a constant inside.  */
static void
shared ()
{
    static const float Table[4] = { 1, -2, 3, 4 };
    fn D = Ctx->func ();
    val X = D.arg (yo_f32, { 4 }), Y;

    D.ret (add (X, D.data (yo_f32, { 4 }, Table)));

    for (int S = 1; S < 3; S++)
    {
        fn K = Ctx->kernel ();
        float A[4] = { 5, 6, 7, 8 }, B[4];
        buf C = makeBuffer (yo_f32, { 4 }, A);

        Y = K.arg (yo_f32, { 4 });

        CHECK (K.loop (3 * S));
        store (Y, D (Y));
        K.endloop ();

        for (int E = 0; E < 4; E++)
            B[E] = A[E] + 3 * (float)S * Table[E];

        if (RUN (K, C))
            EXPECT (C, yo_f32, 4, B);
    }
}

MAIN (TEST (scalars), TEST (tensors), TEST (nested), TEST (capture),
      TEST (deep), TEST (shared))
