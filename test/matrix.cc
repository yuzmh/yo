/* matrix.cc - Matrix products.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* A product of an M x K and a K x N matrix, or of BATCH of them.  */
struct Shape
{
    int64_t Batch, M, K, N;
    bool TurnA, TurnB;
};

/* Return the matrix X, whose rows I and columns J may be swapped by TURN.  */
static val
at (val X, val B, val I, val J, bool Turn)
{
    return Turn ? X (B, J, I) : X (B, I, J);
}

static val
makeArgument (fn K, yo_type_t T, int64_t B, int64_t M, int64_t N, bool Turn)
{
    return Turn ? K.arg (T, { B, N, M }) : K.arg (T, { B, M, N });
}

/* Return the M x N matrix number C of X without a turn.  */
static Num *
straight (yo_type_t T, const void *X, int64_t C, int64_t M, int64_t N,
          bool Turn)
{
    Num *Y = allocate (sizeof *Y * (size_t)(M * N));

    for (int64_t E = 0; E < M * N; E++)
        Y[E] = load (X, T, C * M * N + (Turn ? E % N * M + E / N : E));

    return Y;
}

/* Compute the product WANT of A and B in the type TO.  Integers wrap
   around.  */
static void
reference (const Shape *S, yo_type_t T, yo_type_t To, const void *A,
           const void *B, void *Want)
{
    for (int64_t C = 0; C < S->Batch; C++)
    {
        Num *X = straight (T, A, C, S->M, S->K, S->TurnA);
        Num *Y = straight (T, B, C, S->K, S->N, S->TurnB);

        for (int64_t E = 0; E < S->M * S->N; E++)
        {
            const Num *P = X + E / S->N * S->K, *Q = Y + E % S->N;
            double Sum = 0;
            uint64_t Bits = 0;

            for (int64_t K = 0; K < S->K && isReal (T); K++)
                Sum += (double)P[K].F * (double)Q[K * S->N].F;

            for (int64_t K = 0; K < S->K && !isReal (T); K++)
                Bits += P[K].I * Q[K * S->N].I;

            save (Want, To, C * S->M * S->N + E, Num{ wrap (To, Bits), Sum });
        }
    }
}

/* Multiply matrices of type T, with the sum in the type TO.  */
static void
multiply (Shape S, yo_type_t T, yo_type_t To)
{
    int64_t Na = S.Batch * S.M * S.K, Nb = S.Batch * S.K * S.N;
    int64_t Nc = S.Batch * S.M * S.N;
    fn K = Ctx->kernel ();
    val X = makeArgument (K, T, S.Batch, S.M, S.K, S.TurnA);
    val Y = makeArgument (K, T, S.Batch, S.K, S.N, S.TurnB);
    val Z = K.arg (To, { S.Batch, S.M, S.N });

    val B = K.axis (S.Batch), I = K.axis (S.M);
    val J = K.axis (S.N), L = K.axis (S.K);
    val P = cast (at (X, B, I, L, S.TurnA), To);
    val Q = cast (at (Y, B, L, J, S.TurnB), To);
    void *Da = some (T, Na), *Db = some (T, Nb),
         *Want = allocate (bytes (To, Nc));

    const int64_t Sa[3] = { S.Batch, X.dim (1), X.dim (2) };
    const int64_t Sb[3] = { S.Batch, Y.dim (1), Y.dim (2) };
    buf C[3] = { makeBuffer (T, Sa, Da), makeBuffer (T, Sb, Db),
                 makeBuffer (To, { S.Batch, S.M, S.N }, nullptr) };

    store (Z (B, I, J), reduce (yo_op_add, mul (P, Q), { L }));
    reference (&S, T, To, Da, Db, Want);

    if (!RUN (K, C[0], C[1], C[2]) || !NEAR (C[2], To, Nc, Want, 1e-300))
        printf ("  %lld times %lld x %lld x %lld, turned %d %d, 0x%x to 0x%x\n",
                (long long)S.Batch, (long long)S.M, (long long)S.K,
                (long long)S.N, S.TurnA, S.TurnB, T, To);

    for (int E = 0; E < 3; E++)
        C[E].free ();
}

static void
squares ()
{
    for (int64_t N = 1; N <= 20; N++)
        multiply (Shape{ 1, N, N, N, false, false }, yo_f32, yo_f32);

    multiply (Shape{ 1, 31, 31, 31, false, false }, yo_f32, yo_f32);
    multiply (Shape{ 1, 64, 64, 64, false, false }, yo_f32, yo_f32);
    multiply (Shape{ 1, 100, 100, 100, false, false }, yo_f32, yo_f32);
}

static void
oblong ()
{
    static const Shape Shapes[]
        = { { 1, 257, 129, 77, false, false }, { 1, 1, 100, 1, false, false },
            { 1, 1, 33, 65, false, false },    { 1, 65, 33, 1, false, false },
            { 1, 40, 1, 40, false, false },    { 1, 3, 500, 7, false, false },
            { 1, 6, 9, 300, false, false },    { 1, 300, 9, 6, false, false } };

    for (size_t I = 0; I < std::size (Shapes); I++)
        multiply (Shapes[I], yo_f32, yo_f32);
}

/* Large enough for all levels of the cache, and for threads.  */
static void
large ()
{
    multiply (Shape{ 1, 390, 410, 371, false, false }, yo_f32, yo_f32);
}

static void
turned ()
{
    for (int I = 1; I < 4; I++)
    {
        multiply (Shape{ 1, 9, 13, 21, (I & 1) != 0, (I & 2) != 0 }, yo_f32,
                  yo_f32);

        multiply (Shape{ 1, 70, 90, 50, (I & 1) != 0, (I & 2) != 0 }, yo_f32,
                  yo_f32);
    }
}

static void
batches ()
{
    multiply (Shape{ 5, 7, 11, 13, false, false }, yo_f32, yo_f32);
    multiply (Shape{ 3, 50, 60, 70, false, true }, yo_f32, yo_f32);
    multiply (Shape{ 200, 4, 4, 4, false, false }, yo_f32, yo_f32);
}

static void
types ()
{
    static const yo_type_t Pairs[][2]
        = { { yo_f64, yo_f64 }, { yo_u8, yo_i32 },  { yo_i8, yo_i32 },
            { yo_i32, yo_i32 }, { yo_f16, yo_f32 }, { yo_bf16, yo_f32 },
            { yo_f16, yo_f16 }, { yo_i16, yo_i64 } };

    for (size_t I = 0; I < std::size (Pairs); I++)
    {
        multiply (Shape{ 1, 5, 6, 7, false, false }, Pairs[I][0], Pairs[I][1]);
        multiply (Shape{ 1, 45, 38, 51, false, false }, Pairs[I][0],
                  Pairs[I][1]);
    }
}

/* z = max (a b + bias, 0) + z, with a view of a larger matrix as a.  */
static void
joined ()
{
    enum
    {
        SizeM = 37,
        SizeK = 24,
        SizeN = 53
    };

    fn K = Ctx->kernel ();
    val A = K.arg (yo_f32, { SizeM + 2, SizeK + 3 });

    val B = K.arg (yo_f32, { SizeK, SizeN });

    val Bias = K.arg (yo_f32, { SizeN });

    val Z = K.arg (yo_f32, { SizeM, SizeN });

    val I = K.axis (SizeM), J = K.axis (SizeN), L = K.axis (SizeK);
    val Part = A (add (I, I.num (2)), add (L, L.num (1)));
    val Sum = reduce (yo_op_add, mul (Part, B (L, J)), { L });

    float (*X)[SizeK + 3] = some (yo_f32, (SizeM + 2) * (SizeK + 3));
    float (*Y)[SizeN] = some (yo_f32, SizeK * SizeN), *W = some (yo_f32, SizeN);
    float (*C)[SizeN] = some (yo_f32, SizeM * SizeN);
    buf Out = makeBuffer (yo_f32, { SizeM, SizeN }, C);

    Sum = max (add (Sum, Bias (J)), Sum.num (0));
    store (Z (I, J), add (Sum, Z (I, J)));

    for (int E = 0; E < SizeM * SizeN; E++)
    {
        float S = W[E % SizeN];

        for (int P = 0; P < SizeK; P++)
            S += X[E / SizeN + 2][P + 1] * Y[P][E % SizeN];

        C[E / SizeN][E % SizeN] += S > 0 ? S : 0;
    }

    if (RUN (K, makeBuffer (yo_f32, { SizeM + 2, SizeK + 3 }, X),
             makeBuffer (yo_f32, { SizeK, SizeN }, Y),
             makeBuffer (yo_f32, { SizeN }, W), Out))
        NEAR (Out, yo_f32, SizeM * SizeN, C, 1e-300);
}

/* a b c, with the first product only inside of the kernel, and a square,
   whose operands are the same memory.  */
static void
chain ()
{
    enum
    {
        SizeN = 34
    };

    fn K = Ctx->kernel ();
    val A = K.arg (yo_f64, { SizeN, SizeN });

    val Z = K.arg (yo_f64, { SizeN, SizeN });

    val I = K.axis (SizeN), J = K.axis (SizeN), L = K.axis (SizeN);
    val Two
        = bind (reduce (yo_op_add, mul (A (I, L), A (L, J)), { L }), { I, J });

    Shape S = { 1, SizeN, SizeN, SizeN, false, false };
    void *X = some (yo_f64, SizeN * SizeN), *Y = allocate (8 * SizeN * SizeN),
         *W = allocate (8 * SizeN * SizeN);

    buf Out = makeBuffer (yo_f64, { SizeN, SizeN }, nullptr);

    store (Z (I, J), reduce (yo_op_add, mul (Two (I, L), A (L, J)), { L }));
    reference (&S, yo_f64, yo_f64, X, X, Y);
    reference (&S, yo_f64, yo_f64, Y, X, W);

    if (RUN (K, makeBuffer (yo_f64, { SizeN, SizeN }, X), Out))
        NEAR (Out, yo_f64, SizeN * SizeN, W, 1e-300);
}

/* A matrix and a vector.  */
static void
vector ()
{
    enum
    {
        SizeM = 129,
        SizeN = 67
    };

    fn K = Ctx->kernel ();
    val A = K.arg (yo_f32, { SizeM, SizeN });

    val X = K.arg (yo_f32, { SizeN });

    val Y = K.arg (yo_f32, { SizeM });

    val I = K.axis (SizeM), J = K.axis (SizeN);
    float (*P)[SizeN] = some (yo_f32, SizeM * SizeN), *Q = some (yo_f32, SizeN),
          Want[SizeM] = { 0 };

    buf Out = makeBuffer (yo_f32, { SizeM }, nullptr);

    store (Y (I), reduce (yo_op_add, mul (A (I, J), X (J)), { J }));

    for (int E = 0; E < SizeM * SizeN; E++)
        Want[E / SizeN] += P[E / SizeN][E % SizeN] * Q[E % SizeN];

    if (RUN (K, makeBuffer (yo_f32, { SizeM, SizeN }, P),
             makeBuffer (yo_f32, { SizeN }, Q), Out))
        NEAR (Out, yo_f32, SizeM, Want, 1e-300);
}

MAIN (TEST (squares), TEST (oblong), TEST (large), TEST (turned),
      TEST (batches), TEST (types), TEST (joined), TEST (chain), TEST (vector))
