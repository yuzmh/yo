/* loop.cc - Loops and variables.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return the axis I plus X.  */
static val
plus (val I, int64_t X)
{
    return add (I, I.num (X));
}

/* A sum over neighbors, STEPS times.  With SWAP, the kernel copies the
   result back in each iteration, and otherwise it computes in place.  */
static void
stencil (int64_t Steps, bool Swap)
{
    enum
    {
        SizeM = 30,
        SizeN = 41
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeM, SizeN });

    val Y = Swap ? K.arg (yo_i32, { SizeM, SizeN }) : X;
    val I = plus (K.axis (SizeM - 2), 1), J = plus (K.axis (SizeN - 2), 1);
    uint32_t (*A)[SizeN] = some (yo_i32, SizeM * SizeN),
             (*B)[SizeN] = allocate (4 * SizeM * SizeN);

    buf In = makeBuffer (yo_i32, { SizeM, SizeN }, A), Out;

    Out = makeBuffer (yo_i32, { SizeM, SizeN }, A);
    memcpy (B, A, 4 * SizeM * SizeN);

    CHECK (K.loop (Steps));
    val V = add (X (plus (I, -1), J), X (plus (I, 1), J));
    V = add (V, add (X (I, plus (J, -1)), X (I, plus (J, 1))));
    store (Y (I, J), V);

    if (Swap)
        store (X, Y);

    K.endloop ();

    for (int64_t S = 0; S < Steps; S++)
    {
        for (int P = 1; P < SizeM - 1; P++)
        {
            for (int Q = 1; Q < SizeN - 1; Q++)
                B[P][Q] = A[P - 1][Q] + A[P + 1][Q] + A[P][Q - 1] + A[P][Q + 1];
        }

        memcpy (A, B, 4 * SizeM * SizeN);
    }

    if (Swap ? RUN (K, In, Out) : RUN (K, In))
    {
        if (!EXPECT (In, yo_i32, SizeM * SizeN, A)
            || (Swap && !EXPECT (Out, yo_i32, SizeM * SizeN, A)))
            printf ("  %lld steps\n", (long long)Steps);
    }
}

static void
stencils ()
{
    static const int64_t Steps[] = { 0, 1, 2, 3, 10 };

    for (size_t I = 0; I < std::size (Steps); I++)
    {
        stencil (Steps[I], true);
        stencil (Steps[I], false);
    }
}

/* A stencil that exchanges two variables, without a copy in the program.  */
static void
exchange ()
{
    enum
    {
        SizeN = 100
    };

    for (int64_t Steps = 0; Steps < 6; Steps++)
    {
        fn K = Ctx->kernel ();
        val X = K.arg (yo_f32, { SizeN });

        val Now = K.var (yo_f32, { SizeN });

        val Next = K.var (yo_f32, { SizeN }), Old;
        val I = K.axis (SizeN), Last = I.num (SizeN - 1);
        float *A = some (yo_f32, SizeN), B[SizeN];
        buf C = makeBuffer (yo_f32, { SizeN }, A);

        store (Now, X);
        store (Next, X.num (0));
        CHECK (K.loop (Steps));
        Old = add (Now, X.num (0));
        store (Now (I), add (Next (I), Old (sub (Last, I))));
        store (Next, Old);
        K.endloop ();
        store (X, sub (Now, Next));

        memset (B, 0, sizeof B);

        for (int64_t S = 0; S < Steps; S++)
        {
            float C1[SizeN];

            for (int E = 0; E < SizeN; E++)
                C1[E] = B[E] + A[SizeN - 1 - E];

            memcpy (B, A, sizeof B);
            memcpy (A, C1, sizeof C1);
        }

        for (int E = 0; E < SizeN; E++)
            A[E] -= B[E];

        if (!RUN (K, C) || !NEAR (C, yo_f32, SizeN, A, 1e-300))
            printf ("  %lld steps\n", (long long)Steps);
    }
}

/* A loop without iterations changes nothing, and what follows it runs.  */
static void
never ()
{
    enum
    {
        SizeN = 20
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN });

    val Y = K.arg (yo_i32, { SizeN }), N;
    int32_t *A = some (yo_i32, SizeN), B[SizeN];
    buf C = makeBuffer (yo_i32, { SizeN }, A);
    buf D = makeBuffer (yo_i32, { SizeN }, nullptr);

    N = K.loop (0);
    store (X, cast (N, yo_i32));
    K.endloop ();
    store (Y, add (X, X.num (1)));

    for (int E = 0; E < SizeN; E++)
        B[E] = (int32_t)((uint32_t)A[E] + 1);

    if (RUN (K, C, D))
    {
        EXPECT (C, yo_i32, SizeN, A);
        EXPECT (D, yo_i32, SizeN, B);
    }
}

/* The numbers of nested iterations as values and as positions.  */
static void
nested ()
{
    enum
    {
        SizeM = 6,
        SizeN = 9,
        SizeL = 35
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeM, SizeN, SizeL });

    val Y = K.arg (yo_i32, { SizeL });

    val I = K.axis (SizeL), P, Q, V;
    int32_t A[SizeM][SizeN][SizeL], B[SizeL] = { 0 };
    buf C = makeBuffer (yo_i32, { SizeM, SizeN, SizeL }, nullptr);
    buf D = makeBuffer (yo_i32, { SizeL }, nullptr);

    store (Y, Y.num (0));
    P = K.loop (SizeM);
    Q = K.loop (SizeN);
    V = add (mul (cast (P, yo_i32), Y.num (100)), cast (Q, yo_i32));
    store (Y, add (Y, V));
    store (X (P, Q, I), Y (I));
    K.endloop ();
    store (Y (I), sub (Y (I), cast (I, yo_i32)));
    K.endloop ();

    for (int E = 0; E < SizeM * SizeN * SizeL; E++)
    {
        int S = E % SizeL;

        B[S] += E / SizeL / SizeN * 100 + E / SizeL % SizeN;
        (&A[0][0][0])[E] = B[S];

        if (E / SizeL % SizeN == SizeN - 1)
            B[S] -= S;
    }

    if (RUN (K, C, D))
    {
        EXPECT (C, yo_i32, SizeM * SizeN * SizeL, A);
        EXPECT (D, yo_i32, SizeL, B);
    }
}

/* Places that a loop does not touch keep their values, also when others
   move between them.  */
static void
several ()
{
    enum
    {
        SizeN = 44
    };

    fn K = Ctx->kernel ();
    val X[4], Old;
    int32_t *A[4], T[SizeN];
    buf B[4];

    for (int I = 0; I < 4; I++)
    {
        X[I] = K.arg (yo_i32, { SizeN });

        A[I] = some (yo_i32, SizeN);
        B[I] = makeBuffer (yo_i32, { SizeN }, A[I]);
    }

    /* The first three rotate, and the last stays.  */
    CHECK (K.loop (5));
    Old = bxor (X[0], X[0].num (0));
    store (X[0], X[1]);
    store (X[1], X[2]);
    store (X[2], add (Old, X[3]));
    K.endloop ();

    for (int S = 0; S < 5; S++)
    {
        memcpy (T, A[0], sizeof T);
        memcpy (A[0], A[1], sizeof T);
        memcpy (A[1], A[2], sizeof T);

        for (int E = 0; E < SizeN; E++)
            A[2][E] = (int32_t)((uint32_t)T[E] + (uint32_t)A[3][E]);
    }

    if (RUN (K, B[0], B[1], B[2], B[3]))
    {
        for (int I = 0; I < 4; I++)
        {
            if (!EXPECT (B[I], yo_i32, SizeN, A[I]))
                printf ("  argument %d\n", I);
        }
    }
}

/* What a loop computes in the same way each time, and what depends on the
   iteration before.  */
static void
power ()
{
    enum
    {
        SizeN = 12
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_u64, { SizeN, SizeN });

    val Y = K.arg (yo_u64, { SizeN, SizeN });

    val I = K.axis (SizeN), J = K.axis (SizeN), L = K.axis (SizeN);
    uint64_t (*A)[SizeN] = some (yo_u64, SizeN * SizeN), B[SizeN][SizeN],
             C[SizeN][SizeN];

    buf Out = makeBuffer (yo_u64, { SizeN, SizeN }, nullptr);

    store (Y, X);
    CHECK (K.loop (7));
    store (Y (I, J), reduce (yo_op_add, mul (Y (I, L), X (L, J)), { L }));
    K.endloop ();

    memcpy (B, A, sizeof B);

    for (int S = 0; S < 7; S++)
    {
        memset (C, 0, sizeof C);

        for (int E = 0; E < SizeN * SizeN * SizeN; E++)
            C[E / SizeN / SizeN][E / SizeN % SizeN]
                += B[E / SizeN / SizeN][E % SizeN]
                   * A[E % SizeN][E / SizeN % SizeN];

        memcpy (B, C, sizeof B);
    }

    if (RUN (K, makeBuffer (yo_u64, { SizeN, SizeN }, A), Out))
        EXPECT (Out, yo_u64, SizeN * SizeN, B);
}

/* Prefix sums: positions depend on the iteration.  */
static void
prefix ()
{
    enum
    {
        SizeN = 60
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i64, { SizeN }), N;
    int64_t *A = some (yo_i64, SizeN);
    buf B = makeBuffer (yo_i64, { SizeN }, A);

    N = K.loop (SizeN - 1);
    store (X (plus (N, 1)), add (X (plus (N, 1)), X (N)));
    K.endloop ();

    for (int E = 1; E < SizeN; E++)
        A[E] = (int64_t)((uint64_t)A[E] + (uint64_t)A[E - 1]);

    if (RUN (K, B))
        EXPECT (B, yo_i64, SizeN, A);
}

/* Two loops, with work between them, and constants inside.  */
static void
two ()
{
    enum
    {
        SizeN = 50
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN }), V, C;
    int32_t *A = some (yo_i32, SizeN), Ones[SizeN];
    buf B = makeBuffer (yo_i32, { SizeN }, A);

    for (int E = 0; E < SizeN; E++)
        Ones[E] = E;

    V = K.var (yo_i32, { SizeN });

    store (V, V.num (1));
    CHECK (K.loop (3));
    C = K.data (yo_i32, { SizeN }, Ones);
    store (V, add (V, C));
    K.endloop ();
    store (V, mul (V, V.num (2)));
    CHECK (K.loop (4));
    store (X, add (X, V));
    K.endloop ();

    for (int E = 0; E < SizeN; E++)
        A[E] = (int32_t)((uint32_t)A[E] + 4 * 2 * (1 + 3 * (uint32_t)E));

    if (RUN (K, B))
        EXPECT (B, yo_i32, SizeN, A);
}

MAIN (TEST (stencils), TEST (exchange), TEST (never), TEST (nested),
      TEST (several), TEST (power), TEST (prefix), TEST (two))
