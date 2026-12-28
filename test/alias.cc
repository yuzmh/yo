/* alias.cc - Kernels whose arguments are the same memory.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

enum
{
    SizeN = 5003
};

/* Return the axis I plus X.  */
static val
plus (val I, int64_t X)
{
    return add (I, I.num (X));
}

/* x = f (x), which can work in place.  */
static void
inplace ()
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN });

    uint32_t *A = some (yo_i32, SizeN);
    buf B = makeBuffer (yo_i32, { SizeN }, A);

    store (X, add (mul (X, X), X.num (1)));

    for (int S = 0; S < 3; S++)
    {
        for (int E = 0; E < SizeN; E++)
            A[E] = A[E] * A[E] + 1;

        if (RUN (K, B))
            EXPECT (B, yo_i32, SizeN, A);
    }
}

/* x[i + TO] = x[i + FROM] for N - 9 indices, which overlap.  */
static void
shift (int64_t From, int64_t To)
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN }), I = K.axis (SizeN - 9);
    int32_t *A = some (yo_i32, SizeN);
    buf B = makeBuffer (yo_i32, { SizeN }, A);

    store (X (plus (I, To)), X (plus (I, From)));
    memmove (A + To, A + From, 4 * (SizeN - 9));

    if (!RUN (K, B) || !EXPECT (B, yo_i32, SizeN, A))
        printf ("  from %d to %d\n", (int)From, (int)To);
}

static void
shifts ()
{
    shift (1, 0);
    shift (0, 1);
    shift (9, 0);
    shift (0, 9);
    shift (4, 4);
}

/* A row in reverse order, and a square matrix turned in place.  */
static void
turn ()
{
    enum
    {
        SizeM = 70
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN }), I = K.axis (SizeN);
    val Y = K.arg (yo_i32, { SizeM, SizeM });

    val P = K.axis (SizeM), Q = K.axis (SizeM);
    int32_t *A = some (yo_i32, SizeN), *B = some (yo_i32, SizeM * SizeM);
    int32_t *C = allocate (4 * SizeN), *D = allocate (4 * SizeM * SizeM);
    buf E = makeBuffer (yo_i32, { SizeN }, A);
    buf F = makeBuffer (yo_i32, { SizeM, SizeM }, B);

    store (X (I), X (sub (I.num (SizeN - 1), I)));
    store (Y (P, Q), Y (Q, P));

    for (int S = 0; S < SizeN; S++)
        C[S] = A[SizeN - 1 - S];

    for (int S = 0; S < SizeM * SizeM; S++)
        D[S] = B[S % SizeM * SizeM + S / SizeM];

    if (RUN (K, E, F))
    {
        EXPECT (E, yo_i32, SizeN, C);
        EXPECT (F, yo_i32, SizeM * SizeM, D);
    }
}

/* Two arguments change places: with whole tensors, and element by element.  */
static void
swap ()
{
    for (int S = 0; S < 2; S++)
    {
        fn K = Ctx->kernel ();
        val X = K.arg (yo_i32, { SizeN });

        val Y = K.arg (yo_i32, { SizeN }), I = K.axis (SizeN);
        val P = X (I), Q = Y (I);
        int32_t *A = some (yo_i32, SizeN), *B = some (yo_i32, SizeN);
        buf C = makeBuffer (yo_i32, { SizeN }, A);
        buf D = makeBuffer (yo_i32, { SizeN }, B);

        if (S)
            store (X, bind (Q, { I }));
        else
            store (X (I), Q);

        store (Y (I), P);

        if (RUN (K, C, D))
        {
            EXPECT (C, yo_i32, SizeN, B);
            EXPECT (D, yo_i32, SizeN, A);
        }
    }
}

/* Three arguments rotate, and each one changes.  */
static void
rotate ()
{
    fn K = Ctx->kernel ();
    val X[3], V[3], I;
    int32_t *A[3];
    buf B[3];

    for (int E = 0; E < 3; E++)
    {
        X[E] = K.arg (yo_i32, { SizeN });

        I = I ? I : K.axis (SizeN);
        V[E] = X[E](I);
        A[E] = some (yo_i32, SizeN);
        B[E] = makeBuffer (yo_i32, { SizeN }, A[E]);
    }

    for (int E = 0; E < 3; E++)
        store (X[E](I), bxor (V[(E + 1) % 3], V[0].num (E)));

    if (!RUN (K, B[0], B[1], B[2]))
        return;

    for (int E = 0; E < 3; E++)
    {
        int32_t *Want = allocate (4 * SizeN);

        for (int S = 0; S < SizeN; S++)
            Want[S] = A[(E + 1) % 3][S] ^ E;

        EXPECT (B[E], yo_i32, SizeN, Want);
    }
}

/* A copy of one argument, before the argument changes, and one after it.  */
static void
copies ()
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN });

    val Y = K.arg (yo_i32, { SizeN });

    val Z = K.arg (yo_i32, { SizeN });

    int32_t *A = some (yo_i32, SizeN), *B = allocate (4 * SizeN);
    buf C = makeBuffer (yo_i32, { SizeN }, A);
    buf D = makeBuffer (yo_i32, { SizeN }, nullptr);
    buf E = makeBuffer (yo_i32, { SizeN }, nullptr);

    store (Y, X);
    store (X, bnot (X));
    store (Z, X);

    for (int S = 0; S < SizeN; S++)
        B[S] = ~A[S];

    if (RUN (K, C, D, E))
    {
        EXPECT (C, yo_i32, SizeN, B);
        EXPECT (D, yo_i32, SizeN, A);
        EXPECT (E, yo_i32, SizeN, B);
    }
}

/* Elements that are stored one after another into the same argument.  */
static void
sequence ()
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { 4 }), I = K.axis (4);
    val P[4], T;
    int32_t A[4] = { 10, 20, 30, 40 }, B[4] = { 40, 40, 33, 33 };
    buf C = makeBuffer (yo_i32, { 4 }, A);

    for (int E = 0; E < 4; E++)
        P[E] = I.num (E);

    T = X (P[3]);
    store (X (P[3]), X.num (33));
    store (X (P[2]), X (P[3]));
    store (X (P[0]), T);
    store (X (P[1]), X (P[0]));

    if (RUN (K, C))
        EXPECT (C, yo_i32, 4, B);
}

/* A buffer that is written must not be another argument too, but two
   inputs may share one.  */
static void
twice ()
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN });

    val Y = K.arg (yo_i32, { SizeN });

    val Z = K.arg (yo_i32, { SizeN });

    int32_t *A = some (yo_i32, SizeN), *B = allocate (4 * SizeN);
    buf C = makeBuffer (yo_i32, { SizeN }, A);
    buf D = makeBuffer (yo_i32, { SizeN }, A);

    store (Z, add (X, Y));

    for (int S = 0; S < SizeN; S++)
        B[S] = (int32_t)(2 * (uint32_t)A[S]);

    CHECK (!K.launch ({ C, D, C }));
    CHECK (strstr (yo_error (), "stores into buffer 2"));
    CHECK (!K.launch ({ C, D, D }));

    if (EXPECT (D, yo_i32, SizeN, A) && RUN (K, C, C, D))
        EXPECT (D, yo_i32, SizeN, B);
}

MAIN (TEST (inplace), TEST (shifts), TEST (turn), TEST (swap), TEST (rotate),
      TEST (copies), TEST (sequence), TEST (twice))
