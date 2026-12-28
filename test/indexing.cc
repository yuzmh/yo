/* indexing.cc - Positions, broadcasts and views.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return the axis I plus X.  */
static val
plus (val I, int64_t X)
{
    return add (I, I.num (X));
}

/* Transpose matrices of type T.  */
static void
transpose (yo_type_t T, int64_t M, int64_t N)
{
    fn K = Ctx->kernel ();
    val X = K.arg (T, { M, N }), Y = K.arg (T, { N, M });

    val I = K.axis (M), J = K.axis (N);
    void *A = some (T, M * N), *Want = allocate (bytes (T, M * N));
    buf B = makeBuffer (T, { N, M }, nullptr);

    store (Y (J, I), X (I, J));

    for (int64_t P = 0; P < M * N; P++)
        save (Want, T, P % N * M + P / N, load (A, T, P));

    if (!RUN (K, makeBuffer (T, { M, N }, A), B) || !EXPECT (B, T, M * N, Want))
        printf ("  %lld x %lld of type 0x%x\n", (long long)M, (long long)N, T);
}

static void
transposes ()
{
    static const yo_type_t Types[]
        = { yo_u8, yo_f16, yo_f32, yo_f64, yo_uint (4) };

    static const int64_t Shapes[][2]
        = { { 1, 1 }, { 1, 9 }, { 8, 8 }, { 17, 3 }, { 33, 70 }, { 300, 301 } };

    for (size_t I = 0; I < std::size (Types); I++)
    {
        for (size_t J = 0; J < std::size (Shapes); J++)
            transpose (Types[I], Shapes[J][0], Shapes[J][1]);
    }
}

/* All orders of three dimensions.  */
static void
permute ()
{
    static const int Orders[][3] = { { 0, 1, 2 }, { 0, 2, 1 }, { 1, 0, 2 },
                                     { 1, 2, 0 }, { 2, 0, 1 }, { 2, 1, 0 } };

    static const int64_t Dims[3] = { 5, 9, 18 };

    enum
    {
        SizeN = 5 * 9 * 18
    };

    for (size_t O = 0; O < std::size (Orders); O++)
    {
        const int *P = Orders[O];
        const int64_t To[3] = { Dims[P[0]], Dims[P[1]], Dims[P[2]] };
        fn K = Ctx->kernel ();
        val X = K.arg (yo_f32, Dims), Y = K.arg (yo_f32, To);
        val I[3];
        float *A = some (yo_f32, SizeN), Want[SizeN];
        buf B = makeBuffer (yo_f32, To, nullptr);

        for (int D = 0; D < 3; D++)
            I[D] = K.axis (Dims[D]);

        store (Y (I[P[0]], I[P[1]], I[P[2]]), X (I[0], I[1], I[2]));

        for (int64_t E = 0; E < SizeN; E++)
        {
            int64_t At[3] = { E / 162, E / 18 % 9, E % 18 };

            Want[(At[P[0]] * To[1] + At[P[1]]) * To[2] + At[P[2]]] = A[E];
        }

        if (!RUN (K, makeBuffer (yo_f32, Dims, A), B)
            || !EXPECT (B, yo_f32, SizeN, Want))
            printf ("  order %d %d %d\n", P[0], P[1], P[2]);
    }
}

/* Sums of neighbors inside of the edge, which keeps its elements.  */
static void
shifts ()
{
    enum
    {
        SizeM = 21,
        SizeN = 50
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeM, SizeN });

    val Y = K.arg (yo_i32, { SizeM, SizeN });

    val I = plus (K.axis (SizeM - 2), 1), J = plus (K.axis (SizeN - 2), 1);
    val Up = X (sub (I, I.num (1)), J);
    val Down = X (plus (I, 1), J);
    val Left = X (I, plus (J, -1)), Right = X (I, plus (J, 1));
    int32_t (*A)[SizeN] = some (yo_i32, SizeM * SizeN),
            (*B)[SizeN] = some (yo_i32, SizeM * SizeN);

    buf C = makeBuffer (yo_i32, { SizeM, SizeN }, B);

    store (Y (I, J), add (add (Up, Down), sub (Left, Right)));

    for (int P = 1; P < SizeM - 1; P++)
    {
        for (int Q = 1; Q < SizeN - 1; Q++)
            B[P][Q]
                = (int32_t)((uint32_t)A[P - 1][Q] + (uint32_t)A[P + 1][Q]
                            + (uint32_t)A[P][Q - 1] - (uint32_t)A[P][Q + 1]);
    }

    if (RUN (K, makeBuffer (yo_i32, { SizeM, SizeN }, A), C))
        EXPECT (C, yo_i32, SizeM * SizeN, B);
}

/* Rows, columns, scalars and constants in the shape of a matrix.  */
static void
broadcast ()
{
    enum
    {
        SizeM = 19,
        SizeN = 35
    };

    static const float Three[3] = { 10, 20, 30 };
    fn K = Ctx->kernel ();
    val Row = K.arg (yo_f32, { SizeN });

    val Column = K.arg (yo_f32, { SizeM });

    val One = K.arg (yo_f32, {});

    val Y = K.arg (yo_f32, { SizeM, SizeN, 3 });

    val I = K.axis (SizeM), J = K.axis (SizeN), L = K.axis (3);
    val C = K.data (yo_f32, { 3 }, Three);
    val Sum = add (Row (J), mul (Column (I), One));
    float *A = some (yo_f32, SizeN), *B = some (yo_f32, SizeM), S = 4;
    float Want[SizeM][SizeN][3];
    buf D = makeBuffer (yo_f32, { SizeM, SizeN, 3 }, nullptr);

    store (Y (I, J, L), add (Sum, C (L)));

    for (int P = 0; P < SizeM * SizeN * 3; P++)
        (&Want[0][0][0])[P]
            = A[P / 3 % SizeN] + B[P / 3 / SizeN] * S + Three[P % 3];

    if (RUN (K, makeBuffer (yo_f32, { SizeN }, A),
             makeBuffer (yo_f32, { SizeM }, B), makeBuffer (yo_f32, {}, &S), D))
        EXPECT (D, yo_f32, SizeM * SizeN * 3, Want);
}

/* One number in all elements, from memory and from a constant.  */
static void
fill ()
{
    enum
    {
        SizeN = 71
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i16, {});

    val Y = K.arg (yo_i16, { SizeN });

    val Z = K.arg (yo_i16, { SizeN, 2 });

    int16_t Five = 5, A[SizeN], B[2 * SizeN];
    buf C = makeBuffer (yo_i16, { SizeN }, nullptr);
    buf D = makeBuffer (yo_i16, { SizeN, 2 }, nullptr);

    store (Y, X);
    store (Z, X.num (-7));

    for (int I = 0; I < 2 * SizeN; I++)
        A[I / 2] = 5, B[I] = -7;

    if (RUN (K, makeBuffer (yo_i16, {}, &Five), C, D))
    {
        EXPECT (C, yo_i16, SizeN, A);
        EXPECT (D, yo_i16, 2 * SizeN, B);
    }
}

/* y[i][j] = x[p[i]][j], and y[i] = x[i][q[i]].  */
static void
gather ()
{
    enum
    {
        SizeM = 40,
        SizeN = 33
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { SizeM, SizeN });

    val P = K.arg (yo_i32, { SizeM });

    val Q = K.arg (yo_u8, { SizeM });

    val Y = K.arg (yo_f32, { SizeM, SizeN });

    val Z = K.arg (yo_f32, { SizeM });

    val I = K.axis (SizeM), J = K.axis (SizeN);
    float (*A)[SizeN] = some (yo_f32, SizeM * SizeN), Rows[SizeM][SizeN],
          Ones[SizeM];

    int32_t R[SizeM];
    uint8_t C[SizeM];
    buf B = makeBuffer (yo_f32, { SizeM, SizeN }, nullptr);
    buf D = makeBuffer (yo_f32, { SizeM }, nullptr);

    store (Y (I, J), X (cast (P (I), yo_index), J));
    store (Z (I), X (I, cast (Q (I), yo_index)));

    for (int E = 0; E < SizeM; E++)
    {
        R[E] = (int32_t)between (0, SizeM - 1);
        C[E] = (uint8_t)between (0, SizeN - 1);
        memcpy (Rows[E], A[R[E]], sizeof Rows[E]);
        Ones[E] = A[E][C[E]];
    }

    if (RUN (K, makeBuffer (yo_f32, { SizeM, SizeN }, A),
             makeBuffer (yo_i32, { SizeM }, R),
             makeBuffer (yo_u8, { SizeM }, C), B, D))
    {
        EXPECT (B, yo_f32, SizeM * SizeN, Rows);
        EXPECT (D, yo_f32, SizeM, Ones);
    }
}

/* Products and remainders of axes as positions: a reversed row, each
   second element, a turned row, a diagonal, and a flat view.  */
static void
computed ()
{
    enum
    {
        SizeN = 48
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN, SizeN }), Y[5], At[5][2];
    val I = K.axis (SizeN), Zero = I.num (0), N = I.num (SizeN);
    val Two = I.num (2);
    int32_t (*A)[SizeN] = some (yo_i32, SizeN * SizeN), Want[5][SizeN];
    buf B[6] = { makeBuffer (yo_i32, { SizeN, SizeN }, A) };

    for (int E = 0; E < 5; E++)
    {
        Y[E] = K.arg (yo_i32, { SizeN });

        B[E + 1] = makeBuffer (yo_i32, { SizeN }, nullptr);
        At[E][0] = Zero;
    }

    At[0][1] = sub (I.num (SizeN - 1), I);
    At[1][1] = rem (mul (I, Two), N);
    At[2][1] = rem (plus (I, 7), N);
    At[3][0] = At[3][1] = I;
    At[4][0] = div (I, Two);
    At[4][1] = rem (I, Two);

    for (int E = 0; E < 5; E++)
        store (Y[E](I), X (At[E][0], At[E][1]));

    for (int E = 0; E < SizeN; E++)
    {
        Want[0][E] = A[0][SizeN - 1 - E];
        Want[1][E] = A[0][2 * E % SizeN];
        Want[2][E] = A[0][(E + 7) % SizeN];
        Want[3][E] = A[E][E];
        Want[4][E] = A[E / 2][E % 2];
    }

    if (run (__FILE__, __LINE__, K, B))
    {
        for (int E = 0; E < 5; E++)
        {
            if (!EXPECT (B[E + 1], yo_i32, SizeN, Want[E]))
                printf ("  position %d\n", E);
        }
    }
}

/* Stores into a row, a column, a block, one element, and each third.  */
static void
parts ()
{
    enum
    {
        SizeM = 23,
        SizeN = 37
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_f64, { SizeM, SizeN });

    val I = K.axis (SizeM), J = K.axis (SizeN), L = K.axis (11);
    val Three = I.num (3);
    double (*A)[SizeN] = some (yo_f64, SizeM * SizeN);
    buf B = makeBuffer (yo_f64, { SizeM, SizeN }, A);

    store (X (Three, J), X.num (100));
    store (X (I, Three), cast (I, yo_f64));
    store (X (plus (L, 5), plus (J, 0)), cast (J, yo_f64));
    store (X (I.num (SizeM - 1), I.num (SizeN - 1)), X.num (-1));
    store (X (I.num (0), mul (L, Three)), X.num (9));

    for (int E = 0; E < SizeN; E++)
        A[3][E] = 100;

    for (int E = 0; E < SizeM; E++)
        A[E][3] = E;

    for (int E = 0; E < 11 * SizeN; E++)
        A[5 + E / SizeN][E % SizeN] = E % SizeN;

    A[SizeM - 1][SizeN - 1] = -1;

    for (int E = 0; E < 11; E++)
        A[0][3 * E] = 9;

    if (RUN (K, B))
        EXPECT (B, yo_f64, SizeM * SizeN, A);
}

/* A part of one matrix fills another, of which a part changes after that.  */
static void
partCopy ()
{
    enum
    {
        SizeM = 40,
        SizeN = 9
    };

    fn K = Ctx->kernel ();
    val A = K.arg (yo_i32, { SizeM, SizeN });

    val X = K.arg (yo_i32, { SizeN, SizeN }), At;
    val I = K.axis (SizeN), J = K.axis (SizeN);
    int32_t (*B)[SizeN] = some (yo_i32, SizeM * SizeN), C[SizeN][SizeN];
    buf D = makeBuffer (yo_i32, { SizeN, SizeN }, nullptr);

    store (X (I, J), A (plus (I, 21), J));
    At = X (K.axis (5), plus (K.axis (6), 3));
    store (At, bnot (At));

    for (int P = 0; P < SizeN; P++)
    {
        for (int Q = 0; Q < SizeN; Q++)
            C[P][Q] = P < 5 && Q >= 3 ? ~B[P + 21][Q] : B[P + 21][Q];
    }

    if (RUN (K, makeBuffer (yo_i32, { SizeM, SizeN }, B), D))
        EXPECT (D, yo_i32, SizeN * SizeN, C);
}

/* Axes as numbers in several types.  */
static void
value ()
{
    enum
    {
        SizeM = 9,
        SizeN = 300
    };

    static const yo_type_t Types[]
        = { yo_u8, yo_i32, yo_u64, yo_f32, yo_f16, yo_bool, yo_index };

    for (size_t E = 0; E < std::size (Types); E++)
    {
        yo_type_t T = Types[E];
        fn K = Ctx->kernel ();
        val X = K.arg (T, { SizeM, SizeN });

        val I = K.axis (SizeM), J = K.axis (SizeN);
        val Sum = add (mul (I, I.num (7)), J);
        void *Want = allocate (bytes (T, SizeM * SizeN));
        buf B = makeBuffer (T, { SizeM, SizeN }, nullptr);

        store (X (I, J), cast (Sum, T));

        for (int64_t P = 0; P < SizeM * SizeN; P++)
        {
            Num V = { (uint64_t)(P / SizeN * 7 + P % SizeN), 0 };

            save (Want, T, P, computeCast (yo_index, T, V));
        }

        if (!RUN (K, B) || !EXPECT (B, T, SizeM * SizeN, Want))
            printf ("  type 0x%x\n", T);
    }
}

/* yo_bind makes a tensor, which can be used in several ways.  */
static void
bind ()
{
    enum
    {
        SizeM = 12,
        SizeN = 26
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeM, SizeN });

    val Y = K.arg (yo_i32, { SizeN, SizeM });

    val Z = K.arg (yo_i32, { SizeN });

    val I = K.axis (SizeM), J = K.axis (SizeN);
    val Turned = bind (mul (X (I, J), X.num (3)), { J, I });

    int32_t (*A)[SizeN] = some (yo_i32, SizeM * SizeN), First[SizeN][SizeM],
            Last[SizeN];

    buf B = makeBuffer (yo_i32, { SizeN, SizeM }, nullptr);
    buf C = makeBuffer (yo_i32, { SizeN }, nullptr);

    store (Y, add (Turned, X.num (1)));
    store (Z (J), Turned (J, I.num (5)));

    for (int P = 0; P < SizeN * SizeM; P++)
        First[P / SizeM][P % SizeM]
            = (int32_t)((uint32_t)A[P % SizeM][P / SizeM] * 3 + 1);

    for (int P = 0; P < SizeN; P++)
        Last[P] = (int32_t)((uint32_t)A[5][P] * 3);

    if (RUN (K, makeBuffer (yo_i32, { SizeM, SizeN }, A), B, C))
    {
        EXPECT (B, yo_i32, SizeN * SizeM, First);
        EXPECT (C, yo_i32, SizeN, Last);
    }
}

/* The most dimensions, some of length 1.  */
static void
rankEight ()
{
    static const int64_t Shape[8] = { 2, 1, 3, 2, 1, 2, 3, 5 };

    enum
    {
        SizeN = 360
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, Shape), Y = K.arg (yo_f32, Shape);
    val I[8];
    float *A = some (yo_f32, SizeN), Want[SizeN];
    buf B = makeBuffer (yo_f32, Shape, nullptr);

    for (int D = 0; D < 8; D++)
        I[D] = K.axis (Shape[D]);

    store (Y.get (ids ({ I, 8 })), neg (X.get (ids ({ I, 8 }))));

    for (int E = 0; E < SizeN; E++)
        Want[E] = -A[E];

    if (RUN (K, makeBuffer (yo_f32, Shape, A), B))
        EXPECT (B, yo_f32, SizeN, Want);
}

/* A value that was read before a store keeps the old elements.  */
static void
before ()
{
    enum
    {
        SizeN = 100
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN });

    val Y = K.arg (yo_i32, { SizeN });

    val I = K.axis (SizeN), Old = X (I);
    int32_t *A = some (yo_i32, SizeN), First[SizeN], Last[SizeN];
    buf B = makeBuffer (yo_i32, { SizeN }, A);
    buf C = makeBuffer (yo_i32, { SizeN }, nullptr);

    store (Old, X.num (6));
    store (Y (I), sub (X (I), Old));

    for (int E = 0; E < SizeN; E++)
    {
        First[E] = 6;
        Last[E] = (int32_t)(6 - (uint32_t)A[E]);
    }

    if (RUN (K, B, C))
    {
        EXPECT (B, yo_i32, SizeN, First);
        EXPECT (C, yo_i32, SizeN, Last);
    }
}

MAIN (TEST (transposes), TEST (permute), TEST (shifts), TEST (broadcast),
      TEST (fill), TEST (gather), TEST (computed), TEST (parts),
      TEST (partCopy), TEST (value), TEST (bind), TEST (rankEight),
      TEST (before))
