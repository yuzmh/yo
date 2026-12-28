/* update.cc - Updates of elements.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Count N numbers of type T into BINS bins.  */
static void
histogram (yo_type_t T, int64_t N, int64_t Bins)
{
    fn K = Ctx->kernel ();
    val X = K.arg (T, { N });

    val Y = K.arg (yo_i32, { Bins });

    val I = K.axis (N), At = cast (X (I), yo_index);
    void *A = allocate (bytes (T, N));
    int32_t *Want = allocate (4 * (size_t)Bins);
    buf B;

    for (int64_t J = 0; J < Bins; J++)
        Want[J] = (int32_t)J;

    B = makeBuffer (yo_i32, { Bins }, Want);

    update (yo_op_add, Y (At), Y.num (1));

    for (int64_t J = 0; J < N; J++)
    {
        int64_t Bin = between (0, Bins - 1);

        save (A, T, J, Num{ (uint64_t)Bin, 0 });

        Want[Bin]++;
    }

    if (!RUN (K, makeBuffer (T, { N }, A), B)
        || !EXPECT (B, yo_i32, Bins, Want))
        printf ("  %lld numbers in %lld bins\n", (long long)N, (long long)Bins);
}

static void
histograms ()
{
    histogram (yo_u8, 1, 256);
    histogram (yo_u8, 1000, 256);
    histogram (yo_u8, 1000003, 256);
    histogram (yo_i32, 300000, 1);
    histogram (yo_i32, 300000, 100000);
    histogram (yo_bool, 100001, 2);
}

/* Enough updates for copies of the result that parts of the device share.  */
static void
many (yo_type_t T, yo_binop_t Op, int64_t N, int64_t Rows, int64_t Bins)
{
    fn K = Ctx->kernel ();
    val P = K.arg (yo_i32, { Rows, N }), Y = K.arg (T, { 3, Bins });

    val I = K.axis (Rows), J = K.axis (N), At = P (I, J);
    int32_t *Place = allocate (4 * (size_t)(Rows * N));
    void *Want = allocate (bytes (T, 3 * Bins));

    for (int64_t X = 0; X < 3 * Bins; X++)
        save (Want, T, X, Num{ 5, 5 });

    buf B = makeBuffer (T, { 3, Bins }, Want);

    /* Every seventh place has no update.  */
    updateif (Op, ne (At % 7, At.num (3)),
              Y (cast (I % 3, yo_index), cast (At, yo_index)),
              cast (At % 16 + cast (J % 4, yo_i32), T));

    for (int64_t X = 0; X < Rows; X++)
    {
        for (int64_t Z = 0; Z < N; Z++)
        {
            int32_t Bin = (int32_t)between (0, Bins - 1);
            Place[X * N + Z] = Bin;

            if (Bin % 7 == 3)
                continue;

            int64_t V = Bin % 16 + Z % 4, To = X % 3 * Bins + Bin;
            save (Want, T, To,
                  computeBinary (Op, T, load (Want, T, To),
                                 Num{ (uint64_t)V, (double)V }));
        }
    }

    if (!RUN (K, makeBuffer (yo_i32, { Rows, N }, Place), B)
        || !EXPECT (B, T, 3 * Bins, Want))
        printf ("  operation %d on type 0x%x\n", int (Op), T);
}

static void
shared ()
{
    for (yo_type_t T : { yo_i32, yo_u32, yo_i64, yo_f32, yo_f64 })
    {
        many (T, yo_op_add, 100003, 5, 11);
        many (T, yo_op_max, 65536, 8, 600);
        many (T, yo_op_min, 77777, 6, 50);
    }

    many (yo_u32, yo_op_xor, 99999, 7, 40);
    many (yo_i32, yo_op_add, 1 << 20, 1, 300);
}

/* All operations and types, with a value for each index.  */
static void
kind (yo_binop_t Op, yo_type_t T, int64_t N)
{
    enum
    {
        BINS = 17
    };

    fn K = Ctx->kernel ();
    val X = K.arg (T, { N }), Y = K.arg (T, { BINS });

    val P = K.arg (yo_u8, { N }), I = K.axis (N);
    void *A = some (T, N), *Want = some (T, BINS);
    uint8_t *Place = allocate ((size_t)N);
    buf B = makeBuffer (T, { BINS }, Want);

    update (Op, Y (cast (P (I), yo_index)), X (I));

    for (int64_t J = 0; J < N; J++)
    {
        Num Old, V = load (A, T, J);

        /* Products of floats need few digits.  */
        if (Op == yo_op_mul)
        {
            V.F = between (0, 1) ? 1 : between (0, 1) ? -2 : 0.5;
            save (A, T, J, V);
        }

        Place[J] = (uint8_t)between (0, BINS - 1);
        Old = load (Want, T, Place[J]);
        save (Want, T, Place[J], computeBinary (Op, T, Old, V));
    }

    if (!RUN (K, makeBuffer (T, { N }, A), B, makeBuffer (yo_u8, { N }, Place))
        || !NEAR (B, T, BINS, Want, isReal (T) ? 1e-300 : 0))
        printf ("  operation %d with %lld elements of type 0x%x\n", int (Op),
                (long long)N, T);
}

static void
kinds ()
{
    static const yo_type_t Types[]
        = { yo_bool, yo_uint (4), yo_i8,  yo_u8,  yo_i16, yo_i32,
            yo_u32,  yo_u64,      yo_f16, yo_f32, yo_f64 };

    for (int Number = int (yo_op_add); Number <= int (yo_op_xor); Number++)
    {
        yo_binop_t Op = yo_binop_t (Number);

        for (size_t I = 0; I < std::size (Types); I++)
        {
            if (!isReal (Types[I]) || Op < yo_op_and)
                kind (Op, Types[I], 100);
        }
    }
}

/* Enough for several threads.  */
static void
large ()
{
    static const yo_type_t Types[] = { yo_uint (4), yo_i16, yo_i64, yo_f64 };

    for (size_t I = 0; I < std::size (Types); I++)
    {
        kind (yo_op_add, Types[I], 200001);
        kind (yo_op_max, Types[I], 200001);
    }
}

/* Each index has a place of its own, or all have the same one.  */
static void
plain ()
{
    enum
    {
        SizeM = 13,
        SizeN = 40
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { SizeM, SizeN });

    val Y = K.arg (yo_f32, { SizeM, SizeN });

    val Z = K.arg (yo_f32, { SizeM });

    val W = K.arg (yo_f32, {});

    val I = K.axis (SizeM), J = K.axis (SizeN), V = X (I, J);
    float (*A)[SizeN] = some (yo_f32, SizeM * SizeN),
          (*B)[SizeN] = some (yo_f32, SizeM * SizeN);

    float *C = some (yo_f32, SizeM), D = 3;
    buf E[4]
        = { makeBuffer (yo_f32, { SizeM, SizeN }, A),
            makeBuffer (yo_f32, { SizeM, SizeN }, B),
            makeBuffer (yo_f32, { SizeM }, C), makeBuffer (yo_f32, {}, &D) };

    update (yo_op_mul, Y (I, J), V);
    update (yo_op_add, Z (I), V);
    update (yo_op_add, W, V);

    for (int P = 0; P < SizeM * SizeN; P++)
    {
        B[P / SizeN][P % SizeN] *= A[P / SizeN][P % SizeN];
        C[P / SizeN] += A[P / SizeN][P % SizeN];
        D += A[P / SizeN][P % SizeN];
    }

    if (RUN (K, E[0], E[1], E[2], E[3]))
    {
        NEAR (E[1], yo_f32, SizeM * SizeN, B, 1e-300);
        NEAR (E[2], yo_f32, SizeM, C, 1e-300);
        NEAR (E[3], yo_f32, 1, &D, 1e-300);
    }
}

/* Positions from two axes, as in a transposed convolution.  */
static void
overlap ()
{
    enum
    {
        SizeM = 90,
        SizeN = 5
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeM });

    val F = K.arg (yo_i32, { SizeN });

    val Y = K.arg (yo_i32, { SizeM + SizeN - 1 });

    val I = K.axis (SizeM), J = K.axis (SizeN);
    uint32_t *A = some (yo_i32, SizeM), *B = some (yo_i32, SizeN),
             C[SizeM + SizeN - 1] = { 0 };

    buf D = makeBuffer (yo_i32, { SizeM + SizeN - 1 }, nullptr);

    store (Y, Y.num (0));
    update (yo_op_add, Y (add (I, J)), mul (X (I), F (J)));

    for (int P = 0; P < SizeM * SizeN; P++)
        C[P / SizeN + P % SizeN] += A[P / SizeN] * B[P % SizeN];

    if (RUN (K, makeBuffer (yo_i32, { SizeM }, A),
             makeBuffer (yo_i32, { SizeN }, B), D))
        EXPECT (D, yo_i32, SizeM + SizeN - 1, C);
}

/* Without an operation, one of the values stays.  */
static void
collide ()
{
    enum
    {
        SizeN = 1000,
        BINS = 7
    };

    fn K = Ctx->kernel ();
    val Y = K.arg (yo_i32, { BINS + 1 }), I = K.axis (SizeN);
    int32_t Have[BINS + 1] = { 0 };
    buf B = makeBuffer (yo_i32, { BINS + 1 }, Have);

    store (Y (rem (I, I.num (BINS))), add (cast (I, yo_i32), Y.num (BINS)));

    if (!RUN (K, B))
        return;

    CHECK (B.read (Have));
    CHECK (Have[BINS] == 0);

    for (int J = 0; J < BINS; J++)
        CHECK (Have[J] >= BINS && Have[J] < SizeN + BINS
               && Have[J] % BINS == J);
}

/* An update that reads what it changes sees only old elements.  */
static void
readOld ()
{
    enum
    {
        SizeN = 64
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN }), I = K.axis (SizeN);
    val Half = div (I, I.num (2));
    uint32_t *A = some (yo_i32, SizeN), B[SizeN];
    buf C = makeBuffer (yo_i32, { SizeN }, A);

    update (yo_op_add, X (Half), X (I));
    memcpy (B, A, sizeof B);

    for (int E = 0; E < SizeN; E++)
        B[E / 2] += A[E];

    if (RUN (K, C))
        EXPECT (C, yo_i32, SizeN, B);
}

/* Types between the powers of two wrap around at their own width.  */
static void
narrow ()
{
    static const yo_type_t Types[]
        = { yo_sint (3),  yo_uint (3),  yo_sint (12),
            yo_uint (12), yo_sint (17), yo_uint (33) };

    enum
    {
        SizeN = 41
    };

    for (size_t E = 0; E < std::size (Types); E++)
    {
        yo_type_t T = Types[E];
        fn K = Ctx->kernel ();
        val X = K.arg (T, { SizeN }), Y = K.arg (T, { SizeN });

        val I = K.axis (SizeN), At = X (rem (I, I.num (SizeN)));
        void *A = some (T, SizeN), *B = some (T, SizeN);
        buf C = makeBuffer (T, { SizeN }, A);

        update (yo_op_add, At, Y (I));
        update (yo_op_min, At, X.num (1));

        for (int64_t J = 0; J < SizeN; J++)
        {
            Num V
                = computeBinary (yo_op_add, T, load (A, T, J), load (B, T, J));

            save (A, T, J, computeBinary (yo_op_min, T, V, Num{ 1, 1 }));
        }

        if (!RUN (K, C, makeBuffer (T, { SizeN }, B))
            || !EXPECT (C, T, SizeN, A))
            printf ("  type 0x%x\n", T);
    }
}

/* A part of one tensor fills another, which an update changes after that.  */
static void
partCopy ()
{
    enum
    {
        SizeN = 9
    };

    fn K = Ctx->kernel ();
    val A = K.arg (yo_i32, { 2 * SizeN });

    val X = K.arg (yo_i32, { SizeN }), I = K.axis (SizeN);
    int32_t *B = some (yo_i32, 2 * SizeN), C[SizeN];
    buf D = makeBuffer (yo_i32, { SizeN }, nullptr);

    store (X (I), A (add (I, I.num (4))));
    update (yo_op_max, X (div (I, I.num (2))), X.num (0));

    for (int E = 0; E < SizeN; E++)
        C[E] = E <= (SizeN - 1) / 2 && B[E + 4] < 0 ? 0 : B[E + 4];

    if (RUN (K, makeBuffer (yo_i32, { 2 * SizeN }, B), D))
        EXPECT (D, yo_i32, SizeN, C);
}

MAIN (TEST (histograms), TEST (shared), TEST (kinds), TEST (large),
      TEST (plain), TEST (overlap), TEST (collide), TEST (readOld),
      TEST (narrow), TEST (partCopy))
