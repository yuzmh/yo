/* condition.cc - Conditions and loops with an unknown end.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Double all numbers while their sum is below a limit.  */
static void
whiles ()
{
    enum
    {
        SizeN = 1000
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN }), Limit = K.arg (yo_i32);
    val Count = K.arg (yo_i32), I = K.axis (SizeN);
    store (Count, Count.num (0));
    val Step = K.whilst (lt (sum (X (I), { I }), Limit));
    store (X, add (X, X));
    store (Count, cast (add (Step, Step.num (1)), yo_i32));
    K.endloop ();

    for (int32_t Most : { 0, 1000, 1001, 5000, 1 << 20 })
    {
        std::vector<int32_t> A (SizeN, 1);
        int32_t Runs = 0, Factor = 1;

        for (; Factor * SizeN < Most; Factor *= 2)
            ++Runs;

        buf B = makeBuffer (yo_i32, { SizeN }, A.data ());
        buf C = makeBuffer (yo_i32, {}, nullptr);

        for (int32_t &V : A)
            V = Factor;

        if (!RUN (K, B, makeBuffer (yo_i32, {}, &Most), C)
            || !EXPECT (B, yo_i32, SizeN, A.data ())
            || !EXPECT (C, yo_i32, 1, &Runs))
            printf ("  up to %d\n", Most);
    }
}

/* The root of numbers by the method of Newton, until it stands still.  The
   loop tests after each iteration, and exchanges its variables.  */
static void
converges ()
{
    enum
    {
        SizeN = 300
    };

    fn K = Ctx->kernel ();
    val A = K.arg (yo_f64, { SizeN }), Out = K.arg (yo_f64, { SizeN });

    val Runs = K.arg (yo_i32), I = K.axis (SizeN);
    val Now = K.var (yo_f64, { SizeN });

    store (Now, A);
    val Step = K.loop (100);
    val Next = mul (add (Now, div (A, Now)), A.num (0.5));
    val Change = reduce (yo_op_max, abs (sub (Next, Now)) (I), { I });

    store (Now, Next);
    store (Runs, cast (Step, yo_i32));
    K.endwhile (gt (Change, Change.num (1e-12)));
    store (Out, Now);

    double In[SizeN], Want[SizeN];

    for (int P = 0; P < SizeN; ++P)
    {
        In[P] = 1 + P;
        Want[P] = std::sqrt (In[P]);
    }

    buf B = makeBuffer (yo_f64, { SizeN }, nullptr);
    buf C = makeBuffer (yo_i32, {}, nullptr);
    RUN (K, makeBuffer (yo_f64, { SizeN }, In), B, C);
    NEAR (B, yo_f64, SizeN, Want, 1e-10);
    int32_t Number = 0;
    CHECK (C.read (&Number) && Number > 5 && Number < 20);
}

/* Blocks that change memory in one case, in both, or exchange it.  */
static void
blocks (int32_t First, int32_t Second)
{
    enum
    {
        SizeN = 77
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN }), Y = K.arg (yo_i32, { SizeN });

    val P = K.arg (yo_i32), Q = K.arg (yo_i32);
    val I = K.axis (SizeN), Zero = P.num (0);
    val Last = I.num (SizeN - 1);

    K.when (gt (P, Zero),
            [&]
            {
                val Old = add (X, Zero);
                store (X, Y);
                store (Y, Old);
                K.when (
                    gt (Q, Zero),
                    [&] { store (X (I), add (Y (sub (Last, I)), X (I))); },
                    [&] { store (Y, mul (X, Y)); });
            });

    K.begin (eq (P, Q));
    K.other ();
    store (Y (I), sub (Y (sub (Last, I)), Q));
    K.end ();
    store (X (I), add (X (I), Y (sub (Last, I))));

    int32_t A[SizeN], B[SizeN], C[SizeN];

    for (int J = 0; J < SizeN; ++J)
    {
        A[J] = 3 * J + 1;
        B[J] = 100 - J * J;
    }

    buf In = makeBuffer (yo_i32, { SizeN }, A),
        Out = makeBuffer (yo_i32, { SizeN }, B);

    if (First > 0)
    {
        std::swap (A, B);

        for (int J = 0; J < SizeN; ++J)
        {
            if (Second > 0)
                A[J] += B[SizeN - 1 - J];
            else
                B[J] *= A[J];
        }
    }

    if (First != Second)
    {
        memcpy (C, B, sizeof C);

        for (int J = 0; J < SizeN; ++J)
            B[J] = C[SizeN - 1 - J] - Second;
    }

    for (int J = 0; J < SizeN; ++J)
        A[J] += B[SizeN - 1 - J];

    /* Twice, as a launch must leave the memory in its places.  */
    if (!RUN (K, In, Out, makeBuffer (yo_i32, {}, &First),
              makeBuffer (yo_i32, {}, &Second))
        || !EXPECT (In, yo_i32, SizeN, A) || !EXPECT (Out, yo_i32, SizeN, B))
        printf ("  with %d and %d\n", First, Second);
}

static void
branches ()
{
    for (int32_t First : { 0, 1, 5 })
    {
        for (int32_t Second : { 0, 1 })
            blocks (First, Second);
    }
}

/* Conditions in loops, loops in conditions, and loops in loops.  The
   numbers of Collatz need as many iterations as the data says.  */
static void
nested ()
{
    enum
    {
        SizeN = 40
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i64, { SizeN }), Out = K.arg (yo_i64, { SizeN });

    val V = K.var (yo_i64), Count = K.var (yo_i64);
    val One = V.num (1), Two = V.num (2);

    K.loop (SizeN,
            [&] (val J)
            {
                store (V, X (J));
                store (Count, V.num (0));
                K.whilst (ne (V, One),
                          [&] (val)
                          {
                              K.when (
                                  eq (rem (V, Two), One), [&]
                                  { store (V, add (mul (V, V.num (3)), One)); },
                                  [&] { store (V, div (V, Two)); });

                              store (Count, add (Count, One));
                          });

                K.when (gt (Count, V.num (10)),
                        [&]
                        {
                            K.loop (3, [&] (val)
                                    { store (Count, add (Count, Count)); });
                        });

                store (Out (J), Count);
            });

    int64_t A[SizeN], Want[SizeN];

    for (int64_t J = 0; J < SizeN; ++J)
    {
        A[J] = J + 1;
        Want[J] = 0;

        for (int64_t N = A[J]; N != 1; ++Want[J])
            N = N % 2 ? 3 * N + 1 : N / 2;

        if (Want[J] > 10)
            Want[J] *= 8;
    }

    buf B = makeBuffer (yo_i64, { SizeN }, nullptr);
    RUN (K, makeBuffer (yo_i64, { SizeN }, A), B);
    EXPECT (B, yo_i64, SizeN, Want);

    /* A saved kernel has its conditions too.  */
    std::string Bytes = K.save ();
    fn Again = Ctx->load (Bytes);
    B.fill (0);
    RUN (Again, makeBuffer (yo_i64, { SizeN }, A), B);
    EXPECT (B, yo_i64, SizeN, Want);
}

/* Stores and updates for some indices only.  */
static void
masks ()
{
    enum
    {
        SizeN = 5000,
        Bins = 16
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { SizeN }), Y = K.arg (yo_i32, { SizeN });

    val Sums = K.arg (yo_i32, { Bins }), Any = K.arg (yo_i32, { Bins });

    val All = K.arg (yo_i32), I = K.axis (SizeN);
    val V = X (I), Zero = V.num (0), At = cast (V, yo_index);
    val Inside = band (ge (V, Zero), lt (V, V.num (Bins)));

    storeif (gt (X, Zero), Y, add (X, Y));
    storeif (lt (V, Zero), Y (I), sub (Y (I), V.num (7)));
    updateif (yo_op_add, Inside, Sums (At), Y (I));
    storeif (Inside, Any (At), V);
    updateif (yo_op_max, lt (V, Zero), All, V);
    updateif (yo_op_add, Inside, Y (I), V.num (100));

    std::vector<int32_t> A (SizeN), B (SizeN);
    int32_t WantSums[Bins], WantAny[Bins], Most = -1000;

    for (int J = 0; J < Bins; ++J)
        WantSums[J] = WantAny[J] = -J;

    for (int J = 0; J < SizeN; ++J)
    {
        /* Far outside of the bins, too.  */
        A[J] = int32_t (between (0, 3) ? between (-20, 30)
                                       : between (-1e9, 1e9));

        B[J] = J;
    }

    buf BufY = makeBuffer (yo_i32, { SizeN }, B.data ());
    buf BufSums = makeBuffer (yo_i32, { Bins }, WantSums);
    buf BufAny = makeBuffer (yo_i32, { Bins }, WantAny);
    buf BufAll = makeBuffer (yo_i32, {}, &Most);

    for (int J = 0; J < SizeN; ++J)
    {
        int32_t N = A[J];
        B[J] += N > 0 ? N : N < 0 ? -7 : 0;

        if (N < 0)
            Most = std::max (Most, N);

        if (N < 0 || N >= Bins)
            continue;

        WantSums[N] += B[J];
        WantAny[N] = N;
        B[J] += 100;
    }

    RUN (K, makeBuffer (yo_i32, { SizeN }, A.data ()), BufY, BufSums, BufAny,
         BufAll);

    EXPECT (BufY, yo_i32, SizeN, B.data ());
    EXPECT (BufSums, yo_i32, Bins, WantSums);
    EXPECT (BufAny, yo_i32, Bins, WantAny);
    EXPECT (BufAll, yo_i32, 1, &Most);
}

/* Check that BUILD is refused with an error that has TEXT in it.  */
template <typename Fn>
static void
refused (const char *Text, Fn &&Build)
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { 8 });

    Build (K, X, K.axis (8));

    if (!CHECK (!K.compile ()) || !CHECK (strstr (yo_error (), Text)))
        printf ("  %s\n", yo_error ());
}

static void
mistakes ()
{
    using T = val;
    refused ("single bool",
             [] (fn K, T X, T I) { K.begin (eq (X (I), X (I))); });

    refused ("single bool", [] (fn K, T X, T) { K.begin (X.num (1)); });

    refused ("does not depend",
             [] (fn K, T X, T) { K.whilst (lt (X.num (0), X.num (1))); });

    refused ("does not depend",
             [] (fn K, T X, T I)
             {
                 T Old = sum (X (I), { I });

                 store (X, X.num (0));
                 K.whilst (lt (Old, X.num (1)));
             });

    refused ("no condition",
             [] (fn K, T, T)
             {
                 K.loop (2);
                 K.end ();
             });

    refused ("no loop",
             [] (fn K, T X, T I)
             {
                 K.begin (gt (sum (X (I), { I }), X.num (1)));
                 K.endloop ();
             });

    refused ("no end", [] (fn K, T X, T I)
             { K.begin (gt (sum (X (I), { I }), X.num (1))); });

    refused ("after its end",
             [] (fn K, T X, T I)
             {
                 K.begin (gt (sum (X (I), { I }), X.num (1)));
                 T V = add (X, X);
                 K.other ();
                 store (X, V);
                 K.end ();
             });

    refused ("missing", [] (fn K, T, T) { K.begin ({}); });
}

MAIN (TEST (whiles), TEST (converges), TEST (branches), TEST (nested),
      TEST (masks), TEST (mistakes))
