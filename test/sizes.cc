/* sizes.cc - Lengths that only a launch knows.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Each kernel is built twice: with known lengths, and once with unknown
   ones.  Both have to compute the same.  */

#include "test.h"
#include <functional>

/* A kernel that grows, and its arguments.  */
struct Builder
{
    fn K;
    std::vector<std::pair<yo_type_t, std::vector<int64_t>>> Args;

    val
    add (yo_type_t Ty, std::vector<int64_t> Shape)
    {
        Args.push_back ({ Ty, Shape });

        return K.arg (Ty, Shape);
    }
};

struct Lengths
{
    int64_t N, M, L;
};

using BuildFn = std::function<void (Builder &, int64_t, int64_t, int64_t)>;

/* Return small whole numbers, for which the order of a sum does not
   matter.  */
static Memory
numbers (yo_type_t Ty, int64_t Count)
{
    if (!isReal (Ty))
        return some (Ty, Count);

    Memory Out = allocate (bytes (Ty, Count));

    for (int64_t I = 0; I < Count; ++I)
        save (Out, Ty, I, Num{ 0, (long double)(between (-4, 4)) });

    return Out;
}

/* Compare the kernel that BUILD adds for all lengths of ALL.  */
static void
compare (const char *What, const BuildFn &Build, std::vector<Lengths> All)
{
    Builder Open{ Ctx->kernel (), {} };
    int64_t N = Open.K.dyn (), M = Open.K.dyn (), L = Open.K.dyn ();

    /* Every length needs a place, even if this kernel does not use it.  */
    Open.add (yo_u8, { N, M, L });

    Build (Open, N, M, L);

    if (!CHECK (Open.K.compile ()))
    {
        printf ("  %s: %s\n", What, yo_error ());

        return;
    }

    for (Lengths Now : All)
    {
        Builder Fixed{ Ctx->kernel (), {} };
        Fixed.add (yo_u8, { Now.N, Now.M, Now.L });

        Build (Fixed, Now.N, Now.M, Now.L);

        listof<buf> A, B;

        for (auto &[Ty, Shape] : Fixed.Args)
        {
            int64_t Count = 1;

            for (int64_t Length : Shape)
                Count *= Length;

            void *Data = numbers (Ty, Count);
            A.push_back (Ctx->bufnew (Ty, Shape));
            CHECK (A.back ().write (Data));
            B.push_back (Ctx->bufnew (Ty, Shape));
            CHECK (B.back ().write (Data));
        }

        bool Good = CHECK (Fixed.K.launch (A)) && CHECK (Open.K.launch (B));

        for (size_t I = 0; I < A.size () && Good; ++I)
        {
            size_t Size = A[I].size ();
            std::vector<char> X (Size), Y (Size);
            Good = CHECK (A[I].read (X.data ()))
                   && CHECK (B[I].read (Y.data ())) && CHECK (X == Y);

            if (!Good)
                printf ("  argument %zu\n", I);
        }

        if (!Good)
        {
            printf ("  %s with lengths %lld, %lld, %lld: %s\n", What,
                    (long long)Now.N, (long long)Now.M, (long long)Now.L,
                    yo_error ());

            return;
        }
    }
}

static const std::vector<Lengths> Usual
    = { { 1, 1, 1 },    { 7, 8, 9 },     { 16, 1, 33 },
        { 2, 65, 3 },   { 48, 48, 48 },  { 100, 40, 7 },
        { 3, 200, 70 }, { 130, 67, 35 }, { 257, 129, 90 } };
static const std::vector<Lengths> Long
    = { { 1, 1, 1 },     { 31, 1, 2 },     { 1000, 2, 1 },
        { 3, 20011, 1 }, { 100003, 1, 1 }, { 1 << 20, 1, 1 } };

static void
elements ()
{
    compare (
        "sum of two",
        [] (Builder &B, int64_t N, int64_t, int64_t)
        {
            val X = B.add (yo_f32, { N }), Y = B.add (yo_f32, { N });

            store (Y, add (mul (X, X.num (3)), Y));
        },
        Long);

    compare (
        "rows and columns",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_i32, { N, M }), Row = B.add (yo_i32, { M });

            val Col = B.add (yo_i32, { N }), Out = B.add (yo_i32, { N, M });

            val I = B.K.axis (N), J = B.K.axis (M);
            store (Out (I, J), add (mul (X (I, J), Row (J)),
                                    add (Col (I), cast (sub (J, I), yo_i32))));
        },
        Usual);

    compare (
        "known rows",
        [] (Builder &B, int64_t N, int64_t, int64_t)
        {
            val X = B.add (yo_f64, { N, 13 }), Out = B.add (yo_f64, { N, 13 });

            store (Out, mul (X, X));
        },
        Usual);

    compare (
        "types",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_i8, { N, M }), Y = B.add (yo_i64, { N, M });

            val Z = B.add (yo_u16, { M, N });

            val I = B.K.axis (N), J = B.K.axis (M);
            store (Y (I, J), mul (cast (X (I, J), yo_i64), Y (I, J)));
            store (Z (J, I), cast (Y (I, J), yo_u16));
        },
        Usual);
}

/* Lengths with constants, and the length itself as a number.  */
static void
parts ()
{
    compare (
        "stencil",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_i32, { N + 2, M + 2 }),
                Y = B.add (yo_i32, { N, M });

            val I = B.K.axis (N), J = B.K.axis (M);
            val One = I.num (1), Two = I.num (2);
            val P = add (I, One), Q = add (J, One);
            store (Y (I, J), add (add (X (I, Q), X (add (I, Two), Q)),
                                  add (X (P, J), X (P, add (J, Two)))));

            store (X (P, Q), Y (I, J));
        },
        Usual);

    compare (
        "reversed",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_f32, { N, M }), Y = B.add (yo_f32, { N, M });

            val I = B.K.axis (N), J = B.K.axis (M);
            val Last = sub (B.K.len (M), J.num (1));
            store (Y (I, J),
                   add (X (I, sub (Last, J)), cast (B.K.len (N), yo_f32)));
        },
        Usual);
}

static void
reductions ()
{
    compare (
        "sum",
        [] (Builder &B, int64_t N, int64_t, int64_t)
        {
            val X = B.add (yo_f32, { N }), Y = B.add (yo_f32, { N }),
                S = B.add (yo_f32, {});

            val I = B.K.axis (N);
            store (S, sum (mul (X (I), Y (I)), { I }));
        },
        Long);

    compare (
        "along and across",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_f32, { N, M }), Rows = B.add (yo_f32, { N });

            val Cols = B.add (yo_f32, { M }), Most = B.add (yo_f32, {});

            val I = B.K.axis (N), J = B.K.axis (M);
            store (Rows (I), sum (X (I, J), { J }));
            store (Cols (J), sum (X (I, J), { I }));
            store (Most, reduce (yo_op_max, X (I, J), { I, J }));
        },
        Usual);

    compare (
        "less than the sum of a row",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_i32, { N, M });

            val I = B.K.axis (N), J = B.K.axis (M);
            val K = B.K.axis (M);
            store (X (I, J), sub (X (I, J), sum (X (I, K), { K })));
        },
        Usual);
}

static void
products ()
{
    for (yo_type_t Ty : { yo_f32, yo_f64, yo_i32, yo_i8 })
    {
        compare (
            "product",
            [&] (Builder &B, int64_t N, int64_t M, int64_t L)
            {
                val X = B.add (Ty, { N, L }), Y = B.add (Ty, { L, M });

                val Z = B.add (Ty == yo_i8 ? yo_i32 : Ty, { N, M });

                val I = B.K.axis (N), J = B.K.axis (M);
                val K = B.K.axis (L);
                val V = X (I, K), W = Y (K, J);

                if (Ty == yo_i8)
                    V = cast (V, yo_i32), W = cast (W, yo_i32);

                store (Z (I, J), sum (mul (V, W), { K }));
            },
            Usual);
    }

    compare (
        "turned product",
        [] (Builder &B, int64_t N, int64_t M, int64_t L)
        {
            val X = B.add (yo_f32, { L, N }), Y = B.add (yo_f32, { M, L });

            val Z = B.add (yo_f32, { N, M });

            val I = B.K.axis (N), J = B.K.axis (M);
            val K = B.K.axis (L);
            store (Z (I, J),
                   add (Z (I, J), sum (mul (X (K, I), Y (J, K)), { K })));
        },
        Usual);

    compare (
        "one dynamic length",
        [] (Builder &B, int64_t N, int64_t, int64_t)
        {
            val X = B.add (yo_f32, { N, 64 }), Y = B.add (yo_f32, { 64, 96 });

            val Z = B.add (yo_f32, { N, 96 });

            val I = B.K.axis (N), J = B.K.axis (96);
            val K = B.K.axis (64);
            store (Z (I, J), sum (mul (X (I, K), Y (K, J)), { K }));
        },
        Usual);

    compare (
        "matrix and vector",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_f32, { N, M }), Y = B.add (yo_f32, { M });

            val Z = B.add (yo_f32, { N }), W = B.add (yo_f32, { M });

            val I = B.K.axis (N), J = B.K.axis (M);
            store (Z (I), sum (mul (X (I, J), Y (J)), { J }));
            store (W (J), sum (mul (X (I, J), Z (I)), { I }));
        },
        Usual);
}

static void
turns ()
{
    for (yo_type_t Ty : { yo_u8, yo_f32, yo_f64 })
    {
        compare (
            "transposition",
            [&] (Builder &B, int64_t N, int64_t M, int64_t L)
            {
                val X = B.add (Ty, { N, M, L }), Y = B.add (Ty, { L, M, N });

                val I = B.K.axis (N), J = B.K.axis (M);
                val K = B.K.axis (L);
                store (Y (K, J, I), X (I, J, K));
            },
            Usual);
    }
}

/* Results that are too large for the caches, in rows of whole lines or
   not.  */
static void
large ()
{
    compare ("large transposition",
             [] (Builder &B, int64_t N, int64_t M, int64_t)
             {
                 val X = B.add (yo_f32, { M, N }), Y = B.add (yo_f32, { N, M });

                 val I = B.K.axis (N), J = B.K.axis (M);
                 store (Y (I, J), X (J, I));
             },
             { { 2064, 2048, 1 },
               { 2048, 2057, 1 },
               { 4500, 1008, 1 },
               { 100, 96, 1 } });

    compare ("large sum",
             [] (Builder &B, int64_t N, int64_t M, int64_t)
             {
                 val X = B.add (yo_u8, { N, M }), Y = B.add (yo_i32, { N, M });

                 store (Y, cast (X, yo_i32) * 3 + 1);
             },
             { { 3001, 4096, 1 }, { 3000, 4099, 1 }, { 7, 64, 1 } });
}

/* Products whose last blocks are not whole, against plain loops.  */
static void
edges ()
{
    for (Lengths Now : std::vector<Lengths>{ { 13, 300, 200 },
                                             { 100, 100, 100 },
                                             { 131, 77, 301 },
                                             { 3, 5, 700 },
                                             { 200, 130, 129 } })
    {
        for (yo_type_t Ty : { yo_f32, yo_i8 })
        {
            yo_type_t To = Ty == yo_i8 ? yo_i32 : Ty;
            auto [N, M, L] = Now;
            auto *X = static_cast<char *> (numbers (Ty, N * L));
            auto *Y = static_cast<char *> (numbers (Ty, L * M));
            std::vector<int> Want (size_t (N * M));
            auto Get = [&] (const char *P, int64_t I)
            {
                return Ty == yo_i8
                           ? int (P[I])
                           : int (reinterpret_cast<const float *> (P)[I]);
            };

            for (int64_t I = 0; I < N; ++I)
                for (int64_t K = 0; K < L; ++K)
                    for (int64_t J = 0; J < M; ++J)
                        Want[size_t (I * M + J)]
                            += Get (X, I * L + K) * Get (Y, K * M + J);

            for (bool IsOpen : { false, true })
            {
                /* The second kernel adds to its result.  */
                for (bool Adds : { false, true })
                {
                    fn K = Ctx->kernel ();
                    int64_t A = N, B = M, C = L;

                    if (IsOpen)
                    {
                        A = K.dyn ();
                        B = K.dyn ();
                        C = K.dyn ();
                    }

                    val P = K.arg (Ty, { A, C }), Q = K.arg (Ty, { C, B });

                    val Z = K.arg (To, { A, B });

                    val I = K.axis (A), J = K.axis (B), H = K.axis (C);
                    val V = sum (mul (cast (P (I, H), To), cast (Q (H, J), To)),
                                 { H });

                    store (Z (I, J), Adds ? add (Z (I, J), V) : V);

                    buf Bufs[] = { Ctx->bufnew (Ty, { N, L }),
                                   Ctx->bufnew (Ty, { L, M }),
                                   Ctx->bufnew (To, { N, M }) };

                    CHECK (Bufs[0].write (X) && Bufs[1].write (Y)
                           && Bufs[2].fill (0));

                    for (int Run = 0; Run < 2; ++Run)
                        CHECK (K (Bufs[0], Bufs[1], Bufs[2]));

                    std::vector<char> Got (Bufs[2].size ());
                    CHECK (Bufs[2].read (Got.data ()));
                    bool Good = true;

                    for (size_t At = 0; At < Want.size (); ++At)
                    {
                        int Now
                            = To == yo_i32
                                  ? reinterpret_cast<int *> (Got.data ())[At]
                                  : int (reinterpret_cast<float *> (
                                        Got.data ())[At]);

                        Good &= Now == Want[At] * (Adds ? 2 : 1);
                    }

                    if (!CHECK (Good))
                        printf ("  %lld x %lld x %lld, dynamic %d, adds %d\n",
                                (long long)N, (long long)M, (long long)L,
                                IsOpen, Adds);
                }
            }
        }
    }
}

/* Products of bits whose sums do not end at a whole word.  */
static void
words ()
{
    constexpr int64_t N = 130, M = 128;

    for (int64_t L : { 64, 100, 700, 1000 })
    {
        std::vector<uint8_t> X (size_t (N * L)), Y (size_t (L * M));

        for (std::vector<uint8_t> *All : { &X, &Y })
            for (uint8_t &V : *All)
                V = uint8_t (between (0, 1));

        Memory A = allocate (bytes (yo_bool, N * L)),
               B = allocate (bytes (yo_bool, L * M));

        for (int64_t I = 0; I < N * L; ++I)
            save (A, yo_bool, I, Num{ X[size_t (I)], 0 });

        for (int64_t I = 0; I < L * M; ++I)
            save (B, yo_bool, I, Num{ Y[size_t (I)], 0 });

        fn K = Ctx->kernel ();
        val P = K.arg (yo_bool, { N, L }), Q = K.arg (yo_bool, { L, M });

        val Z = K.arg (yo_i32, { N, M });

        val I = K.axis (N), J = K.axis (M), H = K.axis (L);
        store (Z (I, J), sum (cast (P (I, H) & Q (H, J), yo_i32), { H }));
        buf Bufs[] = { Ctx->bufnew (yo_bool, { N, L }),
                       Ctx->bufnew (yo_bool, { L, M }),
                       Ctx->bufnew (yo_i32, { N, M }) };

        CHECK (Bufs[0].write (A) && Bufs[1].write (B));
        CHECK (K (Bufs[0], Bufs[1], Bufs[2]));
        std::vector<int> Got (size_t (N * M));
        CHECK (Bufs[2].read (Got.data ()));
        bool Good = true;

        for (int64_t R = 0; R < N; ++R)
            for (int64_t C = 0; C < M; ++C)
            {
                int Want = 0;

                for (int64_t T = 0; T < L; ++T)
                    Want += X[size_t (R * L + T)] & Y[size_t (T * M + C)];

                Good &= Got[size_t (R * M + C)] == Want;
            }

        CHECK (Good);
    }
}

static void
updates ()
{
    compare (
        "histogram",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_u8, { N, M }), Bins = B.add (yo_i32, { 256 });

            val I = B.K.axis (N), J = B.K.axis (M);
            update (yo_op_add, Bins (cast (X (I, J), yo_index)), Bins.num (1));
        },
        Usual);

    compare (
        "sums of groups",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_u32, { N }), Y = B.add (yo_i32, { M });

            val I = B.K.axis (N);
            val At = rem (cast (X (I), yo_index), B.K.len (M));
            updateif (yo_op_add, ge (At, At.num (0)), Y (At),
                      cast (X (I), yo_i32));
        },
        Usual);
}

/* Memory that only the launch can place, in loops and in conditions.  */
static void
loops ()
{
    compare (
        "exchange",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_i32, { N, M });

            val V = B.K.var (yo_i32, { N, M });

            val W = B.K.var (yo_i32, { M, N });

            val I = B.K.axis (N), J = B.K.axis (M);
            store (V, X);
            B.K.loop (5,
                      [&] (val Step)
                      {
                          store (W (J, I), add (V (I, J), cast (Step, yo_i32)));
                          store (V (I, J), mul (W (J, I), V.num (3)));
                      });

            store (X, add (X, V));
        },
        Usual);

    compare (
        "while",
        [] (Builder &B, int64_t N, int64_t, int64_t)
        {
            val X = B.add (yo_i64, { N });

            val I = B.K.axis (N);
            store (X (I), band (X (I), X.num (1023)));
            auto Most = [&]
            {
                return reduce (yo_op_max, X (I), { I });
            };

            B.K.whilst (gt (Most (), X.num (3)),
                        [&] (val) { store (X, shr (X, X.num (1))); });

            B.K.when (eq (Most (), X.num (3)),
                      [&]
                      {
                          store (X (I),
                                 add (X (sub (sub (B.K.len (N), I.num (1)), I)),
                                      X (I)));
                      });
        },
        Usual);
}

/* Elements that are smaller than a byte.  */
static void
bits ()
{
    compare (
        "bits",
        [] (Builder &B, int64_t N, int64_t M, int64_t)
        {
            val X = B.add (yo_i32, { N, M }), Y = B.add (yo_bool, { N, M });

            val Z = B.add (yo_uint (4), { M, N }), S = B.add (yo_i32, { N });

            val I = B.K.axis (N), J = B.K.axis (M);
            store (Y (I, J), bxor (gt (X (I, J), X.num (0)), Y (I, J)));
            store (Z (J, I), cast (X (I, J), yo_uint (4)));
            store (S (I), sum (cast (Y (I, J), yo_i32), { J }));
        },
        Usual);
}

/* What the launch or the builder has to refuse.  */
static void
mistakes ()
{
    fn K = Ctx->kernel ();
    int64_t N = K.dyn (), M = K.dyn ();
    val X = K.arg (yo_i32, { N }), Y = K.arg (yo_i32, { N + 1, M });

    val I = K.axis (N), J = K.axis (M);
    CHECK (X.count () == -1 && X.dim (0) == N && Y.dim (1) == M);
    store (X (I), sum (X (J), { J }));
    auto Launch = [&] (int64_t A, int64_t B, int64_t C, const char *Text)
    {
        bool Good = K (makeBuffer (yo_i32, { A }, nullptr),
                       makeBuffer (yo_i32, { B, C }, nullptr));

        if (!CHECK (Text ? !Good && strstr (yo_error (), Text) : Good))
            printf ("  %s\n", yo_error ());
    };

    Launch (4, 5, 1, nullptr);
    Launch (4, 4, 1, "should have 5");
    Launch (4, 1, 1, "too short");
    Launch (4, 5, 5, "reaches position 4 of a dimension of length 4");
    Launch (9, 10, 1, nullptr);

    /* The kernel can be saved like others.  */
    fn Saved = Ctx->load (K.save ());

    if (CHECK (Saved))
    {
        CHECK (Saved (makeBuffer (yo_i32, { 3 }, nullptr),
                      makeBuffer (yo_i32, { 4, 1 }, nullptr)));

        CHECK (!Saved (makeBuffer (yo_i32, { 3 }, nullptr),
                       makeBuffer (yo_i32, { 4, 9 }, nullptr)));
    }

    auto Refused = [] (const char *Text, auto &&Build)
    {
        fn K = Ctx->kernel ();
        int64_t N = K.dyn ();
        Build (K, N, K.arg (yo_i32, { N }));

        if (!CHECK (!K.compile () && strstr (yo_error (), Text)))
            printf ("  %s\n", yo_error ());
    };

    Refused ("reaches position N0",
             [] (fn K, int64_t N, val X)
             {
                 val I = K.axis (N);
                 store (X (add (I, I.num (1))), X (I));
             });

    Refused ("positive", [] (fn K, int64_t N, val) { K.axis (2 * N); });

    Refused ("no argument", [] (fn K, int64_t, val) { K.dyn (); });

    Refused ("different shapes", [] (fn K, int64_t N, val X)
             { store (X, add (X, K.var (yo_i32, { N + 1 }))); });
}

MAIN (TEST (elements), TEST (parts), TEST (reductions), TEST (products),
      TEST (turns), TEST (large), TEST (edges), TEST (words), TEST (updates),
      TEST (loops), TEST (bits), TEST (mistakes))
