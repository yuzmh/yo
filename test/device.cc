/* device.cc - Contexts, buffers and saved kernels.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* X[I] = X[I] * 3 + 1 for N numbers.  */
static fn
makeScale (ctx &C, int64_t N)
{
    fn K = C.kernel ();
    val X = K.arg (yo_i32, { N }), I = K.axis (N);
    store (X (I), X (I) * 3 + 1);

    return K;
}

static void
info ()
{
    const yo_info_t *Info = yo_device (Ctx->c);
    CHECK (*Info->name && *Info->chip);
    CHECK (Info->isgpu == isGPU () && Info->cores > 0 && Info->vector > 0);
    CHECK (Info->memory > (size_t (64) << 20));
    CHECK (isGPU () == (yo_queue (Ctx->c) != nullptr));

    CHECK (yo_count ("cpu") == 1 && !yo_count ("toaster"));
    CHECK (!isGPU () || yo_count ("rocm") > 0);

    CHECK (Ctx->supports (yo_f32) && Ctx->supports (yo_i64)
           && Ctx->supports (yo_bool));

    CHECK (!Ctx->supports (yo_f128) && !Ctx->supports (yo_type_t (0)));
}

/* Any number of threads computes the same.  */
static void
threads ()
{
    enum
    {
        N = 300'000
    };

    std::vector<int32_t> Want (N);

    for (int I = 0; I < N; ++I)
        Want[size_t (I)] = 3 * I + 1;

    for (unsigned Count : { 1u, 2u, 3u, 1000u })
    {
        auto C = ctx::open (Device, Count, yo_nocache);

        if (!CHECK (C))
            return;

        if (!isGPU ())
            CHECK (yo_device (C->c)->cores <= Count);

        fn K = makeScale (*C, N);
        buf B = C->bufnew (yo_i32, { N });

        std::vector<int32_t> Data (N);

        for (int Time = 0; Time < 20; ++Time)
        {
            for (int I = 0; I < N; ++I)
                Data[size_t (I)] = I;

            CHECK (B.write (Data.data ()) && K (B) && B.read (Data.data ()));
            CHECK (Data == Want);
        }

        CHECK (C->sync () && C->idle ());
    }
}

static void
parts ()
{
    int32_t Data[6][16], Out[6][16];

    for (int I = 0; I < 96; ++I)
        Data[I / 16][I % 16] = I;

    buf A = makeBuffer (yo_i32, { 6, 16 }, Data);
    buf B = makeBuffer (yo_i32, { 6, 16 }, nullptr);
    CHECK (A.type () == yo_i32 && A.rank () == 2 && A.dim (1) == 16);
    CHECK (A.dim (2) == -1 && A.dim (-1) == -1 && buf ().rank () == -1);
    CHECK (A.ptr () && (isGPU () || A.data () == A.ptr ()));

    CHECK (B.fill (0xff) && B.read (Out));
    CHECK (Out[0][0] == -1 && Out[5][15] == -1);
    CHECK (B.copy (A) && B.read (Out) && !memcmp (Data, Out, sizeof (Data)));

    /* Rows 1 and 2 of A become rows 3 and 4 of B.  */
    CHECK (B.copy (A, 64, 3 * 64, 2 * 64));
    int32_t Few[2] = { 70, 80 };
    CHECK (B.write (Few, 5 * 64 + 8, sizeof (Few)));
    CHECK (B.read (Out, 3 * 64, 3 * 64));
    CHECK (Out[0][0] == 16 && Out[1][15] == 47);
    CHECK (Out[2][1] == 81 && Out[2][2] == 70 && Out[2][3] == 80);

    /* Mistakes.  */
    CHECK (!B.write (Few, sizeof (Data) - 4, sizeof (Few)));
    CHECK (!B.read (Out, sizeof (Data) + 1, 0));
    CHECK (!B.read (Out, 8, SIZE_MAX));
    CHECK (!B.write (nullptr) && !buf ().fill (0) && !B.copy (buf ()));
    CHECK (!A.copy (A, 0, 32, 64));
    CHECK (A.copy (A, 0, 64, 64) && A.read (Out) && Out[1][3] == 3);
    A.free (), B.free ();
}

static void
slices ()
{
    enum
    {
        N = 64
    };

    std::vector<int32_t> Data (4 * N);

    for (int I = 0; I < 4 * N; ++I)
        Data[size_t (I)] = I;

    buf All = makeBuffer (yo_i32, { 4, N }, Data.data ());
    buf Part = All.sub (1, 2);

    if (!CHECK (Part))
        return;

    CHECK (Part.dim (0) == 2 && Part.dim (1) == N && Part.size () == 8 * N);

    /* A kernel changes only the part.  */
    fn K = Ctx->kernel ();
    val X = K.arg (yo_i32, { 2, N });

    store (X, -X);
    RUN (K, Part);

    for (int I = N; I < 3 * N; ++I)
        Data[size_t (I)] = -I;

    EXPECT (All, yo_i32, 4 * N, Data.data ());

    /* Two parts may be arguments of one launch, unless they overlap.  */
    fn Copy = Ctx->kernel ();
    val From = Copy.arg (yo_i32, { 2, N }), To = Copy.arg (yo_i32, { 2, N });

    store (To, From);
    buf Last = All.sub (2, 2), First = All.sub (0, 2);
    RUN (Copy, First, Last);
    CHECK (!Copy.launch ({ Part, Last }));

    for (int I = 0; I < 2 * N; ++I)
        Data[size_t (I + 2 * N)] = Data[size_t (I)];

    EXPECT (All, yo_i32, 4 * N, Data.data ());

    CHECK (!All.sub (3, 2) && !All.sub (-1, 1) && !All.sub (0, 0));
    CHECK (!All.sub (1, INT64_MAX));
    buf Bytes = Ctx->bufnew (yo_u8, { 100 });

    CHECK (!Bytes.sub (1, 5) && Bytes.sub (64, 36));
    buf Bits = Ctx->bufnew (yo_bool, { 1024 });

    CHECK (!Bits.sub (8, 8) && Bits.sub (512, 8).size () == 1);
    Part.free ();
    EXPECT (All, yo_i32, 4 * N, Data.data ());
}

static void
wrapped ()
{
    enum
    {
        N = 1000
    };

    /* The memory of another buffer stands for that of the caller.  */
    buf Owner = Ctx->bufnew (yo_i32, { N });

    buf B = Ctx->bufwrap (yo_i32, { N }, Owner.ptr ());
    std::vector<int32_t> Data (N, 5), Want (N, 16);
    CHECK (B && Owner.write (Data.data ()));
    RUN (makeScale (*Ctx, N), B);
    B.free ();
    EXPECT (Owner, yo_i32, N, Want.data ());
    auto *Odd = static_cast<char *> (Owner.ptr ()) + 4;
    CHECK (!Ctx->bufwrap (yo_i32, { N }, Odd)
           && !Ctx->bufwrap (yo_i32, { N }, nullptr));
}

static void
saved ()
{
    enum
    {
        N = 500
    };

    /* This one has a constant, temporary memory, a loop and several steps.  */
    float Weights[N];
    std::vector<float> Data (N), Have (N);

    for (int I = 0; I < N; ++I)
        Weights[I] = float (I % 5), Data[size_t (I)] = float (I);

    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { N }), Y = K.arg (yo_f32, { N });

    val W = K.data (yo_f32, { N }, Weights);
    val V = K.var (yo_f32, { N });

    store (V, X * W);
    K.loop (3,
            [&] (val)
            {
                val I = K.axis (N);
                store (V (I), V (I) + V (K.num (yo_index, N - 1) - I));
            });

    store (Y, V + K.num (yo_f32, 0.5));
    CHECK (!K.steps () && K.text ().find ("yo.") != std::string::npos);

    std::string Bytes = K.save ();

    if (!CHECK (!Bytes.empty ()))
        return;

    CHECK (K.steps () > 1 && K.tmp () >= sizeof (Weights));
    buf In = makeBuffer (yo_f32, { N }, Data.data ());
    buf Out = makeBuffer (yo_f32, { N }, nullptr);
    RUN (K, In, Out);
    CHECK (Out.read (Have.data ()));

    auto Other = ctx::open (Device);
    fn Again = Other->load (Bytes);

    if (!CHECK (Again))
    {
        printf ("%s\n", yo_error ());

        return;
    }

    CHECK (Again.steps () == K.steps () && Again.save () == Bytes);
    buf A = Other->bufnew (yo_f32, { N }), B = Other->bufnew (yo_f32, { N });

    std::vector<float> Loaded (N);
    CHECK (A.write (Data.data ()) && Again (A, B) && B.read (Loaded.data ()));
    CHECK (Loaded == Have);
    CHECK (!Again.launch ({ A }) && !Again.launch ({ B, B }));
    CHECK (!Again.axis (3));

    /* Any damage is found.  */
    for (size_t At = 0; At < Bytes.size (); At += Bytes.size () / 97 + 1)
    {
        std::string Bad = Bytes;
        Bad[At] = char (Bad[At] ^ 4);
        CHECK (!Other->load (Bad));
        Bad.resize (At);
        CHECK (!Other->load (Bad));
    }
}

/* What objects tell about themselves.  */
static void
queries ()
{
    fn K = Ctx->kernel ();
    CHECK (!*yo_fnname (K.f) && !yo_fnargs (K.f) && !yo_argtype (K.f, 0));
    val A = K.arg (yo_i32, { 3, 5 }), B = K.arg (yo_f32);
    CHECK (yo_fnargs (K.f) == 2 && yo_argtype (K.f, 1) == yo_f32);
    CHECK (yo_argrank (K.f, 0) == 2 && yo_argdim (K.f, 0, 1) == 5);
    CHECK (yo_argrank (K.f, 2) == -1 && yo_argdim (K.f, 0, 2) == -1);
    CHECK (A.count () == 15 && B.count () == 1);
    CHECK (!val ().count ());
    buf M = Ctx->bufnew (yo_bool, { 4, 9 });

    CHECK (M.count () == 36 && M.dim (0) == 4);

    store (A, K.num (yo_i32, 7));
    CHECK (yo_argisout (K.f, 0) && !yo_argisout (K.f, 1));
    std::vector<int32_t> Want (15, 7);
    buf Out = makeBuffer (yo_i32, { 3, 5 }, nullptr);
    RUN (K, Out, makeBuffer (yo_f32, {}, Want.data ()));
    EXPECT (Out, yo_i32, 15, Want.data ());

    fn Bad = Ctx->kernel ("scale");
    store (Bad.arg (yo_f32, { 2 }), Bad.num (yo_i32, 1));
    CHECK (!Bad.compile () && !strcmp (yo_fnname (Bad.f), "scale"));
    CHECK (!strncmp (yo_error (), "scale: a value has", 18));

    auto Name = [] (yo_type_t T, const char *Want)
    {
        char Text[16];
        CHECK (!strcmp (yo_typename (T, Text), Want));
        CHECK (yo_typeby (Text) == T);
    };

    Name (yo_i32, "i32"), Name (yo_bool, "bool"), Name (yo_bf16, "bf16");
    Name (yo_index, "index"), Name (0, "invalid"), Name (yo_uint (7), "u7");
    Name (yo_f8e4m3fn, "f8e4m3fn");
    CHECK (!yo_typeby ("u007") && !yo_typeby ("i") && !yo_typeby (nullptr));
}

/* Memory that was given back is not used again.  */
static void
trimmed ()
{
    enum
    {
        N = 700'000
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_i64, { N }), I = K.axis (N), J = K.axis (N);
    val V = bind (X (I) * 3, { I });

    store (X (J), V (J) + V (K.num (yo_index, N - 1) - J));
    std::vector<int64_t> Data (N, 1), Want (N, 6);

    for (int Time = 0; Time < 3; ++Time)
    {
        buf B = makeBuffer (yo_i64, { N }, Data.data ());
        RUN (K, B);
        yo_trim (Ctx->c);
        EXPECT (B, yo_i64, N, Want.data ());
        CHECK (B.write (Data.data ()));
        RUN (K, B);
        EXPECT (B, yo_i64, N, Want.data ());
        B.free ();
        yo_trim (Ctx->c);
    }
}

MAIN (TEST (info), TEST (threads), TEST (parts), TEST (slices), TEST (wrapped),
      TEST (saved), TEST (queries), TEST (trimmed))
