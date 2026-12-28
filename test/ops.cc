/* ops.cc - Every operation on every type.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* The elements of an operand: all pairs of edge values, and random ones.
   An odd number, so that vectors do not fit.  */
#define EDGES 16
#define SizeN (EDGES * EDGES + 35)

/* The most arguments of a kernel here.  */
#define MOST 64

static const yo_type_t Types[]
    = { yo_bool, yo_i8,       yo_i16,      yo_i32,       yo_i64,      yo_u8,
        yo_u16,  yo_u32,      yo_u64,      yo_f16,       yo_bf16,     yo_f32,
        yo_f64,  yo_uint (4), yo_sint (3), yo_uint (17), yo_sint (33) };

/* The operands: any numbers, a divisor for A, and a distance for shifts.  */
struct Operands
{
    void *A, *B, *Divisor, *Distance;
};

static const struct Entry
{
    const char *Name;
    int Unary, Binary;
    bool ForInt, ForReal;

    /* The tolerance as a multiple of the distance from 1 to the next float,
       or 0.  With ISULP, it is the distance at the result instead.  */
    double Tol;
    bool IsUlp;
} Entries[] = { { "neg", int (yo_op_neg), -1, true, true, 0, false },
                { "not", int (yo_op_not), -1, true, false, 0, false },
                { "abs", int (yo_op_abs), -1, true, true, 0, false },
                { "popcnt", int (yo_op_popcount), -1, true, false, 0, false },
                { "sqrt", int (yo_op_sqrt), -1, false, true, 0, false },
                { "exp", int (yo_op_exp), -1, false, true, 5, true },
                { "log", int (yo_op_log), -1, false, true, 4, false },
                { "sin", int (yo_op_sin), -1, false, true, 4, false },
                { "cos", int (yo_op_cos), -1, false, true, 4, false },
                { "tanh", int (yo_op_tanh), -1, false, true, 5, true },
                { "floor", int (yo_op_floor), -1, false, true, 0, false },
                { "ceil", int (yo_op_ceil), -1, false, true, 0, false },
                { "round", int (yo_op_round), -1, false, true, 0, false },
                { "trunc", int (yo_op_trunc), -1, false, true, 0, false },
                { "rsqrt", int (yo_op_rsqrt), -1, false, true, 4, true },
                { "cbrt", int (yo_op_cbrt), -1, false, true, 4, true },
                { "exp2", int (yo_op_exp2), -1, false, true, 4, true },
                { "expm1", int (yo_op_expm1), -1, false, true, 5, true },
                { "log2", int (yo_op_log2), -1, false, true, 4, false },
                { "log10", int (yo_op_log10), -1, false, true, 4, false },
                { "log1p", int (yo_op_log1p), -1, false, true, 4, false },
                { "tan", int (yo_op_tan), -1, false, true, 4, false },
                { "asin", int (yo_op_asin), -1, false, true, 5, false },
                { "acos", int (yo_op_acos), -1, false, true, 5, false },
                { "atan", int (yo_op_atan), -1, false, true, 4, false },
                { "sinh", int (yo_op_sinh), -1, false, true, 5, true },
                { "cosh", int (yo_op_cosh), -1, false, true, 5, true },
                { "asinh", int (yo_op_asinh), -1, false, true, 4, false },
                { "acosh", int (yo_op_acosh), -1, false, true, 4, false },
                { "atanh", int (yo_op_atanh), -1, false, true, 4, false },
                { "erf", int (yo_op_erf), -1, false, true, 5, false },
                { "erfc", int (yo_op_erfc), -1, false, true, 5, false },
                { "clz", int (yo_op_clz), -1, true, false, 0, false },
                { "ctz", int (yo_op_ctz), -1, true, false, 0, false },
                { "isnan", int (yo_op_isnan), -1, false, true, 0, false },
                { "isinf", int (yo_op_isinf), -1, false, true, 0, false },
                { "isfinite", int (yo_op_isfinite), -1, false, true, 0, false },
                { "mulhi", -1, int (yo_op_mulhi), true, false, 0, false },
                { "pow", -1, int (yo_op_pow), false, true, 5, true },
                { "atan2", -1, int (yo_op_atan2), false, true, 5, false },
                { "copysign", -1, int (yo_op_copysign), false, true, 0, false },
                { "add", -1, int (yo_op_add), true, true, 0, false },
                { "mul", -1, int (yo_op_mul), true, true, 0, false },
                { "min", -1, int (yo_op_min), true, true, 0, false },
                { "max", -1, int (yo_op_max), true, true, 0, false },
                { "and", -1, int (yo_op_and), true, false, 0, false },
                { "or", -1, int (yo_op_or), true, false, 0, false },
                { "xor", -1, int (yo_op_xor), true, false, 0, false },
                { "sub", -1, int (yo_op_sub), true, true, 0, false },
                { "div", -1, int (yo_op_div), true, true, 0, false },
                { "rem", -1, int (yo_op_rem), true, true, 0, false },
                { "shl", -1, int (yo_op_shl), true, false, 0, false },
                { "shr", -1, int (yo_op_shr), true, false, 0, false },
                { "eq", -1, int (yo_op_eq), true, true, 0, false },
                { "ne", -1, int (yo_op_ne), true, true, 0, false },
                { "lt", -1, int (yo_op_lt), true, true, 0, false },
                { "le", -1, int (yo_op_le), true, true, 0, false } };

/* Return the type of the results of E on numbers of type T.  */
static yo_type_t
getResultType (const Entry *E, yo_type_t T)
{
    return E->Binary >= int (yo_op_eq) || E->Unary >= int (yo_op_isnan)
               ? yo_bool
               : T;
}

/* Return number I of the values of T that are likely to go wrong.  */
static Num
edge (yo_type_t T, int64_t I)
{
    static const double Reals[EDGES]
        = { 0,        -0.0,      1,   -1,      0.5,  1.5,   2.5, -2.5,
            INFINITY, -INFINITY, NAN, 0x1p-24, 3.75, -1e-3, 100, 65504 };

    static const int64_t Ints[EDGES - 4]
        = { 0, 1, 2, -1, 3, 7, -3, 5, -7, 10, 85, 113 };

    uint64_t Top = (uint64_t)1 << (yo_width (T) - 1);
    uint64_t Ends[4] = { Top, Top - 1, Top + 1, Top - 2 };

    if (isReal (T))
        return Num{ 0, fit (T, Reals[I]) };

    return Num{ wrap (T, I < 4 ? Ends[I] : (uint64_t)Ints[I - 4]), 0 };
}

/* Return any number of type T.  Floats are not too large for functions.  */
static Num
any (yo_type_t T)
{
    long double X = (long double)between (-1000000, 1000000) / (1 << 16);

    return Num{ wrap (T, getRandom ()), fit (T, X) };
}

static Operands
makeOperands (yo_type_t T)
{
    size_t Size = bytes (T, SizeN);
    Operands O = { allocate (Size), allocate (Size), allocate (Size),
                   allocate (Size) };

    uint64_t Least = wrap (T, (uint64_t)1 << (yo_width (T) - 1));

    for (int64_t I = 0; I < SizeN; I++)
    {
        bool IsEdge = I < EDGES * EDGES;
        Num A = IsEdge ? edge (T, I / EDGES) : any (T);
        Num B = IsEdge ? edge (T, I % EDGES) : any (T);
        Num D = B, S = { wrap (T, getRandom () % yo_width (T)), 0 };

        /* These divisions are mistakes of the program.  */
        if (!isReal (T) && (!D.I || (hasSign (T) && ~D.I == 0 && A.I == Least)))
            D.I = 1;

        if (hasSign (T) && (int64_t)S.I < 0)
            S.I = 0;

        save (O.A, T, I, A);
        save (O.B, T, I, B);
        save (O.Divisor, T, I, isReal (T) ? B : D);
        save (O.Distance, T, I, S);
    }

    return O;
}

/* Return the second operand of E.  */
static int
second (const Entry *E)
{
    if (E->Binary == int (yo_op_div) || E->Binary == int (yo_op_rem))
        return 2;

    if (E->Binary == int (yo_op_shl) || E->Binary == int (yo_op_shr))
        return 3;

    return 1;
}

/* Check that the floats in B differ by at most E->tol from WANT, in units
   of the last digit.  */
static void
checkUlps (const Entry *E, yo_type_t T, buf B, int64_t N, const void *Want)
{
    void *Have = allocate (bytes (T, N));
    long double Worst = 0;
    bool Good = CHECK (B.read (Have));

    for (int64_t I = 0; I < N; I++)
    {
        Num X = load (Have, T, I), Y = load (Want, T, I);

        if (same (T, X, Y, 1e-300))
            continue;

        if (!isfinite (X.F) || !isfinite (Y.F))
            Good = false;
        else
            Worst = fmaxl (Worst, fabsl (X.F - Y.F) / ulp (T, Y.F));
    }

    if (!CHECK (Good && Worst <= E->Tol))
        printf ("  %s of type 0x%x, with an error of %.2Lf ulp\n", E->Name, T,
                Worst);
}

static void
checkEntry (const Entry *E, yo_type_t T, buf B, const Operands *O)
{
    const void *const From[] = { O->A, O->B, O->Divisor, O->Distance };
    yo_type_t To = getResultType (E, T);
    void *Want = allocate (bytes (To, SizeN));

    /* The interface does not order the two zeros.  */
    bool Zeros = E->Binary == int (yo_op_min) || E->Binary == int (yo_op_max);
    double Tol = Zeros ? 1e-300 : E->Tol * epsilon (T);

    for (int64_t I = 0; I < SizeN; I++)
    {
        Num X = load (O->A, T, I), Y = load (From[second (E)], T, I);

        save (Want, To, I,
              E->Unary >= 0 ? computeUnary ((yo_unop_t)E->Unary, T, X)
                            : computeBinary ((yo_binop_t)E->Binary, T, X, Y));
    }

    if (E->IsUlp)
        checkUlps (E, T, B, SizeN, Want);
    else if (!NEAR (B, To, SizeN, Want, isReal (To) ? Tol : 0))
        printf ("  %s of type 0x%x\n", E->Name, T);
}

/* Run the N entries LIST at once.  Return whether that was possible.  */
static bool
runList (yo_type_t T, const Entry *const *List, int N, const buf *In,
         const Operands *O)
{
    fn K = Ctx->kernel ();
    val Args[4], NumOuts[MOST];
    buf B[MOST];
    bool Good;

    for (int I = 0; I < 4; I++)
    {
        Args[I] = K.arg (T, { SizeN });

        B[I] = In[I];
    }

    for (int I = 0; I < N; I++)
    {
        yo_type_t To = getResultType (List[I], T);

        NumOuts[I] = K.arg (To, { SizeN });

        B[4 + I] = makeBuffer (To, { SizeN }, nullptr);
    }

    for (int I = 0; I < N; I++)
    {
        const Entry *E = List[I];

        store (NumOuts[I], E->Unary >= 0 ? unary ((yo_unop_t)E->Unary, Args[0])
                                         : binary ((yo_binop_t)E->Binary,
                                                   Args[0], Args[second (E)]));
    }

    Good = K.launch ({ B, size_t (4 + N) });

    if (!Good && N == 1 && isGPU () && T == yo_f64 && List[0]->Tol > 0
        && strstr (yo_error (), "cannot compute this function"))
    {
        skip (List[0]->Name);
    }
    else if (!Good && N == 1)
    {
        printf ("%s of type 0x%x: %s\n", List[0]->Name, T, yo_error ());
        Failures++;
    }

    for (int I = 0; I < N; I++)
    {
        if (Good)
            checkEntry (List[I], T, B[4 + I], O);

        B[4 + I].free ();
    }

    return Good;
}

static void
allOfType (yo_type_t T)
{
    Operands O = makeOperands (T);
    buf In[] = { makeBuffer (T, { SizeN }, O.A), makeBuffer (T, { SizeN }, O.B),
                 makeBuffer (T, { SizeN }, O.Divisor),
                 makeBuffer (T, { SizeN }, O.Distance) };

    const Entry *List[std::size (Entries)];
    int N = 0;

    for (size_t I = 0; I < std::size (Entries); I++)
    {
        if (isReal (T) ? Entries[I].ForReal : Entries[I].ForInt)
            List[N++] = &Entries[I];
    }

    /* One kernel is faster, but only single operations tell what is wrong.  */
    if (runList (T, List, N, In, &O))
        return;

    for (int I = 0; I < N; I++)
        runList (T, &List[I], 1, In, &O);
}

static void
ints ()
{
    for (size_t I = 0; I < 9; I++)
        allOfType (Types[I]);
}

static void
odd ()
{
    for (size_t I = 13; I < std::size (Types); I++)
        allOfType (Types[I]);
}

static void
f16 ()
{
    allOfType (yo_f16);
}

static void
bf16 ()
{
    allOfType (yo_bf16);
}

static void
f32 ()
{
    allOfType (yo_f32);
}

static void
f64 ()
{
    allOfType (yo_f64);
}

/* Functions of many numbers from -LIMIT to LIMIT, also of very small ones.  */
static void
sweep (const Entry *E, float Limit)
{
    enum
    {
        SizeM = 100003
    };

    fn K = Ctx->kernel ();
    val X = K.arg (yo_f32, { SizeM });

    float *A = allocate (4 * SizeM), *Want = allocate (4 * SizeM);
    buf B;

    for (int I = 0; I < SizeM; I++)
    {
        A[I] = Limit * (float)(I - SizeM / 2) / (SizeM / 2);

        if (I % 5 == 0)
            A[I] = ldexpf (A[I], -(int)(getRandom () % 40));

        Want[I]
            = (float)computeUnary ((yo_unop_t)E->Unary, yo_f32, Num{ 0, A[I] })
                  .F;
    }

    B = makeBuffer (yo_f32, { SizeM }, A);
    store (X, unary ((yo_unop_t)E->Unary, X));

    if (RUN (K, B))
        checkUlps (E, yo_f32, B, SizeM, Want);
}

static void
sweeps ()
{
    for (const Entry &E : Entries)
    {
        if (E.Unary == int (yo_op_exp))
            sweep (&E, 110);

        if (E.Unary == int (yo_op_tanh))
            sweep (&E, 12);

        if (E.Unary == int (yo_op_cbrt))
            sweep (&E, 3.4e38f);
    }
}

/* Convert the type FROM to all others in one kernel.  */
static void
castFrom (yo_type_t From)
{
    fn K = Ctx->kernel ();
    void *A = makeOperands (From).A;
    val X = K.arg (From, { SizeN }), Y[std::size (Types)];
    buf B[1 + std::size (Types)] = { makeBuffer (From, { SizeN }, A) };

    for (size_t I = 0; I < std::size (Types); I++)
    {
        Y[I] = K.arg (Types[I], { SizeN });

        B[I + 1] = makeBuffer (Types[I], { SizeN }, nullptr);
    }

    for (size_t I = 0; I < std::size (Types); I++)
        store (Y[I], cast (X, Types[I]));

    if (!K.launch ({ B, size_t (1 + std::size (Types)) }))
    {
        printf ("casts from 0x%x: %s\n", From, yo_error ());
        Failures++;

        return;
    }

    for (size_t I = 0; I < std::size (Types); I++)
    {
        yo_type_t To = Types[I];
        void *Have = allocate (bytes (To, SizeN)),
             *Want = allocate (bytes (To, SizeN));

        CHECK (B[I + 1].read (Have));

        for (int64_t J = 0; J < SizeN; J++)
        {
            Num V = load (A, From, J);

            /* Not every integer type has each float.  */
            if (isReal (From) && !isReal (To) && !hasReal (To, V.F))
                save (Have, To, J, Num{ 0, 0 });
            else
                save (Want, To, J, computeCast (From, To, V));
        }

        if (!compare (__FILE__, __LINE__, To, SizeN, Have, Want, 0))
            printf ("  cast from 0x%x to 0x%x\n", From, To);
    }
}

static void
casts ()
{
    for (size_t I = 0; I < std::size (Types); I++)
        castFrom (Types[I]);
}

/* A conversion in the middle may lose digits, and this has to stay.  */
static void
chains ()
{
    static const yo_type_t Way[][3]
        = { { yo_i32, yo_i8, yo_i32 },  { yo_u8, yo_i8, yo_i32 },
            { yo_i8, yo_u8, yo_i32 },   { yo_i8, yo_i32, yo_u64 },
            { yo_i8, yo_u16, yo_f32 },  { yo_f64, yo_f32, yo_f64 },
            { yo_i64, yo_f32, yo_f64 }, { yo_i16, yo_bool, yo_i16 },
            { yo_u32, yo_i32, yo_f64 }, { yo_f32, yo_bf16, yo_f16 } };

    for (size_t I = 0; I < std::size (Way); I++)
    {
        yo_type_t From = Way[I][0], By = Way[I][1], To = Way[I][2];
        fn K = Ctx->kernel ();
        val X = K.arg (From, { SizeN });

        val Y = K.arg (To, { SizeN });

        void *A = makeOperands (From).A, *Want = allocate (bytes (To, SizeN));
        buf B = makeBuffer (To, { SizeN }, nullptr);

        store (Y, cast (cast (X, By), To));

        for (int64_t J = 0; J < SizeN; J++)
            save (Want, To, J,
                  computeCast (By, To,
                               computeCast (From, By, load (A, From, J))));

        if (!RUN (K, makeBuffer (From, { SizeN }, A), B)
            || !EXPECT (B, To, SizeN, Want))
            printf ("  cast from 0x%x by 0x%x to 0x%x\n", From, By, To);
    }
}

/* The same bits in another type, there and back.  */
static void
bits ()
{
    static const yo_type_t Pair[][2]
        = { { yo_f32, yo_u32 },          { yo_i32, yo_f32 },
            { yo_f64, yo_i64 },          { yo_f16, yo_u16 },
            { yo_bf16, yo_f16 },         { yo_i8, yo_u8 },
            { yo_uint (4), yo_sint (4) } };

    for (size_t I = 0; I < std::size (Pair); I++)
    {
        yo_type_t From = Pair[I][0], To = Pair[I][1];
        fn K = Ctx->kernel ();
        val X = K.arg (From, { SizeN });

        val Y = K.arg (To, { SizeN });

        val Z = K.arg (From, { SizeN });

        void *A = makeOperands (From).A;
        buf B[] = { makeBuffer (From, { SizeN }, A),
                    makeBuffer (To, { SizeN }, nullptr),
                    makeBuffer (From, { SizeN }, nullptr) };

        store (Y, bitcast (X, To));
        store (Z, bitcast (bitcast (X, To), From));

        if (!RUN (K, B[0], B[1], B[2]) || !EXPECT (B[1], To, SizeN, A)
            || !EXPECT (B[2], From, SizeN, A))
            printf ("  bits of 0x%x as 0x%x\n", From, To);
    }
}

/* yo_select with tensors, and with scalars in each place.  */
static void
selects ()
{
    for (size_t I = 0; I < std::size (Types); I++)
    {
        yo_type_t T = Types[I];
        fn K = Ctx->kernel ();
        val C = K.arg (yo_bool, { SizeN });

        val X = K.arg (T, { SizeN }), Y = K.arg (T, { SizeN });

        val Z = K.arg (T, { SizeN }), W = K.arg (T, { SizeN });

        void *Cond = some (yo_bool, SizeN), *A = some (T, SizeN),
             *B = some (T, SizeN);

        void *First = allocate (bytes (T, SizeN)),
             *Last = allocate (bytes (T, SizeN));

        buf Out[] = { makeBuffer (T, { SizeN }, nullptr),
                      makeBuffer (T, { SizeN }, nullptr) };

        store (Z, select (C, X, Y));
        store (W, select (C, X.num (1), Y));

        for (int64_t J = 0; J < SizeN; J++)
        {
            bool Is = load (Cond, yo_bool, J).I;

            save (First, T, J, load (Is ? A : B, T, J));
            save (Last, T, J, Is ? Num{ wrap (T, 1), 1 } : load (B, T, J));
        }

        if (!RUN (K, makeBuffer (yo_bool, { SizeN }, Cond),
                  makeBuffer (T, { SizeN }, A), makeBuffer (T, { SizeN }, B),
                  Out[0], Out[1])
            || !EXPECT (Out[0], T, SizeN, First)
            || !EXPECT (Out[1], T, SizeN, Last))
            printf ("  select of type 0x%x\n", T);
    }
}

/* Constants as operands are simplified in other ways than memory.  */
static void
constants ()
{
    static const yo_binop_t Ops[]
        = { yo_op_add, yo_op_mul, yo_op_sub, yo_op_div, yo_op_rem,
            yo_op_and, yo_op_or,  yo_op_min, yo_op_lt };

    static const int64_t Numbers[] = { 0, 1, 2, 7, -1, -4 };
    static const yo_type_t Some3[] = { yo_i32, yo_u8, yo_f32 };

    for (size_t I = 0;
         I < std::size (Some3) * std::size (Ops) * std::size (Numbers); I++)
    {
        yo_type_t T = Some3[I % 3];
        yo_binop_t Op = Ops[I / 3 % std::size (Ops)];
        int64_t C = Numbers[I / 3 / std::size (Ops)];
        yo_type_t To = Op == yo_op_lt ? yo_bool : T;
        Num Y = { wrap (T, (uint64_t)C), (long double)C };

        if (isReal (T) ? Op == yo_op_and || Op == yo_op_or
                       : C == 0 && (Op == yo_op_div || Op == yo_op_rem))
            continue;

        fn K = Ctx->kernel ();
        val A = K.arg (T, { 37 }), Z = K.arg (To, { 37 });

        void *Data = some (T, 37), *Want = allocate (bytes (To, 37));
        buf B = makeBuffer (To, { 37 }, nullptr);

        store (Z, binary (Op, A, A.num (C)));

        for (int64_t J = 0; J < 37; J++)
            save (Want, To, J, computeBinary (Op, T, load (Data, T, J), Y));

        if (!RUN (K, makeBuffer (T, { 37 }, Data), B)
            || !NEAR (B, To, 37, Want,
                      Op == yo_op_min && isReal (T) ? 1e-300 : 0))
            printf ("  operation %d of type 0x%x with %lld\n", int (Op), T,
                    (long long)C);
    }
}

/* Integers of up to 128 bits.  */
static void
wide ()
{
    static const yo_binop_t Ops[]
        = { yo_op_add, yo_op_sub, yo_op_mul, yo_op_div,
            yo_op_rem, yo_op_xor, yo_op_max };

    enum
    {
        SizeM = 19
    };

    __int128 A[SizeM], B[SizeM], Have[SizeM];

    for (int I = 0; I < SizeM; I++)
    {
        A[I] = (__int128)((unsigned __int128)getRandom () << 64 | getRandom ());
        B[I] = (__int128)(int64_t)getRandom () * (I % 2 ? 1 : 1 << 20) | 1;
    }

    for (size_t I = 0; I < std::size (Ops); I++)
    {
        fn K = Ctx->kernel ();
        val X = K.arg (yo_sint (128), { SizeM });

        val Y = K.arg (yo_sint (128), { SizeM });

        val Z = K.arg (yo_sint (128), { SizeM });

        buf C = makeBuffer (yo_sint (128), { SizeM }, nullptr);
        bool Good = true;

        store (Z, binary (Ops[I], X, Y));

        if (!RUN (K, makeBuffer (yo_sint (128), { SizeM }, A),
                  makeBuffer (yo_sint (128), { SizeM }, B), C))
            continue;

        CHECK (C.read (Have));

        for (int J = 0; J < SizeM; J++)
        {
            unsigned __int128 P = (unsigned __int128)A[J];
            unsigned __int128 Q = (unsigned __int128)B[J];
            __int128 Want[] = { (__int128)(P + Q),
                                (__int128)(P - Q),
                                (__int128)(P * Q),
                                A[J] / B[J],
                                A[J] % B[J],
                                A[J] ^ B[J],
                                A[J] > B[J] ? A[J] : B[J] };

            Good &= Have[J] == Want[I];
        }

        if (!CHECK (Good))
            printf ("  operation %d with 128 bits\n", int (Ops[I]));
    }
}

/* Large floats, where the device computes with them.  */
static void
f80 ()
{
    fn K = Ctx->kernel ();
    val X = K.arg (yo_f80, { 5 });

    CHECK (sizeof (long double) == 16);
    store (X, add (X, X));

    if (!K.compile ())
    {
        CHECK (strstr (yo_error (), "no instructions"));
        skip ("yo_f80");

        return;
    }

    allOfType (yo_f80);
}

/* Return a kernel that casts from T to TO.  */
static fn
caster (yo_type_t T, yo_type_t To)
{
    fn K = Ctx->kernel ();
    val X = K.arg (T, { SizeN }), Y = K.arg (To, { SizeN });

    store (Y, cast (X, To));

    return K;
}

/* Every device moves the small floats, but only some convert them.  */
static void
small ()
{
    static const yo_type_t All[]
        = { yo_f8e5m2,     yo_f8e4m3,        yo_f8e3m4,    yo_f8e4m3fn,
            yo_f8e5m2fnuz, yo_f8e4m3fnuz,    yo_f8e8m0fnu, yo_f6e3m2fn,
            yo_f6e2m3fn,   yo_f8e4m3b11fnuz, yo_f4e2m1fn };

    for (size_t I = 0; I < std::size (All); I++)
    {
        yo_type_t T = All[I], U = yo_uint (yo_width (T));
        fn K = Ctx->kernel ();
        val X = K.arg (T, { SizeN }), Y = K.arg (T, { SizeN });

        val Z = K.arg (U, { SizeN }), E = K.axis (SizeN);
        val C = K.data (T, { SizeN }, some (U, SizeN));
        void *A = some (U, SizeN), *Both = allocate (bytes (U, SizeN)),
             *Turned = allocate (bytes (U, SizeN));

        buf B = makeBuffer (T, { SizeN }, nullptr),
            D = makeBuffer (U, { SizeN }, nullptr);

        val Half = lt (E, E.num (SizeN / 2));
        store (Y (E), select (Half, X (E), X.num (1)));
        store (Z (E), bnot (bitcast (X (E), U)));
        CHECK (C && C.type () == T);

        if (!RUN (K, makeBuffer (T, { SizeN }, A), B, D))
            continue;

        CHECK (B.read (Both));

        for (int64_t J = 0; J < SizeN; J++)
        {
            save (Turned, U, J, Num{ ~load (A, U, J).I, 0 });

            if (J < SizeN / 2 && load (Both, U, J).I != load (A, U, J).I)
                CHECK (!"an element changed");
        }

        EXPECT (D, U, SizeN, Turned);

        K = caster (T, yo_f32);

        if (!K.compile ())
            CHECK (strstr (yo_error (), "no instructions"));

        K = Ctx->kernel ();
        X = K.arg (T, { SizeN });

        store (X, add (X, X));
        CHECK (!K.compile () && strstr (yo_error (), "only casts"));
    }

    /* No device here computes with 128 bits.  */
    if (!caster (yo_f128, yo_f64).compile ())
        CHECK (strstr (yo_error (), "no instructions"));
}

/* A product and a sum with a single rounding, and bounds.  */
static void
joined ()
{
    enum
    {
        SizeM = 4099
    };

    static const yo_type_t All[] = { yo_f32, yo_f64 };

    for (size_t I = 0; I < std::size (All); I++)
    {
        yo_type_t T = All[I];
        fn K = Ctx->kernel ();
        val X = K.arg (T, { SizeM }), Y = K.arg (T, { SizeM });

        val Z = K.arg (T, { SizeM }), W = K.arg (T, { SizeM });

        void *A = allocate (bytes (T, SizeM)), *B = allocate (bytes (T, SizeM));
        void *P = allocate (bytes (T, SizeM)), *Q = allocate (bytes (T, SizeM));
        buf C = makeBuffer (T, { SizeM }, nullptr),
            D = makeBuffer (T, { SizeM }, nullptr);

        store (Z, fma (X, Y, X.num (-1)));
        store (W, clamp (X, X.num (-2), X.num (3)));

        for (int64_t J = 0; J < SizeM; J++)
        {
            Num U = any (T), V = any (T);
            long double Exact = T == yo_f64 ? fma ((double)U.F, (double)V.F, -1)
                                            : fmaf ((float)U.F, (float)V.F, -1);

            save (A, T, J, U);
            save (B, T, J, V);
            save (P, T, J, Num{ 0, Exact });

            save (Q, T, J, Num{ 0, fminl (fmaxl (U.F, -2), 3) });
        }

        if (RUN (K, makeBuffer (T, { SizeM }, A), makeBuffer (T, { SizeM }, B),
                 C, D))
        {
            EXPECT (C, T, SizeM, P);
            EXPECT (D, T, SizeM, Q);
        }
    }
}

MAIN (TEST (f80), TEST (small), TEST (joined), TEST (ints), TEST (odd),
      TEST (f16), TEST (bf16), TEST (f32), TEST (f64), TEST (sweeps),
      TEST (casts), TEST (chains), TEST (bits), TEST (selects),
      TEST (constants), TEST (wide))
