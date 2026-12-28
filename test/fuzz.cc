/* fuzz.cc - Random programs, which an interpreter computes too.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A program stores expressions of random types and positions into its
   arguments, also in a loop.  Its floats are small integers, so that no
   order of the operations changes the result.  The environment has

     FUZZ_SEED   the only program to run, from the message of a failure
     FUZZ_FIRST  the first program, 0 without it
     FUZZ_COUNT  the number of programs, 160 without it
     FUZZ_DEPTH  the depth of expressions, to look for a smaller failure  */

#include "test.h"

#include <signal.h>

enum
{
    MOSTNODES = 2000,
    MOSTAXES = 200,
    PLACES = 4
};

/* The most evaluations of a part of an expression.  */
enum
{
    MOSTRUNS = 100000
};

/* The kinds of expressions.  */
enum Form
{
    CONST,
    AXIS,
    LOAD,
    VIEW,
    UNARY,
    BINARY,
    SELECT,
    CAST,
    BITS,
    REDUCE
};

/* An axis, or the number of an iteration.  */
struct Axis
{
    val Ten;
    int64_t Size, Now;
    bool IsLoop;
};

/* An argument, and its elements in the interpreter.  */
struct Place
{
    val Ten;
    yo_type_t Type;
    int64_t Shape[2];
    void *Now;
};

/* An expression without a shape.  */
struct Node
{
    enum Form Form;
    yo_type_t Type;
    val Ten;
    int Op;
    const Node *In[3];

    /* For LOAD.  DATA is nullptr in a loop, where the place changes.  */
    const struct Place *Place;
    const void *Data;

    /* The axes of REDUCE and VIEW, and for VIEW their indices are in IN.  */
    int Axes[2];

    /* The number of AXIS, or the value of CONST.  */
    int Axis;
    Num Value;

    /* The largest absolute value, for floats.  */
    double Most;

    /* The value at the time of STAMP.  */
    uint64_t Stamp;
    Num Memo;
};

/* The position of an element.  */
struct Where
{
    const Node *At[2];
};

static Node Nodes[MOSTNODES];
static Axis Axes[MOSTAXES];
static Place Places[PLACES];
static int NumNodes, NumAxes;
static uint64_t Stamp, Seed;
static fn Kern;

/* The axes that an expression may use, and how often it is computed.  */
static int Scope[8], NumInScope;
static int64_t Runs;

/* The first expression that may be used again, and whether a loop is open.  */
static int First;
static bool Inloop;

static const yo_type_t Types[]
    = { yo_bool, yo_i8,       yo_u8,       yo_i16,      yo_i32,
        yo_u32,  yo_i64,      yo_u64,      yo_f32,      yo_f64,
        yo_f16,  yo_uint (2), yo_sint (3), yo_uint (4), yo_sint (1) };
static const int64_t Sizes[] = { 1, 2, 3, 7, 8, 9, 16, 17, 33, 40, 65, 130 };

/* The types and sizes of one program.  Few of them, so that its parts fit
   together.  */
static yo_type_t MyTypes[3];
static int64_t MySizes[3];

static Node *expression (yo_type_t T, int Depth);

static yo_type_t
anyType ()
{
    return between (0, 9) ? MyTypes[getRandom () % 3]
                          : Types[getRandom () % std::size (Types)];
}

/* The interpreter.  */

static Num eval (const Node *N);

/* Return the element of N, which is a tensor from other axes.  */
static Num
evalView (const Node *N)
{
    int64_t Old[2], At[2];
    Num V;

    for (int I = 0; I < 2; I++)
        At[I] = (int64_t)eval (N->In[I + 1]).I;

    for (int I = 0; I < 2; I++)
    {
        Old[I] = Axes[N->Axes[I]].Now;
        Axes[N->Axes[I]].Now = At[I];
    }

    Stamp++;
    V = eval (N->In[0]);

    for (int I = 0; I < 2; I++)
        Axes[N->Axes[I]].Now = Old[I];

    Stamp++;

    return V;
}

static Num
evalReduce (const Node *N)
{
    Axis *Axis = &Axes[N->Axes[0]];
    Num Sum = { 0, 0 };

    for (int64_t I = 0; I < Axis->Size; I++)
    {
        Axis->Now = I;
        Stamp++;

        Num V = eval (N->In[0]);
        Sum = I ? computeBinary ((yo_binop_t)N->Op, N->Type, Sum, V) : V;
    }

    Stamp++;

    return Sum;
}

static Num
evalLoad (const Node *N)
{
    int64_t I = (int64_t)eval (N->In[0]).I, J = (int64_t)eval (N->In[1]).I;
    const int64_t *Shape = N->Place->Shape;

    if (I < 0 || J < 0 || I >= Shape[0] || J >= Shape[1])
    {
        printf ("mistake in the test: position %lld, %lld\n", (long long)I,
                (long long)J);

        abort ();
    }

    return load (N->Data ? N->Data : N->Place->Now, N->Type, I * Shape[1] + J);
}

static Num
evalNew (const Node *N)
{
    Num A, B;

    switch (N->Form)
    {
    case CONST:
        return N->Value;
    case AXIS:
        return Num{ (uint64_t)Axes[N->Axis].Now, 0 };
    case LOAD:
        return evalLoad (N);
    case VIEW:
        return evalView (N);
    case REDUCE:
        return evalReduce (N);
    case SELECT:
        return eval (N->In[eval (N->In[0]).I ? 1 : 2]);
    default:
        break;
    }

    A = eval (N->In[0]);

    if (N->Form == UNARY)
        return computeUnary ((yo_unop_t)N->Op, N->Type, A);

    if (N->Form != BINARY)
        return computeCast (N->In[0]->Type, N->Type, A);

    B = eval (N->In[1]);

    return computeBinary ((yo_binop_t)N->Op, N->In[0]->Type, A, B);
}

/* Return the value of N for the present indices.  */
static Num
eval (const Node *N)
{
    Node *Own = &Nodes[N - Nodes];

    if (N->Stamp != Stamp)
    {
        Num V = evalNew (N);

        Own->Memo = V;
        Own->Stamp = Stamp;
    }

    return N->Memo;
}

/* The generator.  */

static Node *
newNode (enum Form Form, yo_type_t T, val Ten)
{
    Node *N = &Nodes[NumNodes++];

    if (NumNodes == MOSTNODES)
    {
        printf ("mistake in the test: too many expressions\n");
        abort ();
    }

    *N = Node ();
    N->Form = Form;
    N->Type = T;
    N->Ten = Ten;
    N->Most = 8;

    return N;
}

static Node *
binary (yo_binop_t Op, Node *A, Node *B)
{
    yo_type_t T = Op >= yo_op_eq ? yo_bool : A->Type;
    Node *N = newNode (BINARY, T, binary (Op, A->Ten, B->Ten));

    N->Op = int (Op);
    N->In[0] = A;
    N->In[1] = B;
    N->Most = Op == yo_op_mul                      ? A->Most * B->Most
              : Op == yo_op_add || Op == yo_op_sub ? A->Most + B->Most
                                                   : fmax (A->Most, B->Most);

    return N;
}

static Node *
number (yo_type_t T, int64_t X)
{
    val Like = cast (Kern.axis (1), T);
    Node *N = newNode (CONST, T, Like.num (X));

    N->Value = Num{ wrap (T, (uint64_t)X), (long double)X };
    N->Most = fabs ((double)X);

    return N;
}

static Node *
cast (Node *A, yo_type_t T)
{
    Node *N = newNode (CAST, T, cast (A->Ten, T));

    N->In[0] = A;
    N->Most = isReal (A->Type) ? A->Most : ldexp (1, (int)yo_width (A->Type));

    return N;
}

/* Return A, limited to the numbers from LO to HI.  */
static Node *
limit (Node *A, int64_t Lo, int64_t Hi)
{
    Node *N = binary (yo_op_max, A, number (A->Type, Lo));

    N = binary (yo_op_min, N, number (A->Type, Hi));
    N->Most = 8;

    return N;
}

/* Return A, or something with fewer digits if floats could round soon.  */
static Node *
tame (Node *A)
{
    double Most = 0.25 / epsilon (A->Type);

    return isReal (A->Type) && A->Most * 64 > Most ? limit (A, -8, 8) : A;
}

/* Return the axis number I as an expression.  */
static Node *
axisNode (int I)
{
    Node *N = newNode (AXIS, yo_index, Axes[I].Ten);

    N->Axis = I;

    return N;
}

static int
newAxis (int64_t Size)
{
    Axes[NumAxes] = Axis{ Kern.axis (Size), Size, 0, false };

    return NumAxes++;
}

/* Return a position in a dimension of length SIZE.  */
static Node *
position (int64_t Size, int Depth)
{
    int I = Scope[getRandom () % (uint64_t)NumInScope];
    int64_t Left = Size - Axes[I].Size;
    Node *N;

    if (Depth > 0 && between (0, 9) == 0)
    {
        N = cast (expression (yo_u8, Depth - 1), yo_index);

        return binary (yo_op_rem, N, number (yo_index, Size));
    }

    if (Left < 0)
        return number (yo_index, between (0, Size - 1));

    N = axisNode (I);

    if (between (0, 5) == 0)
        return binary (yo_op_sub, number (yo_index, Size - 1), N);

    if (Left && between (0, 1))
        return binary (yo_op_add, N, number (yo_index, between (0, Left)));

    return N;
}

/* Return an element of an argument with the type T, or a number if there
   is none.  */
static Node *
leaf (yo_type_t T, int Depth)
{
    Place *P = &Places[getRandom () % PLACES];
    Node *N, *I, *J;

    if (between (0, 6) == 0)
        return number (T, between (-3, 7));

    if (between (0, 6) == 0 && !isReal (T))
        return cast (axisNode (Scope[getRandom () % (uint64_t)NumInScope]), T);

    for (int Tries = 0; Tries < PLACES && P->Type != T; Tries++)
        P = &Places[(P - Places + 1) % PLACES];

    I = position (P->Shape[0], Depth);
    J = position (P->Shape[1], Depth);
    N = newNode (LOAD, P->Type, P->Ten (I->Ten, J->Ten));
    N->In[0] = I;
    N->In[1] = J;
    N->Place = P;
    N->Data = Inloop ? nullptr : P->Now;

    if (P->Type == T)
        return N;

    /* Floats become integers only if the types have them.  */
    if (isReal (P->Type) && !isReal (T))
    {
        unsigned Digits = yo_width (T) - hasSign (T);
        int64_t Most = Digits < 3 ? (1 << Digits) - 1 : 7;

        N = limit (N, hasSign (T) ? -Most - 1 : 0, Most);
    }

    return tame (cast (N, T));
}

/* Return A OP B for integers, for an OP that is not always defined.  */
static Node *
careful (yo_binop_t Op, Node *A, int Depth)
{
    yo_type_t T = A->Type;
    Node *B;

    if (Op == yo_op_shl || Op == yo_op_shr)
    {
        int64_t Most = yo_width (T) - 1;

        /* Small numbers with a sign do not have all distances.  */
        return binary (Op, A, number (T, between (0, Most < 3 ? Most : 3)));
    }

    if (yo_width (T) < 8)
        return binary (Op, A, number (T, 1));

    B = binary (yo_op_and, expression (T, Depth - 1), number (T, 7));

    return binary (Op, A, binary (yo_op_or, B, number (T, 1)));
}

static Node *
makeBinary (yo_type_t T, int Depth)
{
    static const yo_binop_t All[]
        = { yo_op_add, yo_op_sub, yo_op_mul, yo_op_min, yo_op_max, yo_op_and,
            yo_op_or,  yo_op_xor, yo_op_shl, yo_op_shr, yo_op_div, yo_op_rem };

    yo_binop_t Op = All[getRandom () % (isReal (T) ? 5 : std::size (All))];
    Node *A = expression (T, Depth - 1);

    if (T == yo_bool && between (0, 1))
    {
        A = expression (anyType (), Depth - 1);
        Op = yo_binop_t (between (int (yo_op_eq), int (yo_op_le)));

        return binary (Op, A, expression (A->Type, Depth - 1));
    }

    if (Op == yo_op_shl || Op == yo_op_shr || Op == yo_op_div
        || Op == yo_op_rem)
        return careful (Op, A, Depth);

    return tame (binary (Op, A, expression (T, Depth - 1)));
}

static Node *
makeUnary (yo_type_t T, int Depth)
{
    static const yo_unop_t Ints[]
        = { yo_op_neg, yo_op_not, yo_op_abs, yo_op_popcount };

    static const yo_unop_t Reals[]
        = { yo_op_neg, yo_op_abs, yo_op_floor, yo_op_round };

    yo_unop_t Op = (isReal (T) ? Reals : Ints)[getRandom () % 4];
    Node *A = expression (T, Depth - 1), *N;

    N = newNode (UNARY, T, unary (Op, A->Ten));
    N->Op = int (Op);
    N->In[0] = A;
    N->Most = A->Most;

    return N;
}

static Node *
makeSelect (yo_type_t T, int Depth)
{
    Node *C = expression (yo_bool, Depth - 1);
    Node *A = expression (T, Depth - 1), *B = expression (T, Depth - 1);
    Node *N = newNode (SELECT, T, select (C->Ten, A->Ten, B->Ten));

    N->In[0] = C;
    N->In[1] = A;
    N->In[2] = B;
    N->Most = fmax (A->Most, B->Most);

    return N;
}

/* Another type and back to T, or the same bits with and without a sign.  */
static Node *
makeCast (yo_type_t T, int Depth)
{
    yo_type_t From = anyType ();
    Node *A, *N;

    if (!isReal (T) && between (0, 2) == 0)
    {
        From = ((T >> 24) == 2 ? yo_uint (yo_width (T))
                               : yo_sint (yo_width (T)));

        A = expression (T, Depth - 1);
        A = cast (A, From);
        N = newNode (BITS, T, bitcast (A->Ten, T));
        N->In[0] = A;

        return N;
    }

    while (isReal (From) && !isReal (T))
        From = anyType ();

    return tame (cast (expression (From, Depth - 1), T));
}

static Node *
makeReduce (yo_type_t T, int Depth)
{
    static const yo_binop_t Ops[]
        = { yo_op_add, yo_op_min, yo_op_max, yo_op_xor,
            yo_op_mul, yo_op_and, yo_op_or };

    yo_binop_t Op = Ops[getRandom () % (isReal (T) ? 3 : std::size (Ops))];
    int64_t Size = between (0, 2) ? MySizes[getRandom () % 3] : between (1, 9);
    int64_t Before = Runs;
    Node *A, *N;

    if (Runs * Size > MOSTRUNS || NumInScope == int (std::size (Scope)))
        return leaf (T, Depth);

    Runs *= Size;
    Scope[NumInScope++] = newAxis (Size);
    A = expression (T, Depth - 1);
    Runs = Before;

    N = newNode (REDUCE, T,
                 reduce (Op, A->Ten, { Axes[Scope[--NumInScope]].Ten }));

    N->Op = int (Op);
    N->In[0] = A;
    N->Axes[0] = Scope[NumInScope];
    N->Most = Op == yo_op_add ? A->Most * (double)Size : A->Most;

    return tame (N);
}

/* Return the element of P at the axes I and J, or at J and I.  */
static Node *
element (const Place *P, int I, int J, bool Turn)
{
    Node *A = axisNode (Turn ? J : I), *B = axisNode (Turn ? I : J);
    Node *N = newNode (LOAD, P->Type, P->Ten (A->Ten, B->Ten));

    N->In[0] = A;
    N->In[1] = B;
    N->Place = P;
    N->Data = Inloop ? nullptr : P->Now;

    return N;
}

/* Return an argument whose shape is that of the axes I and J, turned or
   not.  Return nullptr if there is none.  */
static const Place *
findPlace (int I, int J, bool Turn)
{
    int64_t M = Axes[Turn ? J : I].Size, N = Axes[Turn ? I : J].Size;

    for (uint64_t E = getRandom () % PLACES, Left = PLACES; Left; Left--, E++)
    {
        const Place *P = &Places[E % PLACES];

        if (P->Shape[0] == M && P->Shape[1] == N)
            return P;
    }

    return nullptr;
}

/* An element of a matrix product, with random layouts of the operands.  */
static Node *
makeProduct (yo_type_t T, int Depth)
{
    int64_t Size = MySizes[getRandom () % 3];
    bool TurnA = getRandom () & 1, TurnB = getRandom () & 1;
    int I = Scope[NumInScope - 2 < 0 ? 0 : NumInScope - 2],
        J = Scope[NumInScope - 1];

    if (NumInScope < 2 || Axes[I].IsLoop || Axes[J].IsLoop
        || Runs * Size > MOSTRUNS)
        return leaf (T, Depth);

    int L = newAxis (Size);
    const Place *P = findPlace (I, L, TurnA), *Q = findPlace (L, J, TurnB);

    if (!P || !Q || (!isReal (T) && (isReal (P->Type) || isReal (Q->Type))))
        return leaf (T, Depth);

    Node *A = tame (cast (element (P, I, L, TurnA), T));
    Node *B = tame (cast (element (Q, L, J, TurnB), T)), *N;

    A = tame (binary (yo_op_mul, A, B));
    N = newNode (REDUCE, T, reduce (yo_op_add, A->Ten, { Axes[L].Ten }));
    N->Op = int (yo_op_add);
    N->In[0] = A;
    N->Axes[0] = L;
    N->Most = A->Most * (double)Size;

    return tame (N);
}

/* An element of a tensor that is computed over two other axes.  */
static Node *
makeView (yo_type_t T, int Depth)
{
    int Old[std::size (Scope)], Count = NumInScope, Pair[2];
    int64_t Shape[2], Before = Runs;
    Node *A, *N;
    val Whole;

    for (int I = 0; I < 2; I++)
        Shape[I] = between (0, 1) ? MySizes[getRandom () % 3] : between (1, 20);

    memcpy (Old, Scope, sizeof Scope);

    for (int I = 0; I < 2; I++)
        Pair[I] = Scope[I] = newAxis (Shape[I]);

    NumInScope = 2;
    Runs = Shape[0] * Shape[1];
    A = expression (T, Depth - 1);
    Runs = Before;
    memcpy (Scope, Old, sizeof Scope);
    NumInScope = Count;

    Whole = bind (A->Ten, { Axes[Pair[0]].Ten, Axes[Pair[1]].Ten });

    Node *I = position (Shape[0], 0), *J = position (Shape[1], 0);

    N = newNode (VIEW, T, Whole (I->Ten, J->Ten));
    N->In[0] = A;
    N->In[1] = I;
    N->In[2] = J;
    memcpy (N->Axes, Pair, sizeof Pair);
    N->Most = A->Most;

    return N;
}

/* Return whether all axes of N are in the scope.  */
static bool
isVisible (const Node *N)
{
    if (N->Form == AXIS)
    {
        for (int I = 0; I < NumInScope; I++)
        {
            if (Scope[I] == N->Axis)
                return true;
        }

        return false;
    }

    /* Parts with axes of their own are not used again.  */
    if (N->Form == REDUCE || N->Form == VIEW)
        return false;

    for (int I = 0; I < 3; I++)
    {
        if (N->In[I] && !isVisible (N->In[I]))
            return false;
    }

    return true;
}

/* Return a random expression of type T.  */
static Node *
expression (yo_type_t T, int Depth)
{
    if (Depth <= 0 || NumNodes > MOSTNODES / 2)
        return leaf (T, 0);

    /* The compiler sees shared parts, and values from before a store.  */
    if (between (0, 5) == 0 && NumNodes > First)
    {
        for (int Tries = 0; Tries < 10; Tries++)
        {
            Node *N = &Nodes[between (First, NumNodes - 1)];

            if (N->Type == T && isVisible (N))
                return N;
        }
    }

    switch (between (0, 12))
    {
    case 0:
        return leaf (T, Depth);
    case 1:
    case 2:
        return makeUnary (T, Depth);
    case 3:
        return makeSelect (T, Depth);
    case 4:
    case 5:
        return makeCast (T, Depth);
    case 6:
        return makeReduce (T, Depth);
    case 7:
        return makeView (T, Depth);
    case 8:
        return makeProduct (T, Depth);
    default:
        return makeBinary (T, Depth);
    }
}

/* Statements.  */

struct Statement
{
    struct Place *Place;
    const Node *Value;
    Where To;
    int Pair[2];

    /* The operation of yo_update, or -1 for yo_store.  */
    int Op;
};

/* Add a store of a random expression into a random part of an argument.  */
static Statement
makeStore (int Depth)
{
    Place *P = &Places[getRandom () % PLACES];
    Statement S = Statement ();
    S.Place = P;
    S.Op = -1;
    bool IsUpdate = between (0, 5) == 0, IsPart = between (0, 2) == 0;
    val At;

    Runs = 1;

    for (int D = 0; D < 2; D++)
    {
        int64_t Size = P->Shape[D];

        if (IsPart || IsUpdate)
            Size = between (1, Size);

        Scope[NumInScope++] = S.Pair[D] = newAxis (Size);
        Runs *= Size;
    }

    S.Value = expression (P->Type, Depth);

    for (int D = 0; D < 2; D++)
    {
        int64_t Shift = between (0, P->Shape[D] - Axes[S.Pair[D]].Size);
        Node *N = axisNode (S.Pair[D]);

        if (IsUpdate && between (0, 1))
            N = binary (yo_op_div, N, number (yo_index, between (1, 4)));

        S.To.At[D]
            = Shift ? binary (yo_op_add, N, number (yo_index, Shift)) : N;
    }

    At = P->Ten (S.To.At[0]->Ten, S.To.At[1]->Ten);

    if (IsUpdate)
    {
        static const yo_binop_t Updates[] = { yo_op_add, yo_op_min, yo_op_max };

        S.Op = int (Updates[getRandom () % 3]);
        update ((yo_binop_t)S.Op, At, S.Value->Ten);
    }
    else
    {
        store (At, S.Value->Ten);
    }

    NumInScope -= 2;

    return S;
}

/* Do S in the interpreter.  All of it sees the elements from before.  */
static void
execute (const Statement *S)
{
    Place *P = S->Place;
    size_t Size = bytes (P->Type, P->Shape[0] * P->Shape[1]);
    void *Next = allocate (Size);
    Axis *I = &Axes[S->Pair[0]], *J = &Axes[S->Pair[1]];

    memcpy (Next, P->Now, Size);

    for (int64_t E = 0; E < I->Size * J->Size; E++)
    {
        I->Now = E / J->Size;
        J->Now = E % J->Size;
        Stamp++;

        Num V = eval (S->Value);
        int64_t At = (int64_t)eval (S->To.At[0]).I * P->Shape[1]
                     + (int64_t)eval (S->To.At[1]).I;

        if (S->Op >= 0)
            V = computeBinary ((yo_binop_t)S->Op, P->Type,
                               load (Next, P->Type, At), V);

        save (Next, P->Type, At, V);
    }

    P->Now = Next;
}

/* Begin a new kernel with random arguments.  */
static void
begin (buf B[PLACES])
{
    NumNodes = NumAxes = NumInScope = First = 0;
    Inloop = false;
    Stamp = 1;
    Kern = Ctx->kernel ();

    for (int I = 0; I < 3; I++)
    {
        MyTypes[I] = Types[getRandom () % std::size (Types)];
        MySizes[I] = Sizes[getRandom () % std::size (Sizes)];
    }

    for (int I = 0; I < PLACES; I++)
    {
        Place *P = &Places[I];

        P->Type = anyType ();

        for (int D = 0; D < 2; D++)
            P->Shape[D] = MySizes[getRandom () % 3];

        P->Ten = Kern.arg (P->Type, P->Shape);
        P->Now = some (P->Type, P->Shape[0] * P->Shape[1]);
        B[I] = makeBuffer (P->Type, P->Shape, P->Now);
    }
}

/* Add a loop with stores, and do it in the interpreter.  */
static void
makeLoop (int Depth)
{
    Statement Body[3];
    int Count = (int)between (1, 3), Number = NumAxes++;
    int64_t Times = between (1, 5);
    Axis *Iteration = &Axes[Number];

    *Iteration = Axis{ Kern.loop (Times), Times, 0, true };
    Inloop = true;
    Scope[NumInScope++] = Number;

    for (int I = 0; I < Count; I++)
    {
        First = NumNodes;
        Body[I] = makeStore (Depth);
    }

    Kern.endloop ();
    NumInScope--;
    Inloop = false;
    First = NumNodes;

    for (int64_t N = 0; N < Times; N++)
    {
        Iteration->Now = N;

        for (int I = 0; I < Count; I++)
            execute (&Body[I]);
    }
}

/* Floats grow in a loop and by updates, so make them small again.  */
static void
calm ()
{
    for (int I = 0; I < PLACES; I++)
    {
        Place *P = &Places[I];
        int64_t N = P->Shape[0] * P->Shape[1];
        void *Next = allocate (bytes (P->Type, N));

        if (!isReal (P->Type))
            continue;

        store (P->Ten, min (max (P->Ten, P->Ten.num (-8)), P->Ten.num (8)));

        for (int64_t E = 0; E < N; E++)
        {
            Num V = load (P->Now, P->Type, E);

            V.F = V.F < -8 ? -8 : V.F > 8 ? 8 : V.F;
            save (Next, P->Type, E, V);
        }

        P->Now = Next;
    }
}

/* Build the program SEED, run it in both ways, and compare.  */
static void
program ()
{
    const char *Want = getenv ("FUZZ_DEPTH");
    int Before = Failures, Depth;
    buf B[PLACES];

    State = Seed * 1000003;
    begin (B);
    Depth = (int)between (1, 5);
    Depth = Want ? atoi (Want) : Depth;

    for (int64_t Left = between (1, 3); Left; Left--)
    {
        if (between (0, 3) == 0)
        {
            makeLoop (Depth > 3 ? 3 : Depth);
        }
        else
        {
            Statement S = makeStore (Depth);

            execute (&S);
        }

        calm ();
    }

    if (run (__FILE__, __LINE__, Kern, B))
    {
        for (int I = 0; I < PLACES; I++)
        {
            const Place *P = &Places[I];
            int64_t N = P->Shape[0] * P->Shape[1];

            if (!NEAR (B[I], P->Type, N, P->Now, isReal (P->Type) ? 1e-300 : 0))
                printf ("  argument %d of type 0x%x\n", I, P->Type);
        }
    }

    for (int I = 0; I < PLACES; I++)
        B[I].free ();

    if (Failures > Before)
        printf ("  FUZZ_SEED=%llu\n", (unsigned long long)Seed);
}

/* Say which program crashed.  */
static void
crash (int Number)
{
    char Text[64];
    int Size = snprintf (Text, sizeof Text, "crash of FUZZ_SEED=%llu\n",
                         (unsigned long long)Seed);

    if (write (STDOUT_FILENO, Text, (size_t)Size) == Size)
        signal (Number, SIG_DFL);

    signal (Number, SIG_DFL);
    raise (Number);
}

/* Run part I of 16 of the programs.  */
static void
part (int I)
{
    const char *Count = getenv ("FUZZ_COUNT"), *One = getenv ("FUZZ_SEED");
    const char *Begins = getenv ("FUZZ_FIRST");
    uint64_t Start = Begins ? strtoull (Begins, nullptr, 10) / 16 * 16 : 0;
    uint64_t End = Start + (Count ? strtoull (Count, nullptr, 10) : 160);

    signal (SIGSEGV, crash);
    signal (SIGABRT, crash);
    signal (SIGFPE, crash);
    signal (SIGALRM, crash);

    if (One)
    {
        Seed = strtoull (One, nullptr, 10);

        if (Seed % 16 == (uint64_t)I)
            program ();

        return;
    }

    for (Seed = Start + (uint64_t)I; Seed < End; Seed += 16)
    {
        program ();

        while (NumBlocks)
            free (Blocks[--NumBlocks]);
    }
}

#define PART(n)                                                                \
    static void part##n ()                                                     \
    {                                                                          \
        part (n);                                                              \
    }                                                                          \
    static_assert (true)

PART (0);
PART (1);
PART (2);
PART (3);
PART (4);
PART (5);
PART (6);
PART (7);
PART (8);
PART (9);
PART (10);
PART (11);
PART (12);
PART (13);
PART (14);
PART (15);

MAIN (TEST (part0), TEST (part1), TEST (part2), TEST (part3), TEST (part4),
      TEST (part5), TEST (part6), TEST (part7), TEST (part8), TEST (part9),
      TEST (part10), TEST (part11), TEST (part12), TEST (part13), TEST (part14),
      TEST (part15))
