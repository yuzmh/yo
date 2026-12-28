/* vector.cc - Vectors and rows.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "Bench.h"

/* The product of two vectors, or the sum of one.  */
static void
dot (bool Two, int64_t N)
{
    Case J (Two ? "dot" : "sum", Two ? "dot" : "sum", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N }), Y = Two ? J.in (F32, { N }) : Tensor ();
    Tensor R = J.out (F32, {});

    Tensor I = J.K.createAxis (N), V = X (I);

    store (R, reduce (BinaryOp::Add, Two ? mul (V, Y (I)) : V, { I }));

    /* The error grows with the elements, and not with the result.  */
    J.Tolerance = 1e-3;
    J.N[0] = N;
    J.NumBytes = (Two ? 8.0 : 4.0) * (double)N;
    J.finish ();
}

static void
triad (int64_t N)
{
    Case J ("triad", "triad", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N }), Y = J.in (F32, { N });

    Tensor Z = J.out (F32, { N });

    store (Z, add (X, mul (Y, Y.getFloat (3))));

    J.N[0] = N;
    J.NumBytes = 12.0 * (double)N;
    J.finish ();
}

/* Six operations on whole tensors, which should become one loop.  */
static void
chain (int64_t N)
{
    Case J ("chain", "chain", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N }), Y = J.in (F32, { N });

    Tensor Z = J.out (F32, { N });

    Tensor V = abs (sub (mul (add (X, Y), X), Y));

    store (Z, mul (max (V, V.getFloat (0.5)), V.getFloat (2)));

    J.N[0] = N;
    J.NumBytes = 12.0 * (double)N;
    J.finish ();
}

/* The function OP of each element.  An operation is one element.  */
static void
map (const char *Name, const char *Ref, UnaryOp Op, int64_t N)
{
    Case J (Name, Ref, sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N }), Y = J.out (F32, { N });

    Tensor V = Op == UnaryOp::Log ? add (abs (X), X.getFloat (1)) : X;

    store (Y, unary (Op, V));

    J.N[0] = N;
    J.NumOps = (double)N;
    J.NumBytes = 8.0 * (double)N;
    J.finish ();
}

static void
softmax (int64_t M, int64_t N)
{
    Case J ("softmax", "softmax", sizes ({ M, N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { M, N }), Y = J.out (F32, { M, N });

    Tensor A = J.K.createAxis (M), B = J.K.createAxis (N);
    Tensor V = X (A, B);
    Tensor E = exp (sub (V, reduce (BinaryOp::Max, V, { B })));

    store (Y (A, B), div (E, reduce (BinaryOp::Add, E, { B })));

    J.N[0] = M, J.N[1] = N;
    J.NumOps = (double)(M * N);
    J.NumBytes = 8.0 * (double)(M * N);
    J.finish ();
}

static void
norm (int64_t M, int64_t N)
{
    Case J ("norm", "norm", sizes ({ M, N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { M, N }), Y = J.out (F32, { M, N });

    Tensor A = J.K.createAxis (M), B = J.K.createAxis (N);
    Tensor V = X (A, B), Count = V.getFloat ((double)N);
    Tensor D = sub (V, div (reduce (BinaryOp::Add, V, { B }), Count));
    Tensor Var = div (reduce (BinaryOp::Add, mul (D, D), { B }), Count);

    /* As the loops in C do: one division for each row.  */
    Tensor Scale = div (V.getFloat (1), sqrt (add (Var, V.getFloat (1e-5))));

    store (Y (A, B), mul (D, Scale));

    J.N[0] = M, J.N[1] = N;
    J.NumBytes = 8.0 * (double)(M * N);
    J.finish ();
}

static void
all ()
{
    /* For the first cache, for the last one, and for memory.  */
    static const int64_t Sizes[] = { 2048, 1 << 18, 1 << 24 };

    for (size_t I = 0; I < std::size (Sizes); I++)
    {
        dot (true, Sizes[I]);
        dot (false, Sizes[I]);
        triad (Sizes[I]);
        chain (Sizes[I]);
    }

    map ("exp", "mapExp", UnaryOp::Exp, 1 << 16);
    map ("log", "mapLog", UnaryOp::Log, 1 << 16);
    map ("sin", "mapSin", UnaryOp::Sin, 1 << 16);
    map ("tanh", "mapTanh", UnaryOp::Tanh, 1 << 16);

    softmax (256, 1024);
    softmax (4096, 10);
    norm (256, 1024);
}

int
main (int argc, char **argv)
{
    return runBenchmarks (argc, argv, all);
}
