/* matrix.cc - Matrix products.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "Bench.h"

/* The product of an M x K and a K x N matrix of type T, with the sum in
   TO.  */
static void
product (const char *Name, const char *Ref, ElementType T, ElementType To,
         int64_t M, int64_t K, int64_t N)
{
    Case J (Name, Ref, sizes ({ M, K, N }));

    if (!J.isWanted ())
        return;

    Tensor A = J.in (T, { M, K }), B = J.in (T, { K, N }),
           C = J.out (To, { M, N });

    Tensor X = J.K.createAxis (M), Y = J.K.createAxis (N);
    Tensor Z = J.K.createAxis (K);
    Tensor P = cast (A (X, Z), To), Q = cast (B (Z, Y), To);

    store (C (X, Y), reduce (BinaryOp::Add, mul (P, Q), { Z }));

    J.N[0] = M, J.N[1] = K, J.N[2] = N;
    J.NumOps = 2.0 * (double)(M * K * N);
    J.NumBytes = (double)(M * K + K * N + M * N) * 4;
    J.OnlyBLAS = T.getKind () == ElementType::IEEE && M * K * N > 1 << 28;
    J.finish ();
}

/* The same with rows in both matrices.  */
static void
turned (int64_t N)
{
    Case J ("mat-turned", "matTurned", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor A = J.in (F32, { N, N }), B = J.in (F32, { N, N });

    Tensor C = J.out (F32, { N, N });

    Tensor X = J.K.createAxis (N), Y = J.K.createAxis (N);
    Tensor Z = J.K.createAxis (N);
    Tensor P = mul (A (X, Z), B (Y, Z));

    store (C (X, Y), reduce (BinaryOp::Add, P, { Z }));

    J.N[0] = J.N[1] = J.N[2] = N;
    J.NumOps = 2.0 * (double)(N * N * N);
    J.finish ();
}

/* max (a b + bias, 0)  */
static void
relu (int64_t N)
{
    Case J ("mat-relu", "matRelu", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor A = J.in (F32, { N, N }), B = J.in (F32, { N, N });

    Tensor Bias = J.in (F32, { N }), C = J.out (F32, { N, N });

    Tensor X = J.K.createAxis (N), Y = J.K.createAxis (N);
    Tensor Z = J.K.createAxis (N);
    Tensor P = mul (A (X, Z), B (Z, Y));
    Tensor S = add (reduce (BinaryOp::Add, P, { Z }), Bias (Y));

    store (C (X, Y), max (S, S.getFloat (0)));

    J.N[0] = J.N[1] = J.N[2] = N;
    J.NumOps = 2.0 * (double)(N * N * N);
    J.finish ();
}

/* COUNT products of N x N matrices.  */
static void
many (int64_t Count, int64_t N)
{
    Case J ("mat-many", "matMany", sizes ({ Count, N }));

    if (!J.isWanted ())
        return;

    Tensor A = J.in (F32, { Count, N, N }), B = J.in (F32, { Count, N, N });

    Tensor C = J.out (F32, { Count, N, N }), T = J.K.createAxis (Count);
    Tensor X = J.K.createAxis (N), Y = J.K.createAxis (N);
    Tensor Z = J.K.createAxis (N);
    Tensor P = mul (A (T, X, Z), B (T, Z, Y));

    store (C (T, X, Y), reduce (BinaryOp::Add, P, { Z }));

    J.N[0] = Count, J.N[1] = J.N[2] = J.N[3] = N;
    J.NumOps = 2.0 * (double)(Count * N * N * N);
    J.NumBytes = 12.0 * (double)(Count * N * N);
    J.finish ();
}

/* Products of N x N matrices with bits for 1 and -1: the number of equal
   bits in rows of words.  An operation is one bit.  */
static void
words (int64_t N)
{
    Case J ("mat-words", "matBits", sizes ({ N }));

    if (!J.isWanted ())
        return;

    int64_t W = N / 64;
    Tensor A = J.in (U64, { N, W }), B = J.in (U64, { N, W });

    Tensor C = J.out (U32, { N, N });

    Tensor X = J.K.createAxis (N), Y = J.K.createAxis (N);
    Tensor Z = J.K.createAxis (W);
    Tensor Same = bitNot (bitXor (A (X, Z), B (Y, Z)));
    Tensor Bits = cast (popCount (Same), U32);

    store (C (X, Y), reduce (BinaryOp::Add, Bits, { Z }));

    J.N[0] = N, J.N[1] = W, J.N[2] = N;
    J.NumOps = (double)(N * N * N);
    J.finish ();
}

/* y = A x, or A^T x with TURN, for an M x N matrix.  */
static void
vector (bool Turn, int64_t M, int64_t N)
{
    Case J (Turn ? "matvec-turned" : "matvec", Turn ? "gemvTurned" : "gemv",
            sizes ({ M, N }));

    if (!J.isWanted ())
        return;

    Tensor A = J.in (F32, { M, N }), V = J.in (F32, { Turn ? M : N });

    Tensor R = J.out (F32, { Turn ? N : M });

    Tensor X = J.K.createAxis (M), Y = J.K.createAxis (N);
    Tensor P = mul (A (X, Y), V (Turn ? X : Y));

    store (R (Turn ? Y : X), reduce (BinaryOp::Add, P, { Turn ? X : Y }));

    J.N[0] = M, J.N[1] = N;
    J.NumOps = 2.0 * (double)(M * N);
    J.NumBytes = 4.0 * (double)(M * N);
    J.finish ();
}

static void
all ()
{
    for (int64_t N = 16; N <= 2048; N *= 2)
        product ("mat-f32", "mat32", F32, F32, N, N, N);

    for (int64_t N = 16; N <= 1024; N *= 4)
        product ("mat-f64", "mat64", F64, F64, N, N, N);

    for (int64_t N = 64; N <= 1024; N *= 4)
        product ("mat-i8", "mat8", I8, I32, N, N, N);

    for (int64_t N = 64; N <= 256; N *= 4)
        product ("mat-u4", "mat4", getUnsigned (4), I32, N, N, N);

    product ("mat-u1", "mat1", Bool, U32, 256, 256, 256);
    words (256);
    words (2048);

    product ("mat-f32", "mat32", F32, F32, 64, 2048, 64);
    product ("mat-f32", "mat32", F32, F32, 1024, 32, 1024);
    product ("mat-f32", "mat32", F32, F32, 333, 77, 501);
    product ("mat-f32", "mat32", F32, F32, 1, 768, 3072);
    many (4096, 4);
    turned (512);
    relu (64);
    relu (512);

    vector (false, 256, 256);
    vector (false, 4096, 4096);
    vector (true, 256, 256);
    vector (true, 4096, 4096);
}

int
main (int argc, char **argv)
{
    return runBenchmarks (argc, argv, all);
}
