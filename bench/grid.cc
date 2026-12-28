/* grid.cc - Stencils, convolutions and tables.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "Bench.h"

/* Return X + N.  */
static Tensor
plus (Tensor X, int64_t N)
{
    return add (X, X.getInt (N));
}

/* STEPS passes of a stencil with five points, in place.  */
static void
heat (int64_t N, int64_t Steps)
{
    Case J ("heat", "heat", sizes ({ N, N, Steps }));

    if (!J.isWanted ())
        return;

    Tensor G = J.out (F32, { N, N });

    J.K.beginLoop (Steps);
    Tensor A = J.K.createAxis (N - 2), B = J.K.createAxis (N - 2);
    Tensor X = plus (A, 1), Y = plus (B, 1), Mid = G (X, Y);
    Tensor Side = add (G (X, B), G (X, plus (B, 2)));
    Tensor Up = add (G (A, Y), G (plus (A, 2), Y));

    store (G (X, Y), add (mul (Mid, Mid.getFloat (0.5)),
                          mul (add (Side, Up), Mid.getFloat (0.125))));

    J.K.endLoop ();

    J.N[0] = N, J.N[1] = Steps;
    J.NumBytes = 8.0 * (double)(N * N * Steps);
    J.finish ();
}

static void
conv1D (int64_t N, int64_t K)
{
    Case J ("conv-1d", "conv1D", sizes ({ N, K }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N + K - 1 }), W = J.in (F32, { K });

    Tensor Y = J.out (F32, { N });

    Tensor I = J.K.createAxis (N), L = J.K.createAxis (K);
    Tensor P = mul (X (add (I, L)), W (L));

    store (Y (I), reduce (BinaryOp::Add, P, { L }));

    J.N[0] = N, J.N[1] = K;
    J.NumOps = 2.0 * (double)(N * K);
    J.NumBytes = 8.0 * (double)N;
    J.finish ();
}

static void
conv2D (int64_t N, int64_t K)
{
    Case J ("conv-2d", "conv2D", sizes ({ N, N, K, K }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N + K - 1, N + K - 1 }), W = J.in (F32, { K, K });

    Tensor Y = J.out (F32, { N, N });

    Tensor A = J.K.createAxis (N), B = J.K.createAxis (N);
    Tensor U = J.K.createAxis (K), V = J.K.createAxis (K);
    Tensor P = mul (X (add (A, U), add (B, V)), W (U, V));

    store (Y (A, B), reduce (BinaryOp::Add, P, { U, V }));

    J.N[0] = N, J.N[1] = K;
    J.NumOps = 2.0 * (double)(N * N * K * K);
    J.NumBytes = 8.0 * (double)(N * N);
    J.finish ();
}

/* The same with C channels of the image and D of the result.  */
static void
convChannels (int64_t N, int64_t K, int64_t C, int64_t D)
{
    Case J ("conv-channels", "convChannels", sizes ({ N, K, C, D }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N + K - 1, N + K - 1, C });

    Tensor W = J.in (F32, { K, K, C, D }), Y = J.out (F32, { N, N, D });

    Tensor A = J.K.createAxis (N), B = J.K.createAxis (N);
    Tensor U = J.K.createAxis (K), V = J.K.createAxis (K);
    Tensor E = J.K.createAxis (C), F = J.K.createAxis (D);
    Tensor P = mul (X (add (A, U), add (B, V), E), W (U, V, E, F));

    store (Y (A, B, F), reduce (BinaryOp::Add, P, { U, V, E }));

    J.N[0] = N, J.N[1] = K, J.N[2] = C, J.N[3] = D;
    J.NumOps = 2.0 * (double)(N * N * K * K * C * D);
    J.NumBytes = 4.0 * (double)(N * N * (C + D));
    J.finish ();
}

static void
turn (const char *Name, const char *Ref, ElementType T, int64_t M, int64_t N)
{
    Case J (Name, Ref, sizes ({ M, N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (T, { M, N }), Y = J.out (T, { N, M });

    Tensor A = J.K.createAxis (M), B = J.K.createAxis (N);

    store (Y (B, A), X (A, B));

    J.N[0] = M, J.N[1] = N;
    J.NumBytes = 2.0 * (double)(M * N) * T.getWidth () / 8;
    J.finish ();
}

static void
turn3 (int64_t M, int64_t N, int64_t K)
{
    Case J ("turn-3d", "turn3", sizes ({ M, N, K }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { M, N, K }), Y = J.out (F32, { K, N, M });

    Tensor A = J.K.createAxis (M), B = J.K.createAxis (N);
    Tensor C = J.K.createAxis (K);

    store (Y (C, B, A), X (A, B, C));

    J.N[0] = M, J.N[1] = N, J.N[2] = K;
    J.NumBytes = 8.0 * (double)(M * N * K);
    J.finish ();
}

static void
hist (int64_t N)
{
    Case J ("histogram", "hist", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (U8, { N }), H = J.out (U32, { 256 });

    Tensor Place = cast (X (J.K.createAxis (N)), Index);

    store (H, H.getInt (0));
    update (BinaryOp::Add, H (Place), H.getInt (1));

    J.N[0] = N;
    J.NumBytes = (double)N;
    J.finish ();
}

static void
all ()
{
    heat (128, 200);
    heat (2048, 10);

    conv1D (1 << 18, 31);
    conv2D (1024, 5);
    convChannels (64, 3, 32, 64);

    turn ("turn-f32", "turn32", F32, 64, 64);
    turn ("turn-f32", "turn32", F32, 1000, 1200);
    turn ("turn-f32", "turn32", F32, 4096, 4096);
    turn ("turn-u8", "turn8", U8, 2048, 2048);
    turn3 (64, 128, 256);

    hist (1 << 12);
    hist (1 << 22);
}

int
main (int argc, char **argv)
{
    return runBenchmarks (argc, argv, all);
}
