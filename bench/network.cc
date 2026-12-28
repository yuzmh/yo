/* network.cc - A block of a transformer.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "Bench.h"

static Kernel K;

/* Normalize the rows of the T x D tensor X, and return the element at I
   and E.  */
static Tensor
norm (Tensor X, Tensor I, Tensor E)
{
    Tensor V = X (I, E), N = V.getFloat ((double)X.getDim (1));
    Tensor D = sub (V, div (reduce (BinaryOp::Add, V, { E }), N));
    Tensor Var = div (reduce (BinaryOp::Add, mul (D, D), { E }), N);

    return div (D, sqrt (add (Var, V.getFloat (1e-5))));
}

/* Return the T x H x E tensor IN W, for a T x D and a D x H x E one.  */
static Tensor
heads (Tensor In, Tensor W)
{
    Tensor I = K.createAxis (In.getDim (0)), D = K.createAxis (In.getDim (1));
    Tensor H = K.createAxis (W.getDim (1)), E = K.createAxis (W.getDim (2));
    Tensor P = mul (In (I, D), W (D, H, E));

    return bind (reduce (BinaryOp::Add, P, { D }), { I, H, E });
}

/* Return the T x H x E results of the attention.  */
static Tensor
attend (Tensor Q, Tensor Key, Tensor V)
{
    int64_t T = Q.getDim (0), Width = Q.getDim (2);
    Tensor I = K.createAxis (T), J = K.createAxis (T);
    Tensor H = K.createAxis (Q.getDim (1)), E = K.createAxis (Width);
    Tensor P = mul (Q (I, H, E), Key (J, H, E));
    Tensor S = reduce (BinaryOp::Add, P, { E });

    S = div (S, S.getFloat (sqrt ((double)Width)));

    Tensor X = exp (sub (S, reduce (BinaryOp::Max, S, { J })));
    Tensor W = bind (div (X, reduce (BinaryOp::Add, X, { J })),
                     { H, I, J }) (H, I, J);

    P = mul (W, V (J, H, E));

    return bind (reduce (BinaryOp::Add, P, { J }), { I, H, E });
}

/* A block for T tokens of D numbers, with H heads.  */
static void
block (int64_t T, int64_t D, int64_t H)
{
    Case J ("transformer", "net", sizes ({ T, D, H }));

    if (!J.isWanted ())
        return;

    K = J.K;

    Tensor X = J.in (F32, { T, D }), Wq = J.in (F32, { D, H, D / H });

    Tensor Wk = J.in (F32, { D, H, D / H }), Wv = J.in (F32, { D, H, D / H });

    Tensor Wo = J.in (F32, { H, D / H, D }), Up = J.in (F32, { D, 4 * D });

    Tensor Down = J.in (F32, { 4 * D, D }), Out = J.out (F32, { T, D });

    Tensor I = K.createAxis (T), A = K.createAxis (D), B = K.createAxis (D);
    Tensor M = K.createAxis (4 * D), G = K.createAxis (H),
           E = K.createAxis (D / H);

    Tensor In = bind (norm (X, I, A), { I, A });

    Tensor Z = attend (heads (In, Wq), heads (In, Wk), heads (In, Wv));
    Tensor P = mul (Z (I, G, E), Wo (G, E, A));
    Tensor Mid = add (reduce (BinaryOp::Add, P, { G, E }), X (I, A));

    Mid = bind (Mid, { I, A });

    In = bind (norm (Mid, I, A), { I, A });

    P = reduce (BinaryOp::Add, mul (In (I, A), Up (A, M)), { A });

    P = bind (max (P, P.getFloat (0)), { I, M });

    P = mul (P (I, M), Down (M, B));
    store (Out (I, B), add (reduce (BinaryOp::Add, P, { M }), Mid (I, B)));

    J.N[0] = T, J.N[1] = D, J.N[2] = H;
    J.Tolerance = 1e-3;
    J.NumOps = 2.0 * (double)(12 * T * D * D + 2 * T * T * D);
    J.finish ();
}

static void
all ()
{
    block (16, 64, 4);
    block (128, 256, 4);
    block (256, 768, 12);
}

int
main (int argc, char **argv)
{
    return runBenchmarks (argc, argv, all);
}
