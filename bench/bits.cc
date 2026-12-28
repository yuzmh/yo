/* bits.cc - Counts, distances and masks of bits.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "Bench.h"

/* The number of bits in N words.  */
static void
popcnt (int64_t N)
{
    Case J ("popcount", "popcnt", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (U64, { N }), R = J.out (U64, {});

    Tensor I = J.K.createAxis (N);

    store (R, reduce (BinaryOp::Add, popCount (X (I)), { I }));

    J.N[0] = N;
    J.NumBytes = 8.0 * (double)N;
    J.finish ();
}

/* The distance of a row of N words from M others.  */
static void
hamming (int64_t M, int64_t N)
{
    Case J ("hamming", "hamming", sizes ({ M, N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (U64, { M, N }), Y = J.in (U64, { N });

    Tensor D = J.out (U32, { M });

    Tensor A = J.K.createAxis (M), B = J.K.createAxis (N);
    Tensor Bits = popCount (bitXor (X (A, B), Y (B)));

    store (D (A), reduce (BinaryOp::Add, cast (Bits, U32), { B }));

    J.N[0] = M, J.N[1] = N;
    J.NumBytes = 8.0 * (double)(M * N);
    J.finish ();
}

/* The exclusive or of N words, as words or as single BITS.  */
static void
bitXorWords (bool Bits, int64_t N)
{
    Case J (Bits ? "xor-bits" : "xor", "bitXorWords", sizes ({ N }));

    if (!J.isWanted ())
        return;

    ElementType T = Bits ? Bool : U64;
    int64_t Count = Bits ? N * 64 : N;
    Tensor X = J.in (T, { Count }), Y = J.in (T, { Count });

    store (J.out (T, { Count }), bitXor (X, Y));

    J.N[0] = N;
    J.NumBytes = 24.0 * (double)N;
    J.finish ();
}

/* Compare floats, with one bit for each result.  */
static void
mask (int64_t N)
{
    Case J ("compare", "mask", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N }), Y = J.in (F32, { N });

    store (J.out (Bool, { N }), lt (X, Y));

    J.N[0] = N;
    J.NumBytes = 8.125 * (double)N;
    J.finish ();
}

/* Choose between floats by such bits.  */
static void
choose (int64_t N)
{
    Case J ("select", "choose", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor M = J.in (Bool, { N });

    Tensor X = J.in (F32, { N }), Y = J.in (F32, { N });

    store (J.out (F32, { N }), select (M, X, Y));

    J.N[0] = N;
    J.NumBytes = 12.125 * (double)N;
    J.finish ();
}

static void
all ()
{
    popcnt (1 << 11);
    popcnt (1 << 21);
    hamming (1 << 16, 4);
    hamming (1 << 12, 64);
    bitXorWords (false, 1 << 11);
    bitXorWords (false, 1 << 21);
    bitXorWords (true, 1 << 11);
    mask (1 << 12);
    mask (1 << 20);
    choose (1 << 12);
    choose (1 << 20);
}

int
main (int argc, char **argv)
{
    return runBenchmarks (argc, argv, all);
}
