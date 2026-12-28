# Cookbook

Complete kernels to copy and change, in C. Each recipe is a function that builds a kernel for given
sizes. The caller compiles and launches it. The recipes need `#include "yo-c/Core.h"`, and some of
them `#include <math.h>`. The [guide](guide.md) explains the parts.

## How to use a recipe

This program has the first recipe and all that is needed to run it. The others take the same steps:
open a context, build the kernel, create one buffer for each argument, write, launch and read.

```c
#include "yo-c/Core.h"
#include <stdio.h>

/* Y = A * X + Y for N numbers. A is a buffer with one number. */
static YoFunctionRef buildAxpy(YoContextRef C, int64_t N) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YoAddArgument(K, F32, NULL, 0);
  YoTensorRef X = YO_ARGUMENT(K, F32, N);
  YoTensorRef Y = YO_ARGUMENT(K, F32, N);

  YoBuildStore(Y, YoBuildAdd(YoBuildMul(A, X), Y));
  return K;
}

int main(void) {
  enum { N = 5 };
  float A = 10, X[N] = {1, 2, 3, 4, 5}, Y[N] = {1, 1, 1, 1, 1};

  YoContextRef C = YoContextCreate("cpu");
  if (!C) {
    fprintf(stderr, "no device: %s\n", YoGetLastError());
    return 1;
  }

  YoFunctionRef K = buildAxpy(C, N);
  YoBufferRef BufferA = YoCreateBuffer(C, YoF32Type(), NULL, 0);
  YoBufferRef BufferX = YO_BUFFER(C, YoF32Type(), N);
  YoBufferRef BufferY = YO_BUFFER(C, YoF32Type(), N);

  int Failed = YoWriteBuffer(BufferA, &A) || YoWriteBuffer(BufferX, X) ||
               YoWriteBuffer(BufferY, Y) ||
               YO_LAUNCH(K, BufferA, BufferX, BufferY) ||
               YoReadBuffer(BufferY, Y);
  if (Failed)
    fprintf(stderr, "error: %s\n", YoGetLastError());
  else
    printf("%g %g %g %g %g\n", Y[0], Y[1], Y[2], Y[3], Y[4]);

  YoContextDispose(C);
  return Failed;
}
```

```text
11 21 31 41 51
```

A number that changes between launches, like `A` here, is an argument without dimensions. A number
that is always the same is better as `YoConstFloatLike`, since the compiler can then use its value.

## Matrix product

`R[I][J]` is the sum of `A[I][L] * B[L][J]` over all `L`.

```c
/* R = A * B, for an M x N matrix A and an N x P matrix B. */
YoFunctionRef buildProduct(YoContextRef C, int64_t M, int64_t N, int64_t P) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YO_ARGUMENT(K, F32, M, N);
  YoTensorRef B = YO_ARGUMENT(K, F32, N, P);
  YoTensorRef R = YO_ARGUMENT(K, F32, M, P);
  YoTensorRef I = YoCreateAxis(K, M);
  YoTensorRef J = YoCreateAxis(K, P);
  YoTensorRef L = YoCreateAxis(K, N);

  YoTensorRef Product = YoBuildMul(YO_AT(A, I, L), YO_AT(B, L, J));
  YoBuildStore(YO_AT(R, I, J), YO_SUM(Product, L));
  return K;
}
```

Other products only differ in the positions. `YO_AT(B, J, L)` reads `B` transposed. One more axis
`T` in all three, as in `YO_AT(A, T, I, L)`, makes many products of small matrices at once.

## Matrix times vector

```c
/* Y = A * X, for an M x N matrix A. */
YoFunctionRef buildMatrixVector(YoContextRef C, int64_t M, int64_t N) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YO_ARGUMENT(K, F32, M, N);
  YoTensorRef X = YO_ARGUMENT(K, F32, N);
  YoTensorRef Y = YO_ARGUMENT(K, F32, M);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, N);

  YoBuildStore(YO_AT(Y, I),
               YO_SUM(YoBuildMul(YO_AT(A, I, J), YO_AT(X, J)), J));
  return K;
}
```

## Transposition

```c
/* B[J][I] = A[I][J], for an M x N matrix A with elements of any type. */
YoFunctionRef buildTranspose(YoContextRef C, YoType Ty, int64_t M, int64_t N) {
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YO_ARGUMENT(K, Ty, M, N);
  YoTensorRef B = YO_ARGUMENT(K, Ty, N, M);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, N);

  YoBuildStore(YO_AT(B, J, I), YO_AT(A, I, J));
  return K;
}
```

A square matrix can also be transposed in place, with one argument `A` and
`YoBuildStore(YO_AT(A, J, I), YO_AT(A, I, J))`: the value is read before anything is stored.

## Convolution

A position may be a sum of axes. This one computes only the results for which the whole window lies
in the image, so that no position is out of bounds.

```c
/* Convolve an image of H x W points and D channels with S x S windows. The
   result has H - S + 1 rows, W - S + 1 columns and E channels. */
YoFunctionRef buildConvolution(YoContextRef C, int64_t H, int64_t W, int64_t D,
                               int64_t S, int64_t E) {
  YoType F32 = YoF32Type();
  int64_t Rows = H - S + 1, Columns = W - S + 1;
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef Image = YO_ARGUMENT(K, F32, H, W, D);
  YoTensorRef Weights = YO_ARGUMENT(K, F32, S, S, D, E);
  YoTensorRef Result = YO_ARGUMENT(K, F32, Rows, Columns, E);
  YoTensorRef Y = YoCreateAxis(K, Rows), X = YoCreateAxis(K, Columns);
  YoTensorRef U = YoCreateAxis(K, S), V = YoCreateAxis(K, S);
  YoTensorRef In = YoCreateAxis(K, D), Out = YoCreateAxis(K, E);

  YoTensorRef Point = YO_AT(Image, YoBuildAdd(Y, U), YoBuildAdd(X, V), In);
  YoTensorRef Product = YoBuildMul(Point, YO_AT(Weights, U, V, In, Out));
  YoBuildStore(YO_AT(Result, Y, X, Out), YO_SUM(Product, U, V, In));
  return K;
}
```

To get a result of the same size as the image, move the points outside to the closest edge.
`YoBuildClamp` keeps a position between two others:

```c
/* The mean of the 3 x 3 points around each point of an H x W image. */
YoFunctionRef buildBlur(YoContextRef C, int64_t H, int64_t W) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef Image = YO_ARGUMENT(K, F32, H, W);
  YoTensorRef Result = YO_ARGUMENT(K, F32, H, W);
  YoTensorRef Y = YoCreateAxis(K, H), X = YoCreateAxis(K, W);
  YoTensorRef U = YoCreateAxis(K, 3), V = YoCreateAxis(K, 3);
  YoTensorRef Zero = YoConstIntLike(Y, 0), One = YoConstIntLike(Y, 1);

  YoTensorRef Row = YoBuildClamp(YoBuildSub(YoBuildAdd(Y, U), One), Zero,
                                 YoConstIntLike(Y, H - 1));
  YoTensorRef Column = YoBuildClamp(YoBuildSub(YoBuildAdd(X, V), One), Zero,
                                    YoConstIntLike(X, W - 1));
  YoTensorRef Sum = YO_SUM(YO_AT(Image, Row, Column), U, V);
  YoBuildStore(YO_AT(Result, Y, X), YoBuildDiv(Sum, YoConstFloatLike(Sum, 9)));
  return K;
}
```

## Stencil in a loop

The values are read before any is stored, so one array is enough. The points at the edge stay as
they are.

```c
/* Let heat flow on a grid of N x N points, for a number of steps, in place. */
YoFunctionRef buildHeat(YoContextRef C, int64_t N, int64_t Steps) {
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef Grid = YO_ARGUMENT(K, YoF32Type(), N, N);

  YoBeginLoop(K, Steps);
  YoTensorRef I = YoCreateAxis(K, N - 2), J = YoCreateAxis(K, N - 2);
  YoTensorRef One = YoConstIntLike(I, 1), Two = YoConstIntLike(I, 2);
  YoTensorRef Y = YoBuildAdd(I, One), X = YoBuildAdd(J, One);

  YoTensorRef Sides = YoBuildAdd(YO_AT(Grid, Y, J),
                                 YO_AT(Grid, Y, YoBuildAdd(J, Two)));
  YoTensorRef Ends = YoBuildAdd(YO_AT(Grid, I, X),
                                YO_AT(Grid, YoBuildAdd(I, Two), X));
  YoTensorRef Around = YoBuildAdd(Sides, Ends);
  YoTensorRef Middle = YO_AT(Grid, Y, X);
  YoTensorRef Next = YoBuildAdd(YoBuildMul(Middle, YoConstFloatLike(Middle, 0.5)),
                                YoBuildMul(Around, YoConstFloatLike(Around, 0.125)));
  YoBuildStore(YO_AT(Grid, Y, X), Next);
  YoEndLoop(K);
  return K;
}
```

## Softmax

The largest number of a row is taken away first, so that `exp` never overflows.

```c
/* The softmax of each row of an M x N matrix. */
YoFunctionRef buildSoftmax(YoContextRef C, int64_t M, int64_t N) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, F32, M, N);
  YoTensorRef Y = YO_ARGUMENT(K, F32, M, N);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, N);

  YoTensorRef V = YO_AT(X, I, J);
  YoTensorRef E = YoBuildExp(YoBuildSub(V, YO_REDUCE(YoMax, V, J)));
  YoBuildStore(YO_AT(Y, I, J), YoBuildDiv(E, YO_SUM(E, J)));
  return K;
}
```

## Layer normalization

```c
/* Give each row of an M x N matrix the mean 0 and the variance 1, and then
   scale and shift each column. */
YoFunctionRef buildLayerNorm(YoContextRef C, int64_t M, int64_t N) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, F32, M, N);
  YoTensorRef Scale = YO_ARGUMENT(K, F32, N);
  YoTensorRef Shift = YO_ARGUMENT(K, F32, N);
  YoTensorRef Y = YO_ARGUMENT(K, F32, M, N);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, N);

  YoTensorRef V = YO_AT(X, I, J);
  YoTensorRef Count = YoConstIntLike(V, N);
  YoTensorRef Far = YoBuildSub(V, YoBuildDiv(YO_SUM(V, J), Count));
  YoTensorRef Variance = YoBuildDiv(YO_SUM(YoBuildMul(Far, Far), J), Count);
  YoTensorRef Factor = YoBuildRsqrt(YoBuildAdd(Variance, YoConstFloatLike(V, 1e-5)));

  YoBuildStore(YO_AT(Y, I, J),
               YoBuildFMA(YoBuildMul(Far, Factor), YO_AT(Scale, J),
                          YO_AT(Shift, J)));
  return K;
}
```

## Attention

`T` tokens have queries, keys and values for `H` heads of `D` numbers each. The weights are used for
all `D` numbers of a result, so `YO_BIND` makes a tensor of them. With `IsCausal`, a token only sees
itself and those before it.

```c
#include <math.h>

/* R[I][G] = the sum over J of softmax(Q[I][G] . Key[J][G] / sqrt(D)) * V[J][G],
   for each head G. */
YoFunctionRef buildAttention(YoContextRef C, int64_t T, int64_t H, int64_t D,
                             int IsCausal) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef Query = YO_ARGUMENT(K, F32, T, H, D);
  YoTensorRef Key = YO_ARGUMENT(K, F32, T, H, D);
  YoTensorRef V = YO_ARGUMENT(K, F32, T, H, D);
  YoTensorRef R = YO_ARGUMENT(K, F32, T, H, D);
  YoTensorRef I = YoCreateAxis(K, T), J = YoCreateAxis(K, T);
  YoTensorRef G = YoCreateAxis(K, H), E = YoCreateAxis(K, D);

  YoTensorRef S = YO_SUM(YoBuildMul(YO_AT(Query, I, G, E), YO_AT(Key, J, G, E)), E);
  S = YoBuildMul(S, YoConstFloatLike(S, 1 / sqrt((double)D)));
  if (IsCausal)
    S = YoBuildSelect(YoBuildLe(J, I), S, YoConstFloatLike(S, -INFINITY));

  YoTensorRef X = YoBuildExp(YoBuildSub(S, YO_REDUCE(YoMax, S, J)));
  YoTensorRef Weights = YO_BIND(YoBuildDiv(X, YO_SUM(X, J)), G, I, J);

  YoTensorRef Product = YoBuildMul(YO_AT(Weights, G, I, J), YO_AT(V, J, G, E));
  YoBuildStore(YO_AT(R, I, G, E), YO_SUM(Product, J));
  return K;
}
```

## Histogram

Several indices lead to the same bin, so this needs an update. A store would lose some of them.

```c
/* Count how often each of the 256 values is in N bytes. */
YoFunctionRef buildHistogram(YoContextRef C, int64_t N) {
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, YoUIntType(8), N);
  YoTensorRef Bins = YO_ARGUMENT(K, YoUIntType(32), 256);
  YoTensorRef I = YoCreateAxis(K, N);
  YoTensorRef Bin = YoBuildCast(YO_AT(X, I), YoIndexType());

  YoBuildStore(Bins, YoConstIntLike(Bins, 0));
  YoBuildUpdate(YoAdd, YO_AT(Bins, Bin), YoConstIntLike(Bins, 1));
  return K;
}
```

## Products of small integers

The result of an operation has the type of its operands, so a sum of products of 8 bits would wrap
around. Cast before the product:

```c
/* R = A * B with elements of 8 bits, and sums of 32 bits. */
YoFunctionRef buildProduct8(YoContextRef C, int64_t M, int64_t N, int64_t P) {
  YoType SI8 = YoSIntType(8), SI32 = YoSIntType(32);
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YO_ARGUMENT(K, SI8, M, N);
  YoTensorRef B = YO_ARGUMENT(K, SI8, N, P);
  YoTensorRef R = YO_ARGUMENT(K, SI32, M, P);
  YoTensorRef I = YoCreateAxis(K, M);
  YoTensorRef J = YoCreateAxis(K, P);
  YoTensorRef L = YoCreateAxis(K, N);

  YoTensorRef Product = YoBuildMul(YoBuildCast(YO_AT(A, I, L), SI32),
                                   YoBuildCast(YO_AT(B, L, J), SI32));
  YoBuildStore(YO_AT(R, I, J), YO_SUM(Product, L));
  return K;
}
```

The way back to 8 bits needs a factor, rounding and limits, since `YoBuildCast` alone keeps the
lowest bits of a number that is too large:

```c
/* Y = X * Factor, rounded and limited to 8 bits, for N numbers. */
YoFunctionRef buildQuantize(YoContextRef C, int64_t N, double Factor) {
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, YoSIntType(32), N);
  YoTensorRef Y = YO_ARGUMENT(K, YoSIntType(8), N);

  YoTensorRef V = YoBuildCast(X, YoF32Type());
  V = YoBuildRound(YoBuildMul(V, YoConstFloatLike(V, Factor)));
  V = YoBuildClamp(V, YoConstIntLike(V, -128), YoConstIntLike(V, 127));
  YoBuildStore(Y, YoBuildCast(V, YoSIntType(8)));
  return K;
}
```

## Products of bits

If the bits of a word stand for the numbers 1 and -1, the product of two rows is a count of equal
bits. Here, all rows of `A` meet all rows of `B`, so each row should have its bits next to each
other.

```c
/* R[I][J] = the number of equal bits in row I of A and row J of B. A has M
   rows, B has P rows, and each row has W words of 64 bits. */
YoFunctionRef buildEqualBits(YoContextRef C, int64_t M, int64_t P, int64_t W) {
  YoType UI32 = YoUIntType(32), UI64 = YoUIntType(64);
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YO_ARGUMENT(K, UI64, M, W);
  YoTensorRef B = YO_ARGUMENT(K, UI64, P, W);
  YoTensorRef R = YO_ARGUMENT(K, UI32, M, P);
  YoTensorRef I = YoCreateAxis(K, M);
  YoTensorRef J = YoCreateAxis(K, P);
  YoTensorRef L = YoCreateAxis(K, W);

  YoTensorRef Same = YoBuildNot(YoBuildXor(YO_AT(A, I, L), YO_AT(B, J, L)));
  YoTensorRef Count = YoBuildCast(YoBuildPopCount(Same), UI32);
  YoBuildStore(YO_AT(R, I, J), YO_SUM(Count, L));
  return K;
}
```

The product of the rows as numbers is `2 * R[I][J] - 64 * W`.

Single bits work too: with `YoBoolType()`, memory has 8 elements in each byte. This is a product of
two matrices of bits, where `And` is the product:

```c
/* R[I][J] = the number of L for which A[I][L] and B[L][J] are both 1. */
YoFunctionRef buildProduct1(YoContextRef C, int64_t M, int64_t N, int64_t P) {
  YoType UI32 = YoUIntType(32);
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YO_ARGUMENT(K, YoBoolType(), M, N);
  YoTensorRef B = YO_ARGUMENT(K, YoBoolType(), N, P);
  YoTensorRef R = YO_ARGUMENT(K, UI32, M, P);
  YoTensorRef I = YoCreateAxis(K, M);
  YoTensorRef J = YoCreateAxis(K, P);
  YoTensorRef L = YoCreateAxis(K, N);

  YoTensorRef Both = YoBuildAnd(YO_AT(A, I, L), YO_AT(B, L, J));
  YoBuildStore(YO_AT(R, I, J), YO_SUM(YoBuildCast(Both, UI32), L));
  return K;
}
```

## Position of the largest number

There is no operation for this, but two reductions do it: the first finds the largest number, and
the second the first position that has it. Reductions do not work on the type of positions, so this
casts them to integers of 64 bits.

```c
/* P[I] = the first position of the largest number in row I. If the row has a
   NaN, P[I] is N. */
YoFunctionRef buildArgMax(YoContextRef C, int64_t M, int64_t N) {
  YoType SI64 = YoSIntType(64);
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, YoF32Type(), M, N);
  YoTensorRef P = YO_ARGUMENT(K, SI64, M);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, N);

  YoTensorRef V = YO_AT(X, I, J);
  YoTensorRef IsMost = YoBuildEq(V, YO_REDUCE(YoMax, V, J));
  YoTensorRef Position = YoBuildCast(J, SI64);
  Position = YoBuildSelect(IsMost, Position, YoConstIntLike(Position, N));
  YoBuildStore(YO_AT(P, I), YO_REDUCE(YoMin, Position, J));
  return K;
}
```

## Prefix sums

There is no operation for prefix sums either. This kernel adds each element to the one 1 after it,
then 2 after it, then 4, and so on. A store reads the old elements, so it works in place.

```c
/* X[I] = the sum of X[0] to X[I], for N numbers. */
YoFunctionRef buildPrefixSum(YoContextRef C, int64_t N) {
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, YoSIntType(32), N);

  for (int64_t Distance = 1; Distance < N; Distance *= 2) {
    YoTensorRef I = YoCreateAxis(K, N - Distance);
    YoTensorRef Place = YO_AT(X, YoBuildAdd(I, YoConstIntLike(I, Distance)));
    YoBuildStore(Place, YoBuildAdd(Place, YO_AT(X, I)));
  }
  return K;
}
```

This is more work than one pass over the array: about `log2(N)` passes. A plain loop in C can be the
better choice for a prefix sum alone. The loop in the recipe is one of C, which runs while the
kernel is built.

## Access by an index

A position may come from memory. It has to be cast to `YoIndexType()`, and Yo does not check whether
it is inside of the shape. This reads rows of a table, as for the embeddings of tokens:

```c
/* Out[I] = Table[Rows[I]], for M rows out of a table of N rows with D numbers. */
YoFunctionRef buildGather(YoContextRef C, int64_t M, int64_t N, int64_t D) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef Table = YO_ARGUMENT(K, F32, N, D);
  YoTensorRef Rows = YO_ARGUMENT(K, YoSIntType(32), M);
  YoTensorRef Out = YO_ARGUMENT(K, F32, M, D);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, D);

  YoTensorRef Row = YoBuildCast(YO_AT(Rows, I), YoIndexType());
  YoBuildStore(YO_AT(Out, I, J), YO_AT(Table, Row, J));
  return K;
}
```

This is the opposite, which adds rows into a table. The same row may come several times:

```c
/* Table[Rows[I]] += In[I], for M rows. */
YoFunctionRef buildScatter(YoContextRef C, int64_t M, int64_t N, int64_t D) {
  YoType F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef In = YO_ARGUMENT(K, F32, M, D);
  YoTensorRef Rows = YO_ARGUMENT(K, YoSIntType(32), M);
  YoTensorRef Table = YO_ARGUMENT(K, F32, N, D);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, D);

  YoTensorRef Row = YoBuildCast(YO_AT(Rows, I), YoIndexType());
  YoBuildUpdate(YoAdd, YO_AT(Table, Row, J), YO_AT(In, I, J));
  return K;
}
```

## Random numbers

There is no generator with a state, as all elements are computed at once. Instead, mix the bits of
the position and of a seed. This is the generator SplitMix64, whose state is only a counter:

```c
/* Fill X with N random numbers from 0 to 1, without 1. Each seed gives other
   numbers, and the same seed always the same ones. */
YoFunctionRef buildRandom(YoContextRef C, int64_t N) {
  YoType UI64 = YoUIntType(64), F32 = YoF32Type();
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef Seed = YoAddArgument(K, UI64, NULL, 0);
  YoTensorRef X = YO_ARGUMENT(K, F32, N);
  YoTensorRef I = YoCreateAxis(K, N);

  YoTensorRef Step = YoConstInt(K, UI64, (int64_t)0x9e3779b97f4a7c15u);
  YoTensorRef Count = YoBuildAdd(YoBuildCast(I, UI64), YoConstInt(K, UI64, 1));
  YoTensorRef Z = YoBuildAdd(Seed, YoBuildMul(Count, Step));
  Z = YoBuildXor(Z, YoBuildShr(Z, YoConstIntLike(Z, 30)));
  Z = YoBuildMul(Z, YoConstIntLike(Z, (int64_t)0xbf58476d1ce4e5b9u));
  Z = YoBuildXor(Z, YoBuildShr(Z, YoConstIntLike(Z, 27)));
  Z = YoBuildMul(Z, YoConstIntLike(Z, (int64_t)0x94d049bb133111ebu));
  Z = YoBuildXor(Z, YoBuildShr(Z, YoConstIntLike(Z, 31)));

  /* The upper 24 bits fit into a float without rounding. */
  YoTensorRef V = YoBuildCast(YoBuildShr(Z, YoConstIntLike(Z, 40)), F32);
  YoBuildStore(YO_AT(X, I), YoBuildMul(V, YoConstFloatLike(V, 0x1p-24)));
  return K;
}
```
