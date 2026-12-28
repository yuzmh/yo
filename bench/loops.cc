/* loops.cc - The loops that Yo is compared with.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   These are written as one would write them by hand, and both GCC and Clang
   translate them.  Sizes has the sizes, and P has the memory, in the order
   of the arguments of the kernel.  A name with BLAS uses OpenBLAS, which is
   loaded if it is there.  */

#include "Memory.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

extern "C"
{

using Len = int64_t;

/* Run a loop on all threads, if its WORK is worth it.  */
#define PRAGMA(x) _Pragma (#x)
#define PARALLEL(work) PRAGMA(omp parallel for schedule(static) if ((work) > 20000))
#define PARALLEL2(work)                                                        \
    PRAGMA(omp parallel for collapse(2) schedule(static) if ((work) > 20000))
#define SUM(work, s)                                                           \
    PRAGMA(omp parallel for simd reduction(+ : s) if (parallel : (work) > 20000))

/* OpenBLAS with integers of 64 bits.  The numbers are those of cblas.h.  */
enum
{
    ROWS = 101,
    PLAIN = 111,
    TURNED = 112
};

static void (*Sgemm) (int, int, int, Len, Len, Len, float, const float *, Len,
                      const float *, Len, float, float *, Len);
static void (*Dgemm) (int, int, int, Len, Len, Len, double, const double *, Len,
                      const double *, Len, double, double *, Len);
static void (*Sgemv) (int, int, Len, Len, float, const float *, Len,
                      const float *, Len, float, float *, Len);
static float (*Sdot) (Len, const float *, Len, const float *, Len);
static float (*Ssum) (Len, const float *, Len);
static void (*Somatcopy) (int, int, Len, Len, float, const float *, Len,
                          float *, Len);
bool HasBLAS;

/* Return SIZE bytes of zeros.  */
static AnyPointer
allocate (size_t Size)
{
    return { calloc (Size, 1) };
}

__attribute__ ((constructor)) static void
loadblas (void)
{
    void *L = dlopen ("libopenblas_64.so.0", RTLD_NOW | RTLD_LOCAL);

    if (!L)
        return;

    *(void **)&Sgemm = dlsym (L, "cblas_sgemm");
    *(void **)&Dgemm = dlsym (L, "cblas_dgemm");
    *(void **)&Sgemv = dlsym (L, "cblas_sgemv");
    *(void **)&Sdot = dlsym (L, "cblas_sdot");
    *(void **)&Ssum = dlsym (L, "cblas_ssum");
    *(void **)&Somatcopy = dlsym (L, "cblas_somatcopy");
    HasBLAS = Sgemm && Dgemm && Sgemv && Sdot && Ssum && Somatcopy;
}

/* Matrix products.  N is M, K, N.  */

#define PRODUCT(name, type)                                                    \
    void name (const Len *Sizes, const AnyPointer *p)                          \
    {                                                                          \
        const type *__restrict a = p[0], *__restrict b = p[1];                 \
        type *__restrict c = p[2];                                             \
        const Len SizeM = Sizes[0], SizeK = Sizes[1], SizeN = Sizes[2];        \
                                                                               \
        PARALLEL (SizeM * SizeK * SizeN)                                       \
        for (Len i = 0; i < SizeM; i++)                                        \
        {                                                                      \
            for (Len j = 0; j < SizeN; j++)                                    \
                c[i * SizeN + j] = 0;                                          \
            for (Len k = 0; k < SizeK; k++)                                    \
                for (Len j = 0; j < SizeN; j++)                                \
                    c[i * SizeN + j] += a[i * SizeK + k] * b[k * SizeN + j];   \
        }                                                                      \
    }

PRODUCT (mat32, float)
PRODUCT (mat64, double)

void
mat32BLAS (const Len *Sizes, const AnyPointer *P)
{
    Sgemm (ROWS, PLAIN, PLAIN, Sizes[0], Sizes[2], Sizes[1], 1, P[0], Sizes[1],
           P[1], Sizes[2], 0, P[2], Sizes[2]);
}

void
mat64BLAS (const Len *Sizes, const AnyPointer *P)
{
    Dgemm (ROWS, PLAIN, PLAIN, Sizes[0], Sizes[2], Sizes[1], 1, P[0], Sizes[1],
           P[1], Sizes[2], 0, P[2], Sizes[2]);
}

/* The second matrix is N x K.  */
void
matTurned (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict A = P[0], *__restrict B = P[1];
    float *__restrict C = P[2];
    const Len SizeM = Sizes[0], SizeK = Sizes[1], SizeN = Sizes[2];

    PARALLEL (SizeM * SizeK * SizeN)
    for (Len I = 0; I < SizeM; I++)
        for (Len J = 0; J < SizeN; J++)
        {
            float S = 0;

            for (Len K = 0; K < SizeK; K++)
                S += A[I * SizeK + K] * B[J * SizeK + K];

            C[I * SizeN + J] = S;
        }
}

void
matTurnedBLAS (const Len *Sizes, const AnyPointer *P)
{
    Sgemm (ROWS, PLAIN, TURNED, Sizes[0], Sizes[2], Sizes[1], 1, P[0], Sizes[1],
           P[1], Sizes[1], 0, P[2], Sizes[2]);
}

/* max (a b + bias, 0), where the arguments are a, b, bias and the result.  */
static void
relu (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict Bias = P[2];
    float *__restrict C = P[3];
    const Len SizeM = Sizes[0], SizeN = Sizes[2];

    PARALLEL (SizeM * SizeN)
    for (Len I = 0; I < SizeM; I++)
        for (Len J = 0; J < SizeN; J++)
            C[I * SizeN + J] = fmaxf (C[I * SizeN + J] + Bias[J], 0);
}

void
matRelu (const Len *Sizes, const AnyPointer *P)
{
    const AnyPointer Args[] = { P[0], P[1], P[3] };

    mat32 (Sizes, Args);
    relu (Sizes, P);
}

void
matReluBLAS (const Len *Sizes, const AnyPointer *P)
{
    const AnyPointer Args[] = { P[0], P[1], P[3] };

    mat32BLAS (Sizes, Args);
    relu (Sizes, P);
}

/* Many small products: N is the number of them, and then M, K, N.  */
void
matMany (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict A = P[0], *__restrict B = P[1];
    float *__restrict C = P[2];
    const Len SizeM = Sizes[1], SizeK = Sizes[2], SizeN = Sizes[3];

    PARALLEL (Sizes[0] * SizeM * SizeK * SizeN)
    for (Len T = 0; T < Sizes[0]; T++)
    {
        const float *__restrict X = A + T * SizeM * SizeK, *__restrict Y
                                                           = B
                                                             + T * SizeK
                                                                   * SizeN;

        float *__restrict Z = C + T * SizeM * SizeN;

        for (Len I = 0; I < SizeM; I++)
        {
            for (Len J = 0; J < SizeN; J++)
                Z[I * SizeN + J] = 0;

            for (Len K = 0; K < SizeK; K++)
                for (Len J = 0; J < SizeN; J++)
                    Z[I * SizeN + J] += X[I * SizeK + K] * Y[K * SizeN + J];
        }
    }
}

/* Products of small integers.  The columns of the second matrix are put
   next to each other first, so that compilers find the fast instructions
   for sums of products.  */
#define SMALL(name, type, getb, geta)                                          \
    void name (const Len *Sizes, const AnyPointer *p)                          \
    {                                                                          \
        const uint8_t *__restrict pa = p[0], *__restrict pb = p[1];            \
        int32_t *__restrict c = p[2];                                          \
        const Len SizeM = Sizes[0], SizeK = Sizes[1], SizeN = Sizes[2];        \
        type *__restrict a = allocate ((size_t)(SizeM * SizeK));               \
        type *__restrict b = allocate ((size_t)(SizeN * SizeK));               \
                                                                               \
        PARALLEL (SizeM * SizeK)                                               \
        for (Len i = 0; i < SizeM * SizeK; i++)                                \
            a[i] = (type)(geta);                                               \
        PARALLEL (SizeN * SizeK)                                               \
        for (Len j = 0; j < SizeN; j++)                                        \
            for (Len k = 0; k < SizeK; k++)                                    \
                b[j * SizeK + k] = (type)(getb);                               \
        PARALLEL (SizeM * SizeK * SizeN)                                       \
        for (Len i = 0; i < SizeM; i++)                                        \
            for (Len j = 0; j < SizeN; j++)                                    \
            {                                                                  \
                int32_t s = 0;                                                 \
                for (Len k = 0; k < SizeK; k++)                                \
                    s += a[i * SizeK + k] * b[j * SizeK + k];                  \
                c[i * SizeN + j] = s;                                          \
            }                                                                  \
        free (a);                                                              \
        free (b);                                                              \
    }

SMALL (mat8, int8_t, pb[k * SizeN + j], pa[i])
SMALL (mat4, uint8_t, pb[(k * SizeN + j) / 2] >> (k * SizeN + j) % 2 * 4 & 15,
       pa[i / 2] >> i % 2 * 4 & 15)

/* Bits that are equal, for rows of K words in both matrices.  */
void
matBits (const Len *Sizes, const AnyPointer *P)
{
    const uint64_t *__restrict A = P[0], *__restrict B = P[1];
    uint32_t *__restrict C = P[2];
    const Len SizeM = Sizes[0], SizeK = Sizes[1], SizeN = Sizes[2];

    PARALLEL (SizeM * SizeK * SizeN)
    for (Len I = 0; I < SizeM; I++)
        for (Len J = 0; J < SizeN; J++)
        {
            uint32_t S = 0;

            for (Len K = 0; K < SizeK; K++)
                S += (uint32_t)__builtin_popcountll (
                    ~(A[I * SizeK + K] ^ B[J * SizeK + K]));

            C[I * SizeN + J] = S;
        }
}

/* Products of matrices whose elements are single bits.  K divides by 64.  */
void
mat1 (const Len *Sizes, const AnyPointer *P)
{
    const uint64_t *__restrict A = P[0], *__restrict B = P[1];
    uint32_t *__restrict C = P[2];
    const Len SizeM = Sizes[0], SizeK = Sizes[1], SizeN = Sizes[2],
              SizeW = SizeK / 64;

    uint64_t *__restrict T = allocate ((size_t)(SizeN * SizeW) * 8);

    PARALLEL (SizeN * SizeK)
    for (Len J = 0; J < SizeN; J++)
        for (Len K = 0; K < SizeK; K++)
        {
            Len E = K * SizeN + J;
            T[J * SizeW + K / 64] |= (B[E / 64] >> E % 64 & 1) << K % 64;
        }

    PARALLEL (SizeM * SizeW * SizeN)
    for (Len I = 0; I < SizeM; I++)
        for (Len J = 0; J < SizeN; J++)
        {
            uint32_t S = 0;

            for (Len K = 0; K < SizeW; K++)
                S += (uint32_t)__builtin_popcountll (A[I * SizeW + K]
                                                     & T[J * SizeW + K]);

            C[I * SizeN + J] = S;
        }

    free (T);
}

/* y = A x, for an M x N matrix.  */
void
gemv (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict A = P[0], *__restrict X = P[1];
    float *__restrict Y = P[2];
    const Len SizeM = Sizes[0], SizeN = Sizes[1];

    PARALLEL (SizeM * SizeN)
    for (Len I = 0; I < SizeM; I++)
    {
        float S = 0;

        for (Len J = 0; J < SizeN; J++)
            S += A[I * SizeN + J] * X[J];

        Y[I] = S;
    }
}

void
gemvBLAS (const Len *Sizes, const AnyPointer *P)
{
    Sgemv (ROWS, PLAIN, Sizes[0], Sizes[1], 1, P[0], Sizes[1], P[1], 1, 0, P[2],
           1);
}

/* y = A^T x.  */
void
gemvTurned (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict A = P[0], *__restrict X = P[1];
    float *__restrict Y = P[2];
    const Len SizeM = Sizes[0], SizeN = Sizes[1];

    memset (Y, 0, (size_t)SizeN * sizeof *Y);

    PRAGMA(omp parallel for reduction(+ : Y[:SizeN]) if (SizeM * SizeN > 20000))
    for (Len I = 0; I < SizeM; I++)
        for (Len J = 0; J < SizeN; J++)
            Y[J] += A[I * SizeN + J] * X[I];
}

void
gemvTurnedBLAS (const Len *Sizes, const AnyPointer *P)
{
    Sgemv (ROWS, TURNED, Sizes[0], Sizes[1], 1, P[0], Sizes[1], P[1], 1, 0,
           P[2], 1);
}

/* Vectors of N elements.  */

void
dot (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict X = P[0], *__restrict Y = P[1];
    float S = 0;

    SUM (Sizes[0], S)
    for (Len I = 0; I < Sizes[0]; I++)
        S += X[I] * Y[I];

    *(float *)P[2] = S;
}

void
dotBLAS (const Len *Sizes, const AnyPointer *P)
{
    *(float *)P[2] = Sdot (Sizes[0], P[0], 1, P[1], 1);
}

void
sum (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict X = P[0];
    float S = 0;

    SUM (Sizes[0], S)
    for (Len I = 0; I < Sizes[0]; I++)
        S += X[I];

    *(float *)P[1] = S;
}

void
sumBLAS (const Len *Sizes, const AnyPointer *P)
{
    *(float *)P[1] = Ssum (Sizes[0], P[0], 1);
}

/* An elementwise computation of Z from X and Y.  */
#define EACH(name, value)                                                      \
    void name (const Len *Sizes, const AnyPointer *p)                          \
    {                                                                          \
        const float *__restrict x = p[0], *__restrict y = p[1];                \
        float *__restrict z = p[2];                                            \
                                                                               \
        PARALLEL (Sizes[0])                                                    \
        for (Len i = 0; i < Sizes[0]; i++)                                     \
            z[i] = value;                                                      \
    }

EACH (triad, x[i] + 3 * y[i])
EACH (chain, fmaxf (fabsf ((x[i] + y[i]) * x[i] - y[i]), 0.5f) * 2)

/* An elementwise function.  */
#define MAP(name, value)                                                       \
    void name (const Len *Sizes, const AnyPointer *p)                          \
    {                                                                          \
        const float *__restrict x = p[0];                                      \
        float *__restrict z = p[1];                                            \
                                                                               \
        PARALLEL (Sizes[0] * 8)                                                \
        for (Len i = 0; i < Sizes[0]; i++)                                     \
            z[i] = value;                                                      \
    }

MAP (mapExp, expf (x[i]))
MAP (mapTanh, tanhf (x[i]))
MAP (mapLog, logf (fabsf (x[i]) + 1))
MAP (mapSin, sinf (x[i]))

/* Rows of an M x N matrix.  */

static void
softRow (const float *__restrict X, float *__restrict Y, Len N)
{
    float Top = X[0], S = 0;

    for (Len J = 0; J < N; J++)
        Top = X[J] > Top ? X[J] : Top;

    for (Len J = 0; J < N; J++)
    {
        Y[J] = expf (X[J] - Top);
        S += Y[J];
    }

    for (Len J = 0; J < N; J++)
        Y[J] /= S;
}

void
softmax (const Len *Sizes, const AnyPointer *P)
{
    const float *X = P[0];
    float *Y = P[1];

    PARALLEL (Sizes[0] * Sizes[1] * 8)
    for (Len I = 0; I < Sizes[0]; I++)
        softRow (X + I * Sizes[1], Y + I * Sizes[1], Sizes[1]);
}

static void
normRow (const float *__restrict X, float *__restrict Y, Len N)
{
    float Mean = 0, Var = 0;

    for (Len J = 0; J < N; J++)
        Mean += X[J];

    Mean /= (float)N;

    for (Len J = 0; J < N; J++)
        Var += (X[J] - Mean) * (X[J] - Mean);

    float Scale = 1 / sqrtf (Var / (float)N + 1e-5f);

    for (Len J = 0; J < N; J++)
        Y[J] = (X[J] - Mean) * Scale;
}

void
norm (const Len *Sizes, const AnyPointer *P)
{
    const float *X = P[0];
    float *Y = P[1];

    PARALLEL (Sizes[0] * Sizes[1] * 4)
    for (Len I = 0; I < Sizes[0]; I++)
        normRow (X + I * Sizes[1], Y + I * Sizes[1], Sizes[1]);
}

/* Grids.  */

/* N[1] passes of a stencil with five points over an N x N grid.  */
void
heat (const Len *Sizes, const AnyPointer *P)
{
    const Len SizeN = Sizes[0];
    float *A = P[0], *B = allocate ((size_t)(SizeN * SizeN) * sizeof *B),
          *Old = B;

    memcpy (B, A, (size_t)(SizeN * SizeN) * sizeof *B);

    for (Len T = 0; T < Sizes[1]; T++)
    {
        const float *__restrict X = A;
        float *__restrict Y = B;

        PARALLEL (SizeN * SizeN)
        for (Len I = 1; I < SizeN - 1; I++)
            for (Len J = 1; J < SizeN - 1; J++)
                Y[I * SizeN + J]
                    = 0.5f * X[I * SizeN + J]
                      + 0.125f
                            * (X[I * SizeN + J - 1] + X[I * SizeN + J + 1]
                               + X[I * SizeN - SizeN + J]
                               + X[I * SizeN + SizeN + J]);

        A = B;
        B = (float *)X;
    }

    if (Sizes[1] % 2)
        memcpy (B, A, (size_t)(SizeN * SizeN) * sizeof *B);

    free (Old);
}

/* N results from N + K - 1 elements and K weights.  */
void
conv1D (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict X = P[0], *__restrict W = P[1];
    float *__restrict Y = P[2];

    PARALLEL (Sizes[0] * Sizes[1])
    for (Len B = 0; B < Sizes[0]; B += 1024)
    {
        Len End = B + 1024 < Sizes[0] ? B + 1024 : Sizes[0];

        for (Len I = B; I < End; I++)
            Y[I] = 0;

        for (Len K = 0; K < Sizes[1]; K++)
            for (Len I = B; I < End; I++)
                Y[I] += X[I + K] * W[K];
    }
}

/* N x N results with K x K weights.  */
void
conv2D (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict X = P[0], *__restrict W = P[1];
    float *__restrict Y = P[2];
    const Len SizeN = Sizes[0], SizeK = Sizes[1], Width = SizeN + SizeK - 1;

    PARALLEL (SizeN * SizeN * SizeK * SizeK)
    for (Len I = 0; I < SizeN; I++)
    {
        for (Len J = 0; J < SizeN; J++)
            Y[I * SizeN + J] = 0;

        for (Len K = 0; K < SizeK; K++)
            for (Len L = 0; L < SizeK; L++)
                for (Len J = 0; J < SizeN; J++)
                    Y[I * SizeN + J]
                        += X[(I + K) * Width + J + L] * W[K * SizeK + L];
    }
}

/* The same with C channels of the image and D of the result, which are the
   last dimension.  The weights are K x K x C x D.  */
void
convChannels (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict X = P[0], *__restrict W = P[1];
    float *__restrict Y = P[2];
    const Len SizeN = Sizes[0], SizeK = Sizes[1], SizeC = Sizes[2],
              SizeD = Sizes[3], Width = SizeN + SizeK - 1;

    PARALLEL2 (SizeN * SizeN * SizeK * SizeK * SizeC * SizeD)
    for (Len I = 0; I < SizeN; I++)
        for (Len J = 0; J < SizeN; J++)
        {
            float *__restrict R = Y + (I * SizeN + J) * SizeD;

            for (Len D = 0; D < SizeD; D++)
                R[D] = 0;

            for (Len K = 0; K < SizeK; K++)
                for (Len L = 0; L < SizeK; L++)
                    for (Len C = 0; C < SizeC; C++)
                        for (Len D = 0; D < SizeD; D++)
                            R[D] += X[((I + K) * Width + J + L) * SizeC + C]
                                    * W[((K * SizeK + L) * SizeC + C) * SizeD
                                        + D];
        }
}

/* Transpose an M x N matrix in squares.  */
#define TURN(name, type)                                                       \
    void name (const Len *Sizes, const AnyPointer *p)                          \
    {                                                                          \
        const type *__restrict x = p[0];                                       \
        type *__restrict y = p[1];                                             \
        const Len SizeM = Sizes[0], SizeN = Sizes[1], SizeS = 16;              \
                                                                               \
        PARALLEL (SizeM * SizeN)                                               \
        for (Len jj = 0; jj < SizeN; jj += SizeS)                              \
            for (Len ii = 0; ii < SizeM; ii += SizeS)                          \
                for (Len j = jj;                                               \
                     j < (jj + SizeS < SizeN ? jj + SizeS : SizeN); j++)       \
                    for (Len i = ii;                                           \
                         i < (ii + SizeS < SizeM ? ii + SizeS : SizeM); i++)   \
                        y[j * SizeM + i] = x[i * SizeN + j];                   \
    }

TURN (turn32, float)
TURN (turn8, uint8_t)

void
turn32BLAS (const Len *Sizes, const AnyPointer *P)
{
    Somatcopy (ROWS, TURNED, Sizes[0], Sizes[1], 1, P[0], Sizes[1], P[1],
               Sizes[0]);
}

/* y[k][j][i] = x[i][j][k].  */
void
turn3 (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict X = P[0];
    float *__restrict Y = P[1];
    const Len A = Sizes[0], B = Sizes[1], SizeC = Sizes[2], SizeS = 16;

    PARALLEL2 (A * B * SizeC)
    for (Len Kk = 0; Kk < SizeC; Kk += SizeS)
        for (Len J = 0; J < B; J++)
            for (Len Ii = 0; Ii < A; Ii += SizeS)
                for (Len K = Kk; K < (Kk + SizeS < SizeC ? Kk + SizeS : SizeC);
                     K++)
                    for (Len I = Ii; I < (Ii + SizeS < A ? Ii + SizeS : A); I++)
                        Y[(K * B + J) * A + I] = X[(I * B + J) * SizeC + K];
}

void
hist (const Len *Sizes, const AnyPointer *P)
{
    const uint8_t *__restrict X = P[0];
    uint32_t *__restrict C = P[1];

    memset (C, 0, 256 * sizeof *C);

    PRAGMA(omp parallel for reduction(+ : C[:256]) if (Sizes[0] > 20000))
    for (Len I = 0; I < Sizes[0]; I++)
        C[X[I]]++;
}

/* Bits.  */

void
popcnt (const Len *Sizes, const AnyPointer *P)
{
    const uint64_t *__restrict X = P[0];
    uint64_t S = 0;

    SUM (Sizes[0], S)
    for (Len I = 0; I < Sizes[0]; I++)
        S += (uint64_t)__builtin_popcountll (X[I]);

    *(uint64_t *)P[1] = S;
}

/* The distance of the row Y from each of M rows of N words.  */
void
hamming (const Len *Sizes, const AnyPointer *P)
{
    const uint64_t *__restrict X = P[0], *__restrict Y = P[1];
    uint32_t *__restrict D = P[2];
    const Len SizeN = Sizes[1];

    PARALLEL (Sizes[0] * SizeN)
    for (Len I = 0; I < Sizes[0]; I++)
    {
        uint32_t S = 0;

        for (Len J = 0; J < SizeN; J++)
            S += (uint32_t)__builtin_popcountll (X[I * SizeN + J] ^ Y[J]);

        D[I] = S;
    }
}

void
bitXorWords (const Len *Sizes, const AnyPointer *P)
{
    const uint64_t *__restrict X = P[0], *__restrict Y = P[1];
    uint64_t *__restrict Z = P[2];

    PARALLEL (Sizes[0])
    for (Len I = 0; I < Sizes[0]; I++)
        Z[I] = X[I] ^ Y[I];
}

/* Bit I of Z tells whether X[I] is below Y[I].  */
void
mask (const Len *Sizes, const AnyPointer *P)
{
    const float *__restrict X = P[0], *__restrict Y = P[1];
    uint8_t *__restrict Z = P[2];

    PARALLEL (Sizes[0])
    for (Len I = 0; I < Sizes[0] / 8; I++)
    {
        unsigned B = 0;

        for (Len J = 0; J < 8; J++)
            B |= (unsigned)(X[I * 8 + J] < Y[I * 8 + J]) << J;

        Z[I] = (uint8_t)B;
    }
}

/* Take X where the bit of M is 1, and Y elsewhere.  */
void
choose (const Len *Sizes, const AnyPointer *P)
{
    const uint8_t *__restrict M = P[0];
    const float *__restrict X = P[1], *__restrict Y = P[2];
    float *__restrict Z = P[3];

    PARALLEL (Sizes[0])
    for (Len I = 0; I < Sizes[0] / 8; I++)
        for (Len J = 0; J < 8; J++)
            Z[I * 8 + J] = M[I] >> J & 1 ? X[I * 8 + J] : Y[I * 8 + J];
}

/* A block of a transformer.  */

/* The products of the block, by hand or by OpenBLAS.  */
static void
multiply (bool UseBLAS, Len M, Len K, Len N, const float *A, const float *B,
          float *C)
{
    const Len Size[] = { M, K, N };
    const AnyPointer P[] = { { (void *)A }, { (void *)B }, { C } };

    (UseBLAS ? mat32BLAS : mat32) (Size, P);
}

/* The arguments are x (T x D), the weights of the query, key and value (D
   x D each), those of the result (D x D), up (D x 4D), down (4D x D), and
   the output.  Sizes has T, D and the number H of heads.  */
static void
block (bool UseBLAS, const Len *Sizes, const AnyPointer *P)
{
    const Len SizeT = Sizes[0], SizeD = Sizes[1], SizeH = Sizes[2],
              SizeE = SizeD / SizeH;

    const float *X = P[0];
    const Len Shape[] = { SizeT, SizeD };
    float *Out = P[7];
    size_t Row = (size_t)(SizeT * SizeD) * sizeof (float);
    float *In = allocate (Row), *Q = allocate (Row), *K = allocate (Row);
    float *V = allocate (Row), *Z = allocate (Row), *Mid = allocate (4 * Row);

    const AnyPointer First[] = { { (void *)X }, { In } },
                     Second[] = { { Q }, { In } };

    norm (Shape, First);
    multiply (UseBLAS, SizeT, SizeD, SizeD, In, P[1], Q);
    multiply (UseBLAS, SizeT, SizeD, SizeD, In, P[2], K);
    multiply (UseBLAS, SizeT, SizeD, SizeD, In, P[3], V);

    PARALLEL (SizeT * SizeT * SizeD)
    for (Len H = 0; H < SizeH; H++)
    {
        float *S = allocate ((size_t)(2 * SizeT) * sizeof *S), *W = S + SizeT;

        for (Len I = 0; I < SizeT; I++)
        {
            float *__restrict R = Z + I * SizeD + H * SizeE;

            for (Len J = 0; J < SizeT; J++)
            {
                float Sum = 0;

                for (Len E = 0; E < SizeE; E++)
                    Sum += Q[I * SizeD + H * SizeE + E]
                           * K[J * SizeD + H * SizeE + E];

                S[J] = Sum / sqrtf ((float)SizeE);
            }

            softRow (S, W, SizeT);

            for (Len E = 0; E < SizeE; E++)
                R[E] = 0;

            for (Len J = 0; J < SizeT; J++)
                for (Len E = 0; E < SizeE; E++)
                    R[E] += W[J] * V[J * SizeD + H * SizeE + E];
        }

        free (S);
    }

    multiply (UseBLAS, SizeT, SizeD, SizeD, Z, P[4], Q);

    for (Len I = 0; I < SizeT * SizeD; I++)
        Q[I] += X[I];

    norm (Shape, Second);
    multiply (UseBLAS, SizeT, SizeD, 4 * SizeD, In, P[5], Mid);

    for (Len I = 0; I < 4 * SizeT * SizeD; I++)
        Mid[I] = fmaxf (Mid[I], 0);

    multiply (UseBLAS, SizeT, 4 * SizeD, SizeD, Mid, P[6], Out);

    for (Len I = 0; I < SizeT * SizeD; I++)
        Out[I] += Q[I];

    free (In), free (Q), free (K), free (V), free (Z), free (Mid);
}

void
net (const Len *Sizes, const AnyPointer *P)
{
    block (0, Sizes, P);
}

void
netBLAS (const Len *Sizes, const AnyPointer *P)
{
    block (1, Sizes, P);
}

} /* extern "C"  */
