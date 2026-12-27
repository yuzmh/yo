/* The loops that YoPi is compared with, as one would write them by hand.
   SPDX-License-Identifier: MIT

   bench.h builds this file with GCC and with Clang.  N has the sizes, and P has
   the memory, in the order of the arguments of the kernel.  A name with _blas
   uses OpenBLAS, which is loaded if it is there.  */

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t len;

/* Run a loop on all threads, if its WORK is worth it.  */
#define PRAGMA(x) _Pragma(#x)
#define PARALLEL(work) PRAGMA(omp parallel for schedule(static) if ((work) > 20000))
#define PARALLEL2(work)                                                        \
    PRAGMA(omp parallel for collapse(2) schedule(static) if ((work) > 20000))
#define SUM(work, s)                                                           \
    PRAGMA(omp parallel for simd reduction(+ : s) if (parallel : (work) > 20000))

/* OpenBLAS with integers of 64 bits.  The numbers are those of cblas.h.  */
enum { ROWS = 101, PLAIN = 111, TURNED = 112 };

static void (*sgemm)(int, int, int, len, len, len, float, const float *, len,
                     const float *, len, float, float *, len);
static void (*dgemm)(int, int, int, len, len, len, double, const double *, len,
                     const double *, len, double, double *, len);
static void (*sgemv)(int, int, len, len, float, const float *, len,
                     const float *, len, float, float *, len);
static float (*sdot)(len, const float *, len, const float *, len);
static float (*ssum)(len, const float *, len);
static void (*somatcopy)(int, int, len, len, float, const float *, len, float *,
                         len);
int blasready;

__attribute__((constructor)) static void loadblas(void)
{
    void *l = dlopen("libopenblas_64.so.0", RTLD_NOW | RTLD_LOCAL);

    if (!l)
        return;
    *(void **)&sgemm = dlsym(l, "cblas_sgemm");
    *(void **)&dgemm = dlsym(l, "cblas_dgemm");
    *(void **)&sgemv = dlsym(l, "cblas_sgemv");
    *(void **)&sdot = dlsym(l, "cblas_sdot");
    *(void **)&ssum = dlsym(l, "cblas_ssum");
    *(void **)&somatcopy = dlsym(l, "cblas_somatcopy");
    blasready = sgemm && dgemm && sgemv && sdot && ssum && somatcopy;
}

/* Matrix products.  N is M, K, N.  */

#define PRODUCT(name, type)                                                    \
    void name(const len *n, void *const *p)                                    \
    {                                                                          \
        const type *restrict a = p[0], *restrict b = p[1];                     \
        type *restrict c = p[2];                                               \
        const len M = n[0], K = n[1], N = n[2];                                \
                                                                               \
        PARALLEL(M * K * N)                                                    \
        for (len i = 0; i < M; i++) {                                          \
            for (len j = 0; j < N; j++)                                        \
                c[i * N + j] = 0;                                              \
            for (len k = 0; k < K; k++)                                        \
                for (len j = 0; j < N; j++)                                    \
                    c[i * N + j] += a[i * K + k] * b[k * N + j];               \
        }                                                                      \
    }

PRODUCT(mat32, float)
PRODUCT(mat64, double)

void mat32_blas(const len *n, void *const *p)
{
    sgemm(ROWS, PLAIN, PLAIN, n[0], n[2], n[1], 1, p[0], n[1], p[1], n[2], 0,
          p[2], n[2]);
}

void mat64_blas(const len *n, void *const *p)
{
    dgemm(ROWS, PLAIN, PLAIN, n[0], n[2], n[1], 1, p[0], n[1], p[1], n[2], 0,
          p[2], n[2]);
}

/* The second matrix is N x K.  */
void matturn(const len *n, void *const *p)
{
    const float *restrict a = p[0], *restrict b = p[1];
    float *restrict c = p[2];
    const len M = n[0], K = n[1], N = n[2];

    PARALLEL(M * K * N)
    for (len i = 0; i < M; i++)
        for (len j = 0; j < N; j++) {
            float s = 0;
            for (len k = 0; k < K; k++)
                s += a[i * K + k] * b[j * K + k];
            c[i * N + j] = s;
        }
}

void matturn_blas(const len *n, void *const *p)
{
    sgemm(ROWS, PLAIN, TURNED, n[0], n[2], n[1], 1, p[0], n[1], p[1], n[1], 0,
          p[2], n[2]);
}

/* max (a b + bias, 0), where the arguments are a, b, bias and the result.  */
static void relu(const len *n, void *const *p)
{
    const float *restrict bias = p[2];
    float *restrict c = p[3];
    const len M = n[0], N = n[2];

    PARALLEL(M * N)
    for (len i = 0; i < M; i++)
        for (len j = 0; j < N; j++)
            c[i * N + j] = fmaxf(c[i * N + j] + bias[j], 0);
}

void matrelu(const len *n, void *const *p)
{
    mat32(n, (void *const[]){p[0], p[1], p[3]});
    relu(n, p);
}

void matrelu_blas(const len *n, void *const *p)
{
    mat32_blas(n, (void *const[]){p[0], p[1], p[3]});
    relu(n, p);
}

/* Many small products: N is the number of them, and then M, K, N.  */
void matmany(const len *n, void *const *p)
{
    const float *restrict a = p[0], *restrict b = p[1];
    float *restrict c = p[2];
    const len M = n[1], K = n[2], N = n[3];

    PARALLEL(n[0] * M * K * N)
    for (len t = 0; t < n[0]; t++) {
        const float *restrict x = a + t * M * K, *restrict y = b + t * K * N;
        float *restrict z = c + t * M * N;

        for (len i = 0; i < M; i++) {
            for (len j = 0; j < N; j++)
                z[i * N + j] = 0;
            for (len k = 0; k < K; k++)
                for (len j = 0; j < N; j++)
                    z[i * N + j] += x[i * K + k] * y[k * N + j];
        }
    }
}

/* Products of small integers.  The columns of the second matrix are put next to
   each other first, so that compilers find the fast instructions for sums of
   products.  */
#define SMALL(name, type, getb, geta)                                          \
    void name(const len *n, void *const *p)                                    \
    {                                                                          \
        const uint8_t *restrict pa = p[0], *restrict pb = p[1];                \
        int32_t *restrict c = p[2];                                            \
        const len M = n[0], K = n[1], N = n[2];                                \
        type *restrict a = malloc((size_t)(M * K));                            \
        type *restrict b = malloc((size_t)(N * K));                            \
                                                                               \
        PARALLEL(M * K)                                                        \
        for (len i = 0; i < M * K; i++)                                        \
            a[i] = (type)(geta);                                               \
        PARALLEL(N * K)                                                        \
        for (len j = 0; j < N; j++)                                            \
            for (len k = 0; k < K; k++)                                        \
                b[j * K + k] = (type)(getb);                                   \
        PARALLEL(M * K * N)                                                    \
        for (len i = 0; i < M; i++)                                            \
            for (len j = 0; j < N; j++) {                                      \
                int32_t s = 0;                                                 \
                for (len k = 0; k < K; k++)                                    \
                    s += a[i * K + k] * b[j * K + k];                          \
                c[i * N + j] = s;                                              \
            }                                                                  \
        free(a);                                                               \
        free(b);                                                               \
    }

SMALL(mat8, int8_t, pb[k * N + j], pa[i])
SMALL(mat4, uint8_t, pb[(k * N + j) / 2] >> (k * N + j) % 2 * 4 & 15,
      pa[i / 2] >> i % 2 * 4 & 15)

/* Bits that are equal, for rows of K words in both matrices.  */
void matbit(const len *n, void *const *p)
{
    const uint64_t *restrict a = p[0], *restrict b = p[1];
    uint32_t *restrict c = p[2];
    const len M = n[0], K = n[1], N = n[2];

    PARALLEL(M * K * N)
    for (len i = 0; i < M; i++)
        for (len j = 0; j < N; j++) {
            uint32_t s = 0;
            for (len k = 0; k < K; k++)
                s += (uint32_t)__builtin_popcountll(
                    ~(a[i * K + k] ^ b[j * K + k]));
            c[i * N + j] = s;
        }
}

/* Products of matrices whose elements are single bits.  K divides by 64.  */
void mat1(const len *n, void *const *p)
{
    const uint64_t *restrict a = p[0], *restrict b = p[1];
    uint32_t *restrict c = p[2];
    const len M = n[0], K = n[1], N = n[2], W = K / 64;
    uint64_t *restrict t = calloc((size_t)(N * W), 8);

    PARALLEL(N * K)
    for (len j = 0; j < N; j++)
        for (len k = 0; k < K; k++) {
            len e = k * N + j;
            t[j * W + k / 64] |= (b[e / 64] >> e % 64 & 1) << k % 64;
        }

    PARALLEL(M * W * N)
    for (len i = 0; i < M; i++)
        for (len j = 0; j < N; j++) {
            uint32_t s = 0;
            for (len k = 0; k < W; k++)
                s += (uint32_t)__builtin_popcountll(a[i * W + k] &
                                                    t[j * W + k]);
            c[i * N + j] = s;
        }
    free(t);
}

/* y = A x, for an M x N matrix.  */
void gemv(const len *n, void *const *p)
{
    const float *restrict a = p[0], *restrict x = p[1];
    float *restrict y = p[2];
    const len M = n[0], N = n[1];

    PARALLEL(M * N)
    for (len i = 0; i < M; i++) {
        float s = 0;
        for (len j = 0; j < N; j++)
            s += a[i * N + j] * x[j];
        y[i] = s;
    }
}

void gemv_blas(const len *n, void *const *p)
{
    sgemv(ROWS, PLAIN, n[0], n[1], 1, p[0], n[1], p[1], 1, 0, p[2], 1);
}

/* y = A^T x.  */
void gemvt(const len *n, void *const *p)
{
    const float *restrict a = p[0], *restrict x = p[1];
    float *restrict y = p[2];
    const len M = n[0], N = n[1];

    memset(y, 0, (size_t)N * sizeof *y);

    PRAGMA(omp parallel for reduction(+ : y[:N]) if (M * N > 20000))
    for (len i = 0; i < M; i++)
        for (len j = 0; j < N; j++)
            y[j] += a[i * N + j] * x[i];
}

void gemvt_blas(const len *n, void *const *p)
{
    sgemv(ROWS, TURNED, n[0], n[1], 1, p[0], n[1], p[1], 1, 0, p[2], 1);
}

/* Vectors of N elements.  */

void dot(const len *n, void *const *p)
{
    const float *restrict x = p[0], *restrict y = p[1];
    float s = 0;

    SUM(n[0], s)
    for (len i = 0; i < n[0]; i++)
        s += x[i] * y[i];
    *(float *)p[2] = s;
}

void dot_blas(const len *n, void *const *p)
{
    *(float *)p[2] = sdot(n[0], p[0], 1, p[1], 1);
}

void sum(const len *n, void *const *p)
{
    const float *restrict x = p[0];
    float s = 0;

    SUM(n[0], s)
    for (len i = 0; i < n[0]; i++)
        s += x[i];
    *(float *)p[1] = s;
}

void sum_blas(const len *n, void *const *p)
{
    *(float *)p[1] = ssum(n[0], p[0], 1);
}

/* An elementwise computation of Z from X and Y.  */
#define EACH(name, value)                                                      \
    void name(const len *n, void *const *p)                                    \
    {                                                                          \
        const float *restrict x = p[0], *restrict y = p[1];                    \
        float *restrict z = p[2];                                              \
                                                                               \
        PARALLEL(n[0])                                                         \
        for (len i = 0; i < n[0]; i++)                                         \
            z[i] = value;                                                      \
    }

EACH(triad, x[i] + 3 * y[i])
EACH(chain, fmaxf(fabsf((x[i] + y[i]) * x[i] - y[i]), 0.5f) * 2)

/* An elementwise function.  */
#define MAP(name, value)                                                       \
    void name(const len *n, void *const *p)                                    \
    {                                                                          \
        const float *restrict x = p[0];                                        \
        float *restrict z = p[1];                                              \
                                                                               \
        PARALLEL(n[0] * 8)                                                     \
        for (len i = 0; i < n[0]; i++)                                         \
            z[i] = value;                                                      \
    }

MAP(vexp, expf(x[i]))
MAP(vtanh, tanhf(x[i]))
MAP(vlog, logf(fabsf(x[i]) + 1))
MAP(vsin, sinf(x[i]))

/* Rows of an M x N matrix.  */

static void softrow(const float *restrict x, float *restrict y, len n)
{
    float top = x[0], s = 0;

    for (len j = 0; j < n; j++)
        top = x[j] > top ? x[j] : top;
    for (len j = 0; j < n; j++) {
        y[j] = expf(x[j] - top);
        s += y[j];
    }
    for (len j = 0; j < n; j++)
        y[j] /= s;
}

void softmax(const len *n, void *const *p)
{
    const float *x = p[0];
    float *y = p[1];

    PARALLEL(n[0] * n[1] * 8)
    for (len i = 0; i < n[0]; i++)
        softrow(x + i * n[1], y + i * n[1], n[1]);
}

static void normrow(const float *restrict x, float *restrict y, len n)
{
    float mean = 0, var = 0;

    for (len j = 0; j < n; j++)
        mean += x[j];
    mean /= (float)n;
    for (len j = 0; j < n; j++)
        var += (x[j] - mean) * (x[j] - mean);

    float scale = 1 / sqrtf(var / (float)n + 1e-5f);

    for (len j = 0; j < n; j++)
        y[j] = (x[j] - mean) * scale;
}

void norm(const len *n, void *const *p)
{
    const float *x = p[0];
    float *y = p[1];

    PARALLEL(n[0] * n[1] * 4)
    for (len i = 0; i < n[0]; i++)
        normrow(x + i * n[1], y + i * n[1], n[1]);
}

/* Grids.  */

/* N[1] passes of a stencil with five points over an N x N grid.  */
void heat(const len *n, void *const *p)
{
    const len N = n[0];
    float *a = p[0], *b = malloc((size_t)(N * N) * sizeof *b), *old = b;

    memcpy(b, a, (size_t)(N * N) * sizeof *b);

    for (len t = 0; t < n[1]; t++) {
        const float *restrict x = a;
        float *restrict y = b;

        PARALLEL(N * N)
        for (len i = 1; i < N - 1; i++)
            for (len j = 1; j < N - 1; j++)
                y[i * N + j] = 0.5f * x[i * N + j] +
                               0.125f * (x[i * N + j - 1] + x[i * N + j + 1] +
                                         x[i * N - N + j] + x[i * N + N + j]);
        a = b;
        b = (float *)x;
    }

    if (n[1] % 2)
        memcpy(b, a, (size_t)(N * N) * sizeof *b);
    free(old);
}

/* N results from N + K - 1 elements and K weights.  */
void conv1(const len *n, void *const *p)
{
    const float *restrict x = p[0], *restrict w = p[1];
    float *restrict y = p[2];

    PARALLEL(n[0] * n[1])
    for (len b = 0; b < n[0]; b += 1024) {
        len end = b + 1024 < n[0] ? b + 1024 : n[0];

        for (len i = b; i < end; i++)
            y[i] = 0;
        for (len k = 0; k < n[1]; k++)
            for (len i = b; i < end; i++)
                y[i] += x[i + k] * w[k];
    }
}

/* N x N results with K x K weights.  */
void conv2(const len *n, void *const *p)
{
    const float *restrict x = p[0], *restrict w = p[1];
    float *restrict y = p[2];
    const len N = n[0], K = n[1], L = N + K - 1;

    PARALLEL(N * N * K * K)
    for (len i = 0; i < N; i++) {
        for (len j = 0; j < N; j++)
            y[i * N + j] = 0;
        for (len k = 0; k < K; k++)
            for (len l = 0; l < K; l++)
                for (len j = 0; j < N; j++)
                    y[i * N + j] += x[(i + k) * L + j + l] * w[k * K + l];
    }
}

/* The same with C channels of the image and D of the result, which are the last
   dimension.  The weights are K x K x C x D.  */
void convc(const len *n, void *const *p)
{
    const float *restrict x = p[0], *restrict w = p[1];
    float *restrict y = p[2];
    const len N = n[0], K = n[1], C = n[2], D = n[3], L = N + K - 1;

    PARALLEL2(N * N * K * K * C * D)
    for (len i = 0; i < N; i++)
        for (len j = 0; j < N; j++) {
            float *restrict r = y + (i * N + j) * D;

            for (len d = 0; d < D; d++)
                r[d] = 0;
            for (len k = 0; k < K; k++)
                for (len l = 0; l < K; l++)
                    for (len c = 0; c < C; c++)
                        for (len d = 0; d < D; d++)
                            r[d] += x[((i + k) * L + j + l) * C + c] *
                                    w[((k * K + l) * C + c) * D + d];
        }
}

/* Transpose an M x N matrix in squares.  */
#define TURN(name, type)                                                       \
    void name(const len *n, void *const *p)                                    \
    {                                                                          \
        const type *restrict x = p[0];                                         \
        type *restrict y = p[1];                                               \
        const len M = n[0], N = n[1], S = 16;                                  \
                                                                               \
        PARALLEL(M * N)                                                        \
        for (len jj = 0; jj < N; jj += S)                                      \
            for (len ii = 0; ii < M; ii += S)                                  \
                for (len j = jj; j < (jj + S < N ? jj + S : N); j++)           \
                    for (len i = ii; i < (ii + S < M ? ii + S : M); i++)       \
                        y[j * M + i] = x[i * N + j];                           \
    }

TURN(turn32, float)
TURN(turn8, uint8_t)

void turn32_blas(const len *n, void *const *p)
{
    somatcopy(ROWS, TURNED, n[0], n[1], 1, p[0], n[1], p[1], n[0]);
}

/* y[k][j][i] = x[i][j][k].  */
void turn3(const len *n, void *const *p)
{
    const float *restrict x = p[0];
    float *restrict y = p[1];
    const len A = n[0], B = n[1], C = n[2], S = 16;

    PARALLEL2(A * B * C)
    for (len kk = 0; kk < C; kk += S)
        for (len j = 0; j < B; j++)
            for (len ii = 0; ii < A; ii += S)
                for (len k = kk; k < (kk + S < C ? kk + S : C); k++)
                    for (len i = ii; i < (ii + S < A ? ii + S : A); i++)
                        y[(k * B + j) * A + i] = x[(i * B + j) * C + k];
}

void hist(const len *n, void *const *p)
{
    const uint8_t *restrict x = p[0];
    uint32_t *restrict c = p[1];

    memset(c, 0, 256 * sizeof *c);

    PRAGMA(omp parallel for reduction(+ : c[:256]) if (n[0] > 20000))
    for (len i = 0; i < n[0]; i++)
        c[x[i]]++;
}

/* Bits.  */

void popcnt(const len *n, void *const *p)
{
    const uint64_t *restrict x = p[0];
    uint64_t s = 0;

    SUM(n[0], s)
    for (len i = 0; i < n[0]; i++)
        s += (uint64_t)__builtin_popcountll(x[i]);
    *(uint64_t *)p[1] = s;
}

/* The distance of the row Y from each of M rows of N words.  */
void hamming(const len *n, void *const *p)
{
    const uint64_t *restrict x = p[0], *restrict y = p[1];
    uint32_t *restrict d = p[2];
    const len N = n[1];

    PARALLEL(n[0] * N)
    for (len i = 0; i < n[0]; i++) {
        uint32_t s = 0;
        for (len j = 0; j < N; j++)
            s += (uint32_t)__builtin_popcountll(x[i * N + j] ^ y[j]);
        d[i] = s;
    }
}

void bxor(const len *n, void *const *p)
{
    const uint64_t *restrict x = p[0], *restrict y = p[1];
    uint64_t *restrict z = p[2];

    PARALLEL(n[0])
    for (len i = 0; i < n[0]; i++)
        z[i] = x[i] ^ y[i];
}

/* Bit I of Z tells whether X[I] is below Y[I].  */
void mask(const len *n, void *const *p)
{
    const float *restrict x = p[0], *restrict y = p[1];
    uint8_t *restrict z = p[2];

    PARALLEL(n[0])
    for (len i = 0; i < n[0] / 8; i++) {
        unsigned b = 0;
        for (len j = 0; j < 8; j++)
            b |= (unsigned)(x[i * 8 + j] < y[i * 8 + j]) << j;
        z[i] = (uint8_t)b;
    }
}

/* Take X where the bit of M is 1, and Y elsewhere.  */
void choose(const len *n, void *const *p)
{
    const uint8_t *restrict m = p[0];
    const float *restrict x = p[1], *restrict y = p[2];
    float *restrict z = p[3];

    PARALLEL(n[0])
    for (len i = 0; i < n[0] / 8; i++)
        for (len j = 0; j < 8; j++)
            z[i * 8 + j] = m[i] >> j & 1 ? x[i * 8 + j] : y[i * 8 + j];
}

/* A block of a transformer.  */

/* The products of the block, by hand or by OpenBLAS.  */
static void multiply(int blas, len m, len k, len n, const float *a,
                     const float *b, float *c)
{
    const len size[] = {m, k, n};
    void *const p[] = {(void *)a, (void *)b, c};

    (blas ? mat32_blas : mat32)(size, p);
}

/* The arguments are x (T x D), the weights of the query, key and value
   (D x D each), those of the result (D x D), up (D x 4D), down (4D x D), and
   the output.  N is T, D and the number H of heads.  */
static void block(int blas, const len *n, void *const *p)
{
    const len T = n[0], D = n[1], H = n[2], E = D / H;
    const float *x = p[0];
    float *out = p[7];
    size_t row = (size_t)(T * D) * sizeof(float);
    float *in = malloc(row), *q = malloc(row), *k = malloc(row);
    float *v = malloc(row), *z = malloc(row), *mid = malloc(4 * row);

    norm((const len[]){T, D}, (void *const[]){(void *)x, in});
    multiply(blas, T, D, D, in, p[1], q);
    multiply(blas, T, D, D, in, p[2], k);
    multiply(blas, T, D, D, in, p[3], v);

    PARALLEL(T * T * D)
    for (len h = 0; h < H; h++) {
        float *s = malloc((size_t)(2 * T) * sizeof *s), *w = s + T;

        for (len i = 0; i < T; i++) {
            float *restrict r = z + i * D + h * E;

            for (len j = 0; j < T; j++) {
                float sum = 0;
                for (len e = 0; e < E; e++)
                    sum += q[i * D + h * E + e] * k[j * D + h * E + e];
                s[j] = sum / sqrtf((float)E);
            }
            softrow(s, w, T);
            for (len e = 0; e < E; e++)
                r[e] = 0;
            for (len j = 0; j < T; j++)
                for (len e = 0; e < E; e++)
                    r[e] += w[j] * v[j * D + h * E + e];
        }
        free(s);
    }

    multiply(blas, T, D, D, z, p[4], q);
    for (len i = 0; i < T * D; i++)
        q[i] += x[i];
    norm((const len[]){T, D}, (void *const[]){q, in});
    multiply(blas, T, D, 4 * D, in, p[5], mid);
    for (len i = 0; i < 4 * T * D; i++)
        mid[i] = fmaxf(mid[i], 0);
    multiply(blas, T, 4 * D, D, mid, p[6], out);
    for (len i = 0; i < T * D; i++)
        out[i] += q[i];

    free(in), free(q), free(k), free(v), free(z), free(mid);
}

void net(const len *n, void *const *p)
{
    block(0, n, p);
}

void net_blas(const len *n, void *const *p)
{
    block(1, n, p);
}
