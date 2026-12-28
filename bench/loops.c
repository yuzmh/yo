/* loops.c - The loops that Yo is compared with.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   These are written as one would write them by hand, and both GCC and Clang
   translate them.  Each loop takes the sizes N and the memory P of the
   arguments, in the order of the kernel.  A name that ends in "blas" uses
   OpenBLAS, which is loaded if it is there.  */

#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Run a loop on all threads, if its WORK is worth it.  */
#define PRAGMA(x) _Pragma (#x)
#define PARALLEL(work)                                                         \
    PRAGMA (omp parallel for schedule (static) if ((work) > 20000))
#define PARALLEL2(work)                                                        \
    PRAGMA (omp parallel for collapse (2) schedule (static)                    \
            if ((work) > 20000))
#define SUM(work, s)                                                           \
    PRAGMA (omp parallel for simd reduction (+ : s)                            \
            if (parallel : (work) > 20000))

/* OpenBLAS with integers of 64 bits.  The numbers are those of cblas.h.  */
enum
{
    rows = 101,
    plain = 111,
    turned = 112
};

static void (*sgemm) (int, int, int, int64_t, int64_t, int64_t, float,
                      const float *, int64_t, const float *, int64_t, float,
                      float *, int64_t);

static void (*dgemm) (int, int, int, int64_t, int64_t, int64_t, double,
                      const double *, int64_t, const double *, int64_t, double,
                      double *, int64_t);

static void (*sgemv) (int, int, int64_t, int64_t, float, const float *, int64_t,
                      const float *, int64_t, float, float *, int64_t);

static float (*sdot) (int64_t, const float *, int64_t, const float *, int64_t);
static float (*ssum) (int64_t, const float *, int64_t);

static void (*somatcopy) (int, int, int64_t, int64_t, float, const float *,
                          int64_t, float *, int64_t);

/* Whether OpenBLAS was found.  */
bool hasblas;

/* Find the functions of OpenBLAS when this library is loaded.  */
__attribute__ ((constructor)) static void
loadblas (void)
{
    void *l = dlopen ("libopenblas_64.so.0", RTLD_NOW | RTLD_LOCAL);

    if (!l)
        return;

    sgemm = dlsym (l, "cblas_sgemm");
    dgemm = dlsym (l, "cblas_dgemm");
    sgemv = dlsym (l, "cblas_sgemv");
    sdot = dlsym (l, "cblas_sdot");
    ssum = dlsym (l, "cblas_ssum");
    somatcopy = dlsym (l, "cblas_somatcopy");
    hasblas = sgemm && dgemm && sgemv && sdot && ssum && somatcopy;
}

/* Matrix products.  N is M, K, N.  */

/* Define NAME, the product of two matrices of TYPE.  */
#define PRODUCT(name, type)                                                    \
    void name (const int64_t *n, void *const *p)                               \
    {                                                                          \
        const type *restrict a = p[0], *restrict b = p[1];                     \
        type *restrict c = p[2];                                               \
        const int64_t m = n[0], l = n[1], w = n[2];                            \
                                                                               \
        PARALLEL (m * l * w)                                                   \
        for (int64_t i = 0; i < m; i++)                                        \
        {                                                                      \
            for (int64_t j = 0; j < w; j++)                                    \
                c[i * w + j] = 0;                                              \
                                                                               \
            for (int64_t k = 0; k < l; k++)                                    \
            {                                                                  \
                for (int64_t j = 0; j < w; j++)                                \
                    c[i * w + j] += a[i * l + k] * b[k * w + j];               \
            }                                                                  \
        }                                                                      \
    }

PRODUCT (mat32, float)
PRODUCT (mat64, double)

/* The same as mat32 by OpenBLAS.  */
void
mat32blas (const int64_t *n, void *const *p)
{
    sgemm (rows, plain, plain, n[0], n[2], n[1], 1, p[0], n[1], p[1], n[2], 0,
           p[2], n[2]);
}

/* The same as mat64 by OpenBLAS.  */
void
mat64blas (const int64_t *n, void *const *p)
{
    dgemm (rows, plain, plain, n[0], n[2], n[1], 1, p[0], n[1], p[1], n[2], 0,
           p[2], n[2]);
}

/* A product where the second matrix is N x K.  */
void
matturned (const int64_t *n, void *const *p)
{
    const float *restrict a = p[0], *restrict b = p[1];
    float *restrict c = p[2];
    const int64_t m = n[0], l = n[1], w = n[2];

    PARALLEL (m * l * w)
    for (int64_t i = 0; i < m; i++)
    {
        for (int64_t j = 0; j < w; j++)
        {
            float s = 0;

            for (int64_t k = 0; k < l; k++)
                s += a[i * l + k] * b[j * l + k];

            c[i * w + j] = s;
        }
    }
}

/* The same by OpenBLAS.  */
void
matturnedblas (const int64_t *n, void *const *p)
{
    sgemm (rows, plain, turned, n[0], n[2], n[1], 1, p[0], n[1], p[1], n[1], 0,
           p[2], n[2]);
}

/* C = max (C + BIAS, 0), for the sizes of a product.  */
static void
relu (const int64_t *n, const float *restrict bias, float *restrict c)
{
    const int64_t m = n[0], w = n[2];

    PARALLEL (m * w)
    for (int64_t i = 0; i < m; i++)
    {
        for (int64_t j = 0; j < w; j++)
            c[i * w + j] = fmaxf (c[i * w + j] + bias[j], 0);
    }
}

/* max (a b + bias, 0), where P is a, b, bias and the result.  */
void
matrelu (const int64_t *n, void *const *p)
{
    void *const product[] = { p[0], p[1], p[3] };

    mat32 (n, product);
    relu (n, p[2], p[3]);
}

/* The same with OpenBLAS.  */
void
matrelublas (const int64_t *n, void *const *p)
{
    void *const product[] = { p[0], p[1], p[3] };

    mat32blas (n, product);
    relu (n, p[2], p[3]);
}

/* Many small products: N is the number of them, and then M, K, N.  */
void
matmany (const int64_t *n, void *const *p)
{
    const float *restrict a = p[0], *restrict b = p[1];
    float *restrict c = p[2];
    const int64_t m = n[1], l = n[2], w = n[3];

    PARALLEL (n[0] * m * l * w)
    for (int64_t t = 0; t < n[0]; t++)
    {
        const float *restrict x = a + t * m * l, *restrict y = b + t * l * w;
        float *restrict z = c + t * m * w;

        for (int64_t i = 0; i < m; i++)
        {
            for (int64_t j = 0; j < w; j++)
                z[i * w + j] = 0;

            for (int64_t k = 0; k < l; k++)
            {
                for (int64_t j = 0; j < w; j++)
                    z[i * w + j] += x[i * l + k] * y[k * w + j];
            }
        }
    }
}

/* Define NAME, a product of small integers of TYPE, which GETA and GETB read
   from the bytes PA and PB.  The columns of the second matrix are put next to
   each other first, so that compilers find the fast instructions for sums of
   products.  */
#define SMALL(name, type, getb, geta)                                          \
    void name (const int64_t *n, void *const *p)                               \
    {                                                                          \
        const uint8_t *restrict pa = p[0], *restrict pb = p[1];                \
        int32_t *restrict c = p[2];                                            \
        const int64_t m = n[0], l = n[1], w = n[2];                            \
        type *restrict a = calloc (m * l, sizeof *a);                          \
        type *restrict b = calloc (w * l, sizeof *b);                          \
                                                                               \
        PARALLEL (m * l)                                                       \
        for (int64_t i = 0; i < m * l; i++)                                    \
            a[i] = geta;                                                       \
                                                                               \
        PARALLEL (w * l)                                                       \
        for (int64_t j = 0; j < w; j++)                                        \
        {                                                                      \
            for (int64_t k = 0; k < l; k++)                                    \
                b[j * l + k] = getb;                                           \
        }                                                                      \
                                                                               \
        PARALLEL (m * l * w)                                                   \
        for (int64_t i = 0; i < m; i++)                                        \
        {                                                                      \
            for (int64_t j = 0; j < w; j++)                                    \
            {                                                                  \
                int32_t s = 0;                                                 \
                                                                               \
                for (int64_t k = 0; k < l; k++)                                \
                    s += a[i * l + k] * b[j * l + k];                          \
                                                                               \
                c[i * w + j] = s;                                              \
            }                                                                  \
        }                                                                      \
                                                                               \
        free (a);                                                              \
        free (b);                                                              \
    }

SMALL (mat8, int8_t, pb[k * w + j], pa[i])
SMALL (mat4, uint8_t, pb[(k * w + j) / 2] >> (k * w + j) % 2 * 4 & 15,
       pa[i / 2] >> i % 2 * 4 & 15)

/* Bits that are equal, for rows of K words in both matrices.  */
void
matbits (const int64_t *n, void *const *p)
{
    const uint64_t *restrict a = p[0], *restrict b = p[1];
    uint32_t *restrict c = p[2];
    const int64_t m = n[0], l = n[1], w = n[2];

    PARALLEL (m * l * w)
    for (int64_t i = 0; i < m; i++)
    {
        for (int64_t j = 0; j < w; j++)
        {
            uint32_t s = 0;

            for (int64_t k = 0; k < l; k++)
                s += __builtin_popcountll (~(a[i * l + k] ^ b[j * l + k]));

            c[i * w + j] = s;
        }
    }
}

/* Products of matrices whose elements are single bits.  K divides by 64.  */
void
mat1 (const int64_t *n, void *const *p)
{
    const uint64_t *restrict a = p[0], *restrict b = p[1];
    uint32_t *restrict c = p[2];
    const int64_t m = n[0], l = n[1], w = n[2], q = l / 64;
    uint64_t *restrict t = calloc (w * q, sizeof *t);

    PARALLEL (w * l)
    for (int64_t j = 0; j < w; j++)
    {
        for (int64_t k = 0; k < l; k++)
        {
            int64_t e = k * w + j;

            t[j * q + k / 64] |= (b[e / 64] >> e % 64 & 1) << k % 64;
        }
    }

    PARALLEL (m * q * w)
    for (int64_t i = 0; i < m; i++)
    {
        for (int64_t j = 0; j < w; j++)
        {
            uint32_t s = 0;

            for (int64_t k = 0; k < q; k++)
                s += __builtin_popcountll (a[i * q + k] & t[j * q + k]);

            c[i * w + j] = s;
        }
    }

    free (t);
}

/* y = A x, for an M x N matrix.  */
void
gemv (const int64_t *n, void *const *p)
{
    const float *restrict a = p[0], *restrict x = p[1];
    float *restrict y = p[2];
    const int64_t m = n[0], w = n[1];

    PARALLEL (m * w)
    for (int64_t i = 0; i < m; i++)
    {
        float s = 0;

        for (int64_t j = 0; j < w; j++)
            s += a[i * w + j] * x[j];

        y[i] = s;
    }
}

/* The same by OpenBLAS.  */
void
gemvblas (const int64_t *n, void *const *p)
{
    sgemv (rows, plain, n[0], n[1], 1, p[0], n[1], p[1], 1, 0, p[2], 1);
}

/* y = A^T x.  */
void
gemvturned (const int64_t *n, void *const *p)
{
    const float *restrict a = p[0], *restrict x = p[1];
    float *restrict y = p[2];
    const int64_t m = n[0], w = n[1];

    memset (y, 0, w * sizeof *y);

    PRAGMA (omp parallel for reduction (+ : y[:w]) if (m * w > 20000))
    for (int64_t i = 0; i < m; i++)
    {
        for (int64_t j = 0; j < w; j++)
            y[j] += a[i * w + j] * x[i];
    }
}

/* The same by OpenBLAS.  */
void
gemvturnedblas (const int64_t *n, void *const *p)
{
    sgemv (rows, turned, n[0], n[1], 1, p[0], n[1], p[1], 1, 0, p[2], 1);
}

/* Vectors of N elements.  */

/* The product of two vectors.  */
void
dot (const int64_t *n, void *const *p)
{
    const float *restrict x = p[0], *restrict y = p[1];
    float *restrict out = p[2];
    float s = 0;

    SUM (n[0], s)
    for (int64_t i = 0; i < n[0]; i++)
        s += x[i] * y[i];

    *out = s;
}

/* The same by OpenBLAS.  */
void
dotblas (const int64_t *n, void *const *p)
{
    float *out = p[2];

    *out = sdot (n[0], p[0], 1, p[1], 1);
}

/* The sum of a vector.  */
void
sum (const int64_t *n, void *const *p)
{
    const float *restrict x = p[0];
    float *restrict out = p[1];
    float s = 0;

    SUM (n[0], s)
    for (int64_t i = 0; i < n[0]; i++)
        s += x[i];

    *out = s;
}

/* The same by OpenBLAS.  */
void
sumblas (const int64_t *n, void *const *p)
{
    float *out = p[1];

    *out = ssum (n[0], p[0], 1);
}

/* Define NAME, which computes VALUE for each element of Z from X and Y.  */
#define EACH(name, value)                                                      \
    void name (const int64_t *n, void *const *p)                               \
    {                                                                          \
        const float *restrict x = p[0], *restrict y = p[1];                    \
        float *restrict z = p[2];                                              \
                                                                               \
        PARALLEL (n[0])                                                        \
        for (int64_t i = 0; i < n[0]; i++)                                     \
            z[i] = value;                                                      \
    }

EACH (triad, x[i] + 3 * y[i])
EACH (chain, fmaxf (fabsf ((x[i] + y[i]) * x[i] - y[i]), 0.5f) * 2)

/* Define NAME, which computes VALUE for each element of Z from X.  */
#define MAP(name, value)                                                       \
    void name (const int64_t *n, void *const *p)                               \
    {                                                                          \
        const float *restrict x = p[0];                                        \
        float *restrict z = p[1];                                              \
                                                                               \
        PARALLEL (n[0] * 8)                                                    \
        for (int64_t i = 0; i < n[0]; i++)                                     \
            z[i] = value;                                                      \
    }

MAP (mapexp, expf (x[i]))
MAP (maptanh, tanhf (x[i]))
MAP (maplog, logf (fabsf (x[i]) + 1))
MAP (mapsin, sinf (x[i]))

/* Rows of an M x N matrix.  */

/* Y = the softmax of the N numbers X.  */
static void
softrow (const float *restrict x, float *restrict y, int64_t n)
{
    float top = x[0], s = 0;

    for (int64_t j = 0; j < n; j++)
        top = x[j] > top ? x[j] : top;

    for (int64_t j = 0; j < n; j++)
    {
        y[j] = expf (x[j] - top);
        s += y[j];
    }

    for (int64_t j = 0; j < n; j++)
        y[j] /= s;
}

/* The softmax of each row.  */
void
softmax (const int64_t *n, void *const *p)
{
    const float *x = p[0];
    float *y = p[1];

    PARALLEL (n[0] * n[1] * 8)
    for (int64_t i = 0; i < n[0]; i++)
        softrow (x + i * n[1], y + i * n[1], n[1]);
}

/* Y = the N numbers X less their mean, divided by their deviation.  */
static void
normrow (const float *restrict x, float *restrict y, int64_t n)
{
    float mean = 0, var = 0;

    for (int64_t j = 0; j < n; j++)
        mean += x[j];

    mean /= n;

    for (int64_t j = 0; j < n; j++)
        var += (x[j] - mean) * (x[j] - mean);

    float scale = 1 / sqrtf (var / n + 1e-5f);

    for (int64_t j = 0; j < n; j++)
        y[j] = (x[j] - mean) * scale;
}

/* Normalize each row.  */
void
norm (const int64_t *n, void *const *p)
{
    const float *x = p[0];
    float *y = p[1];

    PARALLEL (n[0] * n[1] * 4)
    for (int64_t i = 0; i < n[0]; i++)
        normrow (x + i * n[1], y + i * n[1], n[1]);
}

/* Grids.  */

/* N[1] passes of a stencil with five points over an N[0] x N[0] grid.  */
void
heat (const int64_t *n, void *const *p)
{
    const int64_t w = n[0];
    float *grid = p[0], *next = malloc (w * w * sizeof *next), *copy = next;

    memcpy (next, grid, w * w * sizeof *next);

    for (int64_t t = 0; t < n[1]; t++)
    {
        const float *restrict x = grid;
        float *restrict y = next;

        PARALLEL (w * w)
        for (int64_t i = 1; i < w - 1; i++)
        {
            for (int64_t j = 1; j < w - 1; j++)
                y[i * w + j] = 0.5f * x[i * w + j]
                               + 0.125f
                                     * (x[i * w + j - 1] + x[i * w + j + 1]
                                        + x[i * w - w + j] + x[i * w + w + j]);
        }

        float *old = grid;

        grid = next;
        next = old;
    }

    if (n[1] % 2)
        memcpy (next, grid, w * w * sizeof *next);

    free (copy);
}

/* N results from N + K - 1 elements and K weights.  */
void
conv1d (const int64_t *n, void *const *p)
{
    const float *restrict x = p[0], *restrict w = p[1];
    float *restrict y = p[2];

    PARALLEL (n[0] * n[1])
    for (int64_t b = 0; b < n[0]; b += 1024)
    {
        int64_t end = b + 1024 < n[0] ? b + 1024 : n[0];

        for (int64_t i = b; i < end; i++)
            y[i] = 0;

        for (int64_t k = 0; k < n[1]; k++)
        {
            for (int64_t i = b; i < end; i++)
                y[i] += x[i + k] * w[k];
        }
    }
}

/* N x N results with K x K weights.  */
void
conv2d (const int64_t *n, void *const *p)
{
    const float *restrict x = p[0], *restrict w = p[1];
    float *restrict y = p[2];
    const int64_t s = n[0], k = n[1], width = s + k - 1;

    PARALLEL (s * s * k * k)
    for (int64_t i = 0; i < s; i++)
    {
        for (int64_t j = 0; j < s; j++)
            y[i * s + j] = 0;

        for (int64_t u = 0; u < k; u++)
        {
            for (int64_t v = 0; v < k; v++)
            {
                for (int64_t j = 0; j < s; j++)
                    y[i * s + j] += x[(i + u) * width + j + v] * w[u * k + v];
            }
        }
    }
}

/* The same with C channels of the image and D of the result, which are the
   last dimension.  The weights are K x K x C x D.  */
void
convchannels (const int64_t *n, void *const *p)
{
    const float *restrict x = p[0], *restrict w = p[1];
    float *restrict y = p[2];
    const int64_t s = n[0], k = n[1], c = n[2], d = n[3], width = s + k - 1;

    PARALLEL2 (s * s * k * k * c * d)
    for (int64_t i = 0; i < s; i++)
    {
        for (int64_t j = 0; j < s; j++)
        {
            float *restrict r = y + (i * s + j) * d;

            for (int64_t f = 0; f < d; f++)
                r[f] = 0;

            for (int64_t u = 0; u < k; u++)
                for (int64_t v = 0; v < k; v++)
                    for (int64_t e = 0; e < c; e++)
                        for (int64_t f = 0; f < d; f++)
                            r[f] += x[((i + u) * width + j + v) * c + e]
                                    * w[((u * k + v) * c + e) * d + f];
        }
    }
}

/* Define NAME, the transposition of an M x N matrix of TYPE in squares.  */
#define TURN(name, type)                                                       \
    void name (const int64_t *n, void *const *p)                               \
    {                                                                          \
        const type *restrict x = p[0];                                         \
        type *restrict y = p[1];                                               \
        const int64_t m = n[0], w = n[1], s = 16;                              \
                                                                               \
        PARALLEL (m * w)                                                       \
        for (int64_t q = 0; q < w; q += s)                                     \
            for (int64_t r = 0; r < m; r += s)                                 \
                for (int64_t j = q; j < (q + s < w ? q + s : w); j++)          \
                    for (int64_t i = r; i < (r + s < m ? r + s : m); i++)      \
                        y[j * m + i] = x[i * w + j];                           \
    }

TURN (turn32, float)
TURN (turn8, uint8_t)

/* The same as turn32 by OpenBLAS.  */
void
turn32blas (const int64_t *n, void *const *p)
{
    somatcopy (rows, turned, n[0], n[1], 1, p[0], n[1], p[1], n[0]);
}

/* y[k][j][i] = x[i][j][k].  */
void
turn3 (const int64_t *n, void *const *p)
{
    const float *restrict x = p[0];
    float *restrict y = p[1];
    const int64_t a = n[0], b = n[1], c = n[2], s = 16;

    PARALLEL2 (a * b * c)
    for (int64_t q = 0; q < c; q += s)
    {
        for (int64_t j = 0; j < b; j++)
        {
            for (int64_t r = 0; r < a; r += s)
            {
                for (int64_t k = q; k < (q + s < c ? q + s : c); k++)
                {
                    for (int64_t i = r; i < (r + s < a ? r + s : a); i++)
                        y[(k * b + j) * a + i] = x[(i * b + j) * c + k];
                }
            }
        }
    }
}

/* The counts of N bytes.  */
void
hist (const int64_t *n, void *const *p)
{
    const uint8_t *restrict x = p[0];
    uint32_t *restrict c = p[1];

    memset (c, 0, 256 * sizeof *c);

    PRAGMA (omp parallel for reduction (+ : c[:256]) if (n[0] > 20000))
    for (int64_t i = 0; i < n[0]; i++)
        c[x[i]]++;
}

/* Bits.  */

/* The number of bits in N words.  */
void
popcnt (const int64_t *n, void *const *p)
{
    const uint64_t *restrict x = p[0];
    uint64_t *restrict out = p[1];
    uint64_t s = 0;

    SUM (n[0], s)
    for (int64_t i = 0; i < n[0]; i++)
        s += __builtin_popcountll (x[i]);

    *out = s;
}

/* The distance of the row Y from each of M rows of N words.  */
void
hamming (const int64_t *n, void *const *p)
{
    const uint64_t *restrict x = p[0], *restrict y = p[1];
    uint32_t *restrict d = p[2];
    const int64_t w = n[1];

    PARALLEL (n[0] * w)
    for (int64_t i = 0; i < n[0]; i++)
    {
        uint32_t s = 0;

        for (int64_t j = 0; j < w; j++)
            s += __builtin_popcountll (x[i * w + j] ^ y[j]);

        d[i] = s;
    }
}

/* The exclusive or of N words.  */
void
bitxor (const int64_t *n, void *const *p)
{
    const uint64_t *restrict x = p[0], *restrict y = p[1];
    uint64_t *restrict z = p[2];

    PARALLEL (n[0])
    for (int64_t i = 0; i < n[0]; i++)
        z[i] = x[i] ^ y[i];
}

/* Bit I of Z tells whether X[I] is below Y[I].  */
void
mask (const int64_t *n, void *const *p)
{
    const float *restrict x = p[0], *restrict y = p[1];
    uint8_t *restrict z = p[2];

    PARALLEL (n[0])
    for (int64_t i = 0; i < n[0] / 8; i++)
    {
        unsigned b = 0;

        for (int64_t j = 0; j < 8; j++)
            b |= (unsigned)(x[i * 8 + j] < y[i * 8 + j]) << j;

        z[i] = b;
    }
}

/* Take X where the bit of M is 1, and Y elsewhere.  */
void
choose (const int64_t *n, void *const *p)
{
    const uint8_t *restrict m = p[0];
    const float *restrict x = p[1], *restrict y = p[2];
    float *restrict z = p[3];

    PARALLEL (n[0])
    for (int64_t i = 0; i < n[0] / 8; i++)
    {
        for (int64_t j = 0; j < 8; j++)
            z[i * 8 + j] = m[i] >> j & 1 ? x[i * 8 + j] : y[i * 8 + j];
    }
}

/* A block of a transformer.  */

/* C = A B for an M x K and a K x N matrix, by hand or by OpenBLAS.  */
static void
multiply (bool useblas, int64_t m, int64_t k, int64_t n, float *a, float *b,
          float *c)
{
    const int64_t size[] = { m, k, n };

    void *const p[] = { a, b, c };

    (useblas ? mat32blas : mat32) (size, p);
}

/* The arguments P are x (T x D), the weights of the query, key and value (D
   x D each), those of the result (D x D), up (D x 4D), down (4D x D), and
   the output.  N is T, D and the number H of heads.  */
static void
block (bool useblas, const int64_t *n, void *const *p)
{
    const int64_t t = n[0], d = n[1], h = n[2], e = d / h;
    const int64_t shape[] = { t, d };
    float *x = p[0], *out = p[7];
    size_t row = t * d * sizeof (float);
    float *in = malloc (row), *q = malloc (row), *k = malloc (row);
    float *v = malloc (row), *z = malloc (row), *mid = malloc (4 * row);

    void *const first[] = { x, in }, *const second[] = { q, in };

    norm (shape, first);
    multiply (useblas, t, d, d, in, p[1], q);
    multiply (useblas, t, d, d, in, p[2], k);
    multiply (useblas, t, d, d, in, p[3], v);

    PARALLEL (t * t * d)
    for (int64_t head = 0; head < h; head++)
    {
        float *s = malloc (2 * t * sizeof *s), *w = s + t;

        for (int64_t i = 0; i < t; i++)
        {
            float *restrict r = z + i * d + head * e;

            for (int64_t j = 0; j < t; j++)
            {
                float total = 0;

                for (int64_t u = 0; u < e; u++)
                    total += q[i * d + head * e + u] * k[j * d + head * e + u];

                s[j] = total / sqrtf (e);
            }

            softrow (s, w, t);

            for (int64_t u = 0; u < e; u++)
                r[u] = 0;

            for (int64_t j = 0; j < t; j++)
            {
                for (int64_t u = 0; u < e; u++)
                    r[u] += w[j] * v[j * d + head * e + u];
            }
        }

        free (s);
    }

    multiply (useblas, t, d, d, z, p[4], q);

    for (int64_t i = 0; i < t * d; i++)
        q[i] += x[i];

    norm (shape, second);
    multiply (useblas, t, d, 4 * d, in, p[5], mid);

    for (int64_t i = 0; i < 4 * t * d; i++)
        mid[i] = fmaxf (mid[i], 0);

    multiply (useblas, t, 4 * d, d, mid, p[6], out);

    for (int64_t i = 0; i < t * d; i++)
        out[i] += q[i];

    free (in);
    free (q);
    free (k);
    free (v);
    free (z);
    free (mid);
}

/* The block with the loops above.  */
void
net (const int64_t *n, void *const *p)
{
    block (false, n, p);
}

/* The block with the products of OpenBLAS.  */
void
netblas (const int64_t *n, void *const *p)
{
    block (true, n, p);
}
