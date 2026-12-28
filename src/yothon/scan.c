/* scan.c - Scans on a processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "sort.h"
#include <omp.h>
#include <stdbool.h>
#include <string.h>

/* How to combine numbers of a type.  */
struct kernel
{
    size_t width;

    /* Combine each element of a row with the one that is INNER before it.  */
    void (*row) (const void *in, void *out, size_t size, size_t inner);

    /* Combine what comes before a part with all of its elements.  */
    void (*join) (const void *before, void *part, size_t size);
};

typedef struct kernel kernel_t;

/* Integers wrap around, and NaN stays until the end.  */
#define add(a, b) ((a) + (b))
#define mul(a, b) ((a) * (b))
#define min(a, b) ((a) < (b) || (a) != (a) ? (a) : (b))
#define max(a, b) ((a) > (b) || (a) != (a) ? (a) : (b))

/* Define the functions of a kernel.  */
#define define(type, op)                                                       \
    static void type##op##row (const void *in, void *out, size_t size,         \
                               size_t inner)                                   \
    {                                                                          \
        const type *x = in;                                                    \
        type *y = out, last = *x;                                              \
                                                                               \
        memcpy (y, x, inner * sizeof *y);                                      \
                                                                               \
        for (size_t i = 1; i < size && inner == 1; i++)                        \
            y[i] = last = op (last, x[i]);                                     \
                                                                               \
        for (size_t i = inner; i < size && inner > 1; i += inner)              \
        {                                                                      \
            _Pragma ("omp simd") for (size_t j = i; j < i + inner; j++) y[j]   \
                = op (y[j - inner], x[j]);                                     \
        }                                                                      \
    }                                                                          \
                                                                               \
    static void type##op##join (const void *before, void *part, size_t size)   \
    {                                                                          \
        type *y = part, x = *(const type *)before;                             \
                                                                               \
        for (size_t i = 0; i < size; i++)                                      \
            y[i] = op (x, y[i]);                                               \
    }

/* Define those for all operations.  */
#define defineall(type)                                                        \
    define (type, add);                                                        \
    define (type, mul);                                                        \
    define (type, min);                                                        \
    define (type, max)

defineall (int32_t);
defineall (int64_t);
defineall (uint32_t);
defineall (uint64_t);
defineall (float);
defineall (double);

#define name(type, op) { sizeof (type), type##op##row, type##op##join }
#define nameall(type)                                                          \
    { name (type, add), name (type, mul), name (type, min), name (type, max) }

static const kernel_t kernels[][4]
    = { nameall (uint32_t), nameall (uint64_t), nameall (int32_t),
        nameall (int64_t),  nameall (float),    nameall (double) };

/* Scan one row of N elements.  Each thread scans a part, and then adds what
   comes before it.  */
static void
scanparts (const kernel_t *k, const char *in, char *out, size_t n, int threads)
{
    char last[256][8];

#pragma omp parallel num_threads(threads)
    {
        size_t part = omp_get_thread_num ();
        size_t count = omp_get_num_threads ();
        size_t begin = n * part / count, end = n * (part + 1) / count;
        char *own = out + begin * k->width;

        k->row (in + begin * k->width, own, end - begin, 1);
        memcpy (last[part], out + (end - 1) * k->width, k->width);

#pragma omp barrier
#pragma omp single
        for (size_t i = 1; i < count; i++)
            k->join (last[i - 1], last[i], 1);

        if (part)
            k->join (last[part - 1], own, end - begin);
    }
}

/* Combine each element along the second of the three axes DIMS with all before
   it.  TYPE has 32 or 64 bits, and OP is one of the first four.  */
void
scan (yo_type_t type, yo_binop_t op, const void *in, void *out,
      const int64_t dims[3], int threads)
{
    unsigned kind = type >> 24; /* Integers without a sign, with it, reals.  */
    const kernel_t *k = &kernels[2 * (kind - 1) + (yo_width (type) == 64)][op];
    size_t rows = dims[0], inner = dims[2];
    size_t size = dims[1] * inner, step = size * k->width;
    size_t most = rows * size / 32768;
    const char *from = in;
    char *to = out;

    /* The parts of a long row are read twice.  */
    bool iscut = inner == 1 && threads > 2 && most > 2 && rows < most
                 && rows < (size_t)threads;

    if ((size_t)threads > most)
        threads = most ? most : 1;

    if (threads > 256)
        threads = 256;

    if (iscut)
        for (size_t i = 0; i < rows; i++)
            scanparts (k, from + i * step, to + i * step, size, threads);
    else
    {
#pragma omp parallel for num_threads(threads) if (threads > 1)
        for (size_t i = 0; i < rows; i++)
            k->row (from + i * step, to + i * step, size, inner);
    }
}
