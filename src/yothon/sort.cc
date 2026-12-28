/* sort.cc - Sorting on a processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The numbers become integers without a sign that have the same order.  The
   highest bits that differ tell to which part of the result a number belongs.
   The threads move all of them to their parts, and sort one part after another
   with vectors.  */

#include "sort.h"
#include <algorithm>
#include <bit>
#include <hwy/contrib/sort/vqsort.h>
#include <omp.h>
#include <stdlib.h>
#include <type_traits>

using hwy::uint128_t;

/* Rows below this length are a single part, which fits into a cache.  */
constexpr size_t partsize = 1 << 14;

/* How the bits of a number become an integer.  NaN comes last.  There are no
   branches, as nobody can foresee the signs.  */
template <typename T> struct order
{
    /* All bits for floats, which change if these are negative, and the sign of
       numbers that have one, which always changes.  */
    T real, sign;
};

/* Return all bits if the highest one of X is set.  */
template <typename T>
static T
spread (T x)
{
    return T (std::make_signed_t<T> (x) >> (8 * sizeof x - 1));
}

/* Return the integer for the bits X of a number.  */
template <typename T>
static T
encode (order<T> by, T x)
{
    return x ^ ((spread (x) & by.real) | by.sign);
}

/* Return the bits of the number for the integer X.  */
template <typename T>
static T
decode (order<T> by, T x)
{
    return x ^ ((spread (T (~x)) & by.real) | by.sign);
}

/* Return the bits of a key without the lower half of the longest ones, which
   is a position.  */
static uint64_t
upper (uint64_t x)
{
    return x;
}

/* The same for the longest keys.  */
static uint64_t
upper (uint128_t x)
{
    return x.hi;
}

/* Returns keys that are in memory.  Unlike a lambda, this has one type, with
   which sortparts can call itself.  */
template <typename K> struct reader
{
    const K *keys;

    K
    operator() (size_t i) const
    {
        return keys[i];
    }
};

/* Sort the COUNT keys that GET returns for their positions into OUT, with
   THREADS threads.  Return -1 without memory.  */
template <typename K, typename F>
static int
sortparts (K *out, size_t count, int threads, F get)
{
    constexpr int binbits = 12, nbins = 1 << binbits;
    uint64_t least = UINT64_MAX, most = 0;

#pragma omp parallel for simd num_threads(threads) reduction(min : least)      \
    reduction(max : most)
    for (size_t i = 0; i < count; i++)
    {
        least = std::min (least, upper (get (i)));
        most = std::max (most, upper (get (i)));
    }

    int shift = std::max (0, int (std::bit_width (most - least)) - binbits);

    /* The number of keys of each thread in each bin, and then the place of the
       next one.  */
    using bins = size_t[nbins];
    bins *next = static_cast<bins *> (calloc (size_t (threads), sizeof (bins)));
    size_t parts[2 * nbins + 1], nparts = 1;

    if (!next)
        return -1;

    parts[0] = 0;

#pragma omp parallel num_threads(threads)
    {
        size_t *places = next[omp_get_thread_num ()];

#pragma omp for schedule(static)
        for (size_t i = 0; i < count; i++)
            places[(upper (get (i)) - least) >> shift]++;

#pragma omp single
        for (size_t bin = 0, at = 0; bin < nbins; bin++)
        {
            size_t begin = at;

            for (int i = 0; i < threads; i++)
            {
                size_t own = next[i][bin];

                next[i][bin] = at;
                at += own;
            }

            /* A large bin is a part of its own.  The numbers in it differ less
               than all of them, so cutting it again comes to an end.  */
            if (at - begin >= partsize)
                parts[nparts++] = begin;

            if (at >= parts[nparts - 1] + partsize || bin + 1 == nbins)
                parts[nparts++] = at;
        }

#pragma omp for schedule(static)
        for (size_t i = 0; i < count; i++)
        {
            K x = get (i);

            out[places[(upper (x) - least) >> shift]++] = x;
        }
    }

    free (next);

    /* Each bin has equal keys, which are still in their order.  */
    if (!shift)
        return 0;

    /* A few very different numbers may leave all others together.  This part is
       cut again.  */
    size_t large = threads > 1 ? count / 2 : count;

#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (size_t i = 1; i < nparts; i++)
        if (parts[i] - parts[i - 1] <= large)
            hwy::VQSort (out + parts[i - 1], parts[i] - parts[i - 1],
                         hwy::SortAscending ());

    for (size_t i = 1; i < nparts; i++)
    {
        size_t size = parts[i] - parts[i - 1];
        K *part = out + parts[i - 1];

        if (size <= large)
            continue;

        K *copy = static_cast<K *> (malloc (size * sizeof *copy));

        if (!copy)
            return -1;

        std::copy_n (part, size, copy);
        int failed = sortparts (part, size, threads, reader<K>{ copy });

        free (copy);

        return failed;
    }

    return 0;
}

/* Return the key for the number X at the position I.  */
template <typename K, typename T>
static K
makekey (T x, size_t i)
{
    if constexpr (sizeof (K) == sizeof (T))
        return x;
    else if constexpr (sizeof (K) == sizeof (uint128_t))
        return { .lo = i, .hi = x };
    else
        return K (x) << 32 | i;
}

/* Sort rows of numbers with the bits T as the keys K.  If these are not the
   results, they have positions.  */
template <typename T, typename K, typename R>
static int
sortrows (const void *from, void *to, size_t rows, size_t count, order<T> by,
          int threads)
{
    const T *in = static_cast<const T *> (from);
    R *out = static_cast<R *> (to);
    size_t total = rows * count;
    K *keys;
    int failed = 0;

    threads = int (std::clamp<size_t> (total / 8192, 1, size_t (threads)));

    if constexpr (std::is_same_v<K, R>)
        keys = out;
    else
        keys = static_cast<K *> (malloc (total * sizeof *keys));

    if (!keys)
        return -1;

    auto finish = [=] (size_t i)
    {
        if constexpr (std::is_same_v<K, R>)
            out[i] = decode (by, keys[i]);
        else if constexpr (sizeof (K) == sizeof (uint128_t))
            out[i] = R (keys[i].lo);
        else
            out[i] = R (keys[i]);
    };

    if (rows < size_t (threads) && count >= 2 * partsize)
    {
        for (size_t i = 0; i < total && !failed; i += count)
            failed = sortparts (
                keys + i, count, threads, [=] (size_t j)
                { return makekey<K> (encode (by, in[i + j]), j); });

#pragma omp parallel for simd num_threads(threads)
        for (size_t i = 0; i < total; i++)
            finish (i);
    }
    else
    {
#pragma omp parallel for num_threads(threads) if (threads > 1)
        for (size_t row = 0; row < rows; row++)
        {
            size_t begin = row * count;

            for (size_t i = 0; i < count; i++)
                keys[begin + i] = makekey<K> (encode (by, in[begin + i]), i);

            hwy::VQSort (keys + begin, count, hwy::SortAscending ());

            for (size_t i = begin; i < begin + count; i++)
                finish (i);
        }
    }

    if constexpr (!std::is_same_v<K, R>)
        free (keys);

    return failed;
}

/* Sort numbers with the bits T, or find the positions with the keys K.  */
template <typename T, typename K>
static int
sorttype (yo_type_t type, const void *in, void *out, size_t rows, size_t count,
          int wantplaces, int threads)
{
    unsigned kind = type >> 24;
    order<T> by = { T (kind > 2 ? -1 : 0),
                    T (kind > 1 ? T (1) << (8 * sizeof (T) - 1) : 0) };

    return wantplaces
               ? sortrows<T, K, int32_t> (in, out, rows, count, by, threads)
               : sortrows<T, T, T> (in, out, rows, count, by, threads);
}

/* Sort ROWS rows of COUNT numbers with 16, 32 or 64 bits.  With WANTPLACES, OUT
   gets the positions as I32 that sort them.  Return -1 without memory.  */
int
sort (yo_type_t type, const void *in, void *out, size_t rows, size_t count,
      int wantplaces, int threads)
{
    auto *run = yo_width (type) == 16   ? sorttype<uint16_t, uint64_t>
                : yo_width (type) == 32 ? sorttype<uint32_t, uint64_t>
                                        : sorttype<uint64_t, uint128_t>;

    return run (type, in, out, rows, count, wantplaces, threads);
}
