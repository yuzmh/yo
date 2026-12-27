/* Definitions, kernels, and what they are made of.
   SPDX-License-Identifier: MIT

   A definition computes a value from its arguments, and has no effects.  A
   kernel stores into its arguments.  Kernels and definitions call definitions,
   and only kernels are launched.

   The first call, compilation or launch of a definition closes it: nothing can
   be added after that.  */

#ifndef YO_DEF_H
#define YO_DEF_H

#include "yo-type.h"

YO_BEGIN

/* Begin a new definition in C.  */
YO_API yo_def *yo_newdef(yo_ctx *c);

/* Begin a new kernel in C.  */
YO_API yo_kern *yo_newkern(yo_ctx *c);

/* Add an argument to D, after those that it has already.  The arguments of a
   kernel are memory, and those of a definition are values.  */
YO_API yo_ten *yo_arg(yo_def *d, yo_dtype t, int rank, const int64_t *shape);

/* Add memory to the kernel K that lives for one launch, outside of all loops.
   Its elements have no certain value before the first store.  */
YO_API yo_ten *yo_var(yo_kern *k, yo_dtype t, int rank, const int64_t *shape);

/* Add the tensor with the elements DATA to D, in the order of rows.  The data
   is copied, and has the layout of a buffer.  */
YO_API yo_ten *yo_const(yo_def *d, yo_dtype t, int rank, const int64_t *shape,
                        const void *data);

/* Return a new axis of D, which stands for all indices from 0 to N - 1.  A
   value that depends on axes is computed for each of their indices, in any
   order and in parallel.  */
YO_API yo_ten *yo_axis(yo_def *d, int64_t n);

/* Begin a loop of K that runs N times, one iteration after another.  Return
   the number of the iteration, starting with 0.  */
YO_API yo_ten *yo_for(yo_kern *k, int64_t n);

/* End the innermost loop of K.  */
YO_API void yo_end(yo_kern *k);

/* Make V the result of the definition D.  */
YO_API void yo_ret(yo_def *d, yo_ten *v);

/* Return the result of D for the N arguments ARGS, of which there is at least
   one.  A call costs nothing: the compiler optimizes the caller and D
   together.  */
YO_API yo_ten *yo_calln(yo_def *d, int n, yo_ten *const *args);

/* yo_call (d, a, b, ...) is yo_calln with the arguments as a list.  */
#define yo_call(d, ...) yo_calln(d, YO_TENS(__VA_ARGS__))

/* A list of values, as the two arguments "number, values".  */
#define YO_TENS(...)                                                           \
    (int)(sizeof((yo_ten *const[]){__VA_ARGS__}) / sizeof(yo_ten *)),          \
        (yo_ten *const[]){__VA_ARGS__}

YO_END

#endif /* YO_DEF_H */
