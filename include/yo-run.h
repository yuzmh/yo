/* Compilation and launches.
   SPDX-License-Identifier: MIT  */

#ifndef YO_RUN_H
#define YO_RUN_H

#include "yo-type.h"

YO_BEGIN

/* Compile K, or find it in the caches in memory and on disk.  Return 0, or -1
   if K has a mistake or the device cannot run it.  */
YO_API int yo_compile(yo_kern *k);

/* Run K with the N buffers ARGS, one for each argument.  Return 0, or -1 on
   errors.

   The first launch compiles K if yo_compile did not.  Launches of a context
   take effect in their order.  A GPU may still run when this returns, while a
   CPU has finished.

   A buffer that K stores into must not be passed for another argument.  */
YO_API int yo_launchn(yo_kern *k, int n, yo_buf *const *args);

/* yo_launch (k, x, y, ...) is yo_launchn with the buffers as a list.  */
#define yo_launch(k, ...) yo_launchn(k, YO_BUFS(__VA_ARGS__))

/* Wait until all launches of C have finished.  Return 0, or -1 if one of them
   failed.  */
YO_API int yo_wait(yo_ctx *c);

/* A list of buffers, as the two arguments "number, buffers".  */
#define YO_BUFS(...)                                                           \
    (int)(sizeof((yo_buf *const[]){__VA_ARGS__}) / sizeof(yo_buf *)),          \
        (yo_buf *const[]){__VA_ARGS__}

YO_END

#endif /* YO_RUN_H */
