/* Contexts and errors.
   SPDX-License-Identifier: MIT  */

#ifndef YO_CTX_H
#define YO_CTX_H

#include "yo-type.h"

YO_BEGIN

/* Open the device NAME, which is "cpu", or "rocm" or "rocm:N" for GPU number N
   of AMD.  Return its context, or NULL if the device cannot be used.

   A context owns its definitions, buffers and compiled code.  Only one thread
   may use it at a time.  */
YO_API YO_CHECK yo_ctx *yo_open(const char *name);

/* Wait for all launches, and free C with everything that belongs to it.
   C may be NULL.  */
YO_API void yo_close(yo_ctx *c);

/* Return the text of the last error of this thread, or "" if there was none.
   The text is valid until the next error.

   Functions that build values return NULL on errors, and accept NULL where
   they take a value.  So it is enough to check the result of yo_compile, which
   fails with the first mistake of the kernel.  */
YO_API const char *yo_error(void);

YO_END

#endif /* YO_CTX_H */
