/* Physical memory.
   SPDX-License-Identifier: MIT  */

#ifndef YO_BUF_H
#define YO_BUF_H

#include "yo-type.h"

YO_BEGIN

/* Return new memory on the device of C, or NULL if there is not enough.  Its
   elements have no certain value.  They lie in the order of rows without gaps,
   and the memory is aligned to 64 bytes.  */
YO_API YO_CHECK yo_buf *yo_newbuf(yo_ctx *c, yo_dtype t, int rank,
                                  const int64_t *shape);

/* Free B, which may be NULL.  Launches that use it still finish.  The context
   keeps the memory for new buffers of a similar size.  */
YO_API void yo_freebuf(yo_buf *b);

/* Copy yo_size (B) bytes from SRC to B.  SRC can be reused after the call.
   Return 0, or -1 on errors.  */
YO_API int yo_write(yo_buf *b, const void *src);

/* Wait for the launches so far, and copy yo_size (B) bytes from B to DST.
   Return 0, or -1 on errors.  */
YO_API int yo_read(yo_buf *b, void *dst);

/* Return the size of B in bytes.  */
YO_API YO_PURE size_t yo_size(const yo_buf *b);

/* Return the memory of B, for access without a copy.  It is NULL if the host
   cannot access the memory of the device.  */
YO_API void *yo_ptr(yo_buf *b);

YO_END

#endif /* YO_BUF_H */
