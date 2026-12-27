/* The error of a thread.
   SPDX-License-Identifier: MIT  */

#ifndef YO_ERR_H
#define YO_ERR_H

#include <stdarg.h>

#include "yo-attr.h"

YO_BEGIN

/* Set the text that yo_error returns, and return -1.  */
YO_COLD YO_PRINTF(1, 2) int yo_fail(const char *format, ...);
YO_COLD int yo_failv(const char *format, va_list args);

/* Return whether the environment variable NAME is set to anything but "0".  */
int yo_flag(const char *name);

YO_END

#endif /* YO_ERR_H */
