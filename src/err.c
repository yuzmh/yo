/* The error of a thread.
   SPDX-License-Identifier: MIT  */

#include "err.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "yo-ctx.h"

/* Longer texts are cut.  */
static _Thread_local char text[1024];

int yo_failv(const char *format, va_list args)
{
    /* The arguments may point into the old text.  */
    char next[sizeof text];

    vsnprintf(next, sizeof next, format, args);
    memcpy(text, next, sizeof text);

    return -1;
}

int yo_fail(const char *format, ...)
{
    va_list args;

    va_start(args, format);
    yo_failv(format, args);
    va_end(args);

    return -1;
}

const char *yo_error(void)
{
    return text;
}

int yo_flag(const char *name)
{
    const char *value = getenv(name);

    return value && *value && strcmp(value, "0") != 0;
}
