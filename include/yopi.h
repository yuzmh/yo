/* YoPi: a small C interface to build, compile and run compute kernels.
   SPDX-License-Identifier: MIT

   This header includes the whole public interface.  The parts are:

     yo-attr.h  macros for compiler attributes
     yo-type.h  element types and the four opaque types
     yo-ctx.h   contexts and errors
     yo-def.h   definitions, kernels, arguments, loops and calls
     yo-op.h    operations on symbolic values
     yo-buf.h   physical memory
     yo-run.h   compilation and launches  */

#ifndef YOPI_H
#define YOPI_H

/* The version of the interface.  */
#define YO_MAJOR 0
#define YO_MINOR 1

#include "yo-attr.h"
#include "yo-type.h"
#include "yo-ctx.h"
#include "yo-def.h"
#include "yo-op.h"
#include "yo-buf.h"
#include "yo-run.h"

#endif /* YOPI_H */
