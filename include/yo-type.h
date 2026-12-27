/* Element types, and the opaque types of the interface.
   SPDX-License-Identifier: MIT  */

#ifndef YO_TYPE_H
#define YO_TYPE_H

#include <stddef.h>
#include <stdint.h>

#include "yo-attr.h"

YO_BEGIN

/* The type of an element: its kind in the upper 8 bits, and its width in the
   lower 24.  */
typedef uint32_t yo_dtype;

/* The kinds of element types.  */
enum yo_kind {
    YO_KIND_UINT = 1,  /* Integers without a sign.  */
    YO_KIND_INT,       /* Integers in two's complement.  */
    YO_KIND_FLOAT,     /* Floats of IEEE 754.  */
    YO_KIND_BFLOAT,    /* Floats with the exponent of 32 bits.  */
    YO_KIND_INDEX,     /* Axes and positions, 64 bits with a sign.  */

    /* Small floats.  The names tell the bits of the exponent and of the digits.
       FN has no infinity, FNUZ no negative zero either, and B11 another bias.
       A device that cannot convert them can still store them.  */
    YO_KIND_E5M2,
    YO_KIND_E4M3,
    YO_KIND_E3M4,
    YO_KIND_E4M3FN,
    YO_KIND_E5M2FNUZ,
    YO_KIND_E4M3FNUZ,
    YO_KIND_E4M3B11FNUZ,
    YO_KIND_E8M0FNU,   /* Powers of two, without a sign.  */
    YO_KIND_E3M2FN,
    YO_KIND_E2M3FN,
    YO_KIND_E2M1FN
};

/* Build a type, and take it apart.  */
#define YO_DTYPE(kind, bits) ((yo_dtype)(kind) << 24 | (yo_dtype)(bits))
#define YO_KINDOF(t) ((t) >> 24)
#define YO_BITSOF(t) ((t)&0xffffffu)

/* Integers of N bits, from 1 to 128.  In memory, an element takes the next
   power of two: YO_I(3) takes 4 bits, and YO_U(17) takes 32.  Elements with
   less than 8 bits are packed, the first one in the lowest bits.  */
#define YO_U(n) YO_DTYPE(YO_KIND_UINT, n)
#define YO_I(n) YO_DTYPE(YO_KIND_INT, n)

#define YO_BOOL YO_U(1)
#define YO_U8 YO_U(8)
#define YO_U16 YO_U(16)
#define YO_U32 YO_U(32)
#define YO_U64 YO_U(64)
#define YO_I8 YO_I(8)
#define YO_I16 YO_I(16)
#define YO_I32 YO_I(32)
#define YO_I64 YO_I(64)

#define YO_F16 YO_DTYPE(YO_KIND_FLOAT, 16)
#define YO_F32 YO_DTYPE(YO_KIND_FLOAT, 32)
#define YO_F64 YO_DTYPE(YO_KIND_FLOAT, 64)
#define YO_BF16 YO_DTYPE(YO_KIND_BFLOAT, 16)

/* Large floats, on devices that compute with them.  In memory, both take 128
   bits.  YO_F80 is the long double of x86.  */
#define YO_F80 YO_DTYPE(YO_KIND_FLOAT, 80)
#define YO_F128 YO_DTYPE(YO_KIND_FLOAT, 128)

/* Small floats, which only casts compute with.  Those with 6 bits take 8 in
   memory, and those with 4 bits are packed.  */
#define YO_F8E5M2 YO_DTYPE(YO_KIND_E5M2, 8)
#define YO_F8E4M3 YO_DTYPE(YO_KIND_E4M3, 8)
#define YO_F8E3M4 YO_DTYPE(YO_KIND_E3M4, 8)
#define YO_F8E4M3FN YO_DTYPE(YO_KIND_E4M3FN, 8)
#define YO_F8E5M2FNUZ YO_DTYPE(YO_KIND_E5M2FNUZ, 8)
#define YO_F8E4M3FNUZ YO_DTYPE(YO_KIND_E4M3FNUZ, 8)
#define YO_F8E4M3B11FNUZ YO_DTYPE(YO_KIND_E4M3B11FNUZ, 8)
#define YO_F8E8M0FNU YO_DTYPE(YO_KIND_E8M0FNU, 8)
#define YO_F6E3M2FN YO_DTYPE(YO_KIND_E3M2FN, 6)
#define YO_F6E2M3FN YO_DTYPE(YO_KIND_E2M3FN, 6)
#define YO_F4E2M1FN YO_DTYPE(YO_KIND_E2M1FN, 4)

#define YO_INDEX YO_DTYPE(YO_KIND_INDEX, 64)

/* The most dimensions of a tensor.  */
#define YO_MAXRANK 8

/* A shape, as the two arguments "number of dimensions, dimensions".
   YO_SCALAR is the shape without dimensions, of a single element.  */
#define YO_SHAPE(...)                                                          \
    (int)(sizeof((const int64_t[]){__VA_ARGS__}) / sizeof(int64_t)),           \
        (const int64_t[]){__VA_ARGS__}
#define YO_SCALAR 0, (const int64_t *)0

/* A device with everything that belongs to it.  */
typedef struct yo_ctx yo_ctx;

/* A function on symbolic values.  */
typedef struct yo_def yo_def;

/* A kernel: a definition that stores into its arguments and can be launched.
   All functions that take a yo_def take a kernel too.  */
typedef struct yo_def yo_kern;

/* A symbolic value: a tensor, or a scalar that may depend on axes.  */
typedef struct yo_ten yo_ten;

/* Physical memory of a device.  */
typedef struct yo_buf yo_buf;

YO_END

#endif /* YO_TYPE_H */
