/* yo.h - Fast kernels for processors and GPUs.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A program opens a device, describes a kernel by what it computes, and runs
   it on buffers:

     yo_ctx_t *c = yo_open ("cpu");
     yo_fn_t *f = yo_kernel (c, "matmul");
     yo_val_t a = yo_arg (f, yo_f32, 256, 512);
     yo_val_t b = yo_arg (f, yo_f32, 512, 128);
     yo_val_t y = yo_arg (f, yo_f32, 256, 128);
     yo_val_t i = yo_axis (f, 256), j = yo_axis (f, 128), k = yo_axis (f, 512);
     yo_val_t ab = yo_mul (f, yo_load (f, a, i, k), yo_load (f, b, k, j));
     yo_store (f, y, yo_sum (f, ab, k), i, j);
     if (yo_launch (f, x0, x1, x2))
       puts (yo_error ());
     yo_close (c);

   Functions that return an int return 0 on success.  Functions that return a
   pointer return NULL on errors.  A mistake in a kernel makes a value with the
   id 0, which all others accept, so it is enough to check yo_compile or
   yo_launch: yo_error tells the first one.  Only one thread at a time may use
   a context.  */

#ifndef YO_H
#define YO_H

#include <stddef.h>
#include <stdint.h>

#ifndef yo_api
#define yo_api __attribute__ ((visibility ("default")))
#endif

#ifdef __cplusplus
extern "C"
{
#endif

/* The most dimensions of a buffer or a value.  */
#define yo_maxrank 8

typedef struct yo_ctx yo_ctx_t; /* An open device.  */
typedef struct yo_buf yo_buf_t; /* Memory of a device.  */
typedef struct yo_fn yo_fn_t; /* A kernel, or a function that kernels call.  */

/* A value of a kernel: a number for each index of the axes it depends on. It
   belongs to the yo_fn_t that made it.  */
struct yo_val
{
    uint32_t id;
};

typedef struct yo_val yo_val_t;

/* Types.  The upper 8 bits are the kind, and the lower 24 the width.  */

typedef uint32_t yo_type_t;

#define yo_uint(bits) (1u << 24 | (bits)) /* From 1 to 128 bits.  */
#define yo_sint(bits) (2u << 24 | (bits))
#define yo_width(type) ((type) & 0xffffff)

enum
{
    yo_bool = yo_uint (1),
    yo_u8 = yo_uint (8),
    yo_u16 = yo_uint (16),
    yo_u32 = yo_uint (32),
    yo_u64 = yo_uint (64),
    yo_i8 = yo_sint (8),
    yo_i16 = yo_sint (16),
    yo_i32 = yo_sint (32),
    yo_i64 = yo_sint (64),
    yo_f16 = 3 << 24 | 16,
    yo_f32 = 3 << 24 | 32,
    yo_f64 = 3 << 24 | 64,
    yo_f80 = 3 << 24 | 80,
    yo_f128 = 3 << 24 | 128,
    yo_bf16 = 4 << 24 | 16,
    yo_index = 5 << 24 | 64, /* Positions.  */
    yo_f8e5m2 = 6 << 24 | 8,
    yo_f8e4m3 = 7 << 24 | 8,
    yo_f8e3m4 = 8 << 24 | 8,
    yo_f8e4m3fn = 9 << 24 | 8,
    yo_f8e5m2fnuz = 10 << 24 | 8,
    yo_f8e4m3fnuz = 11 << 24 | 8,
    yo_f8e4m3b11fnuz = 12 << 24 | 8,
    yo_f8e8m0fnu = 13 << 24 | 8,
    yo_f6e3m2fn = 14 << 24 | 6,
    yo_f6e2m3fn = 15 << 24 | 6,
    yo_f4e2m1fn = 16 << 24 | 4
};

/* Operations.  The table makes a function for each one, as in
   yo_add (f, a, b).  */

/* clang-format off */
#define yo_unops(x)                                                           \
    x (neg) x (not) x (abs) x (popcount) x (sqrt) x (exp) x (log) x (sin)     \
    x (cos) x (tanh) x (floor) x (ceil) x (round) x (trunc) x (rsqrt)         \
    x (cbrt) x (exp2) x (expm1) x (log2) x (log10) x (log1p) x (tan)          \
    x (asin) x (acos) x (atan) x (sinh) x (cosh) x (asinh) x (acosh)          \
    x (atanh) x (erf) x (erfc) x (clz) x (ctz) x (isnan) x (isinf)            \
    x (isfinite)

/* Those up to xor also work for yo_reduce and yo_update.  */
#define yo_binops(x)                                                          \
    x (add) x (mul) x (min) x (max) x (and) x (or) x (xor) x (sub) x (div)    \
    x (rem) x (shl) x (shr) x (mulhi) x (pow) x (atan2) x (copysign) x (eq)   \
    x (ne) x (lt) x (le)
/* clang-format on */

#define yo_x(name) yo_op_##name,

enum yo_unop
{
    yo_unops (yo_x)
};

typedef enum yo_unop yo_unop_t;

enum yo_binop
{
    yo_binops (yo_x)
};

typedef enum yo_binop yo_binop_t;

#undef yo_x

/* Errors and text.  */

/* Return the version of the library, such as 300 for 0.3.0.  */
yo_api unsigned yo_version (void);

/* Return the last error of this thread, or ""  */
yo_api const char *yo_error (void);

/* Write the name of a type, such as "f32", and return it.  */
yo_api char *yo_typename (yo_type_t type, char name[16]);

/* Return the type with a name, or 0.  */
yo_api yo_type_t yo_typeby (const char *name);

/* Return the bytes of a buffer, in which small elements are packed.  */
yo_api size_t yo_typesize (yo_type_t type, int64_t count);

/* What yo_fnsave and yo_fndump call with one piece of bytes after another.
   It returns 0 to go on.  */
typedef int (*yo_writer_t) (void *user, const void *bytes, size_t size);

/* Devices.  */

struct yo_info
{
    char name[256];            /* The product.  */
    char chip[64];             /* What compilers call it.  */
    size_t l1, l2, l3, memory; /* In bytes, or 0 if it is not known.  */
    uint32_t cores;  /* Those of a processor, or the compute units of a GPU.  */
    uint32_t vector; /* The bits of a vector.  */
    int isgpu;
};

typedef struct yo_info yo_info_t;

enum
{
    yo_nocache = 1 /* Do not keep compiled kernels on disk.  */
};

/* Return the number of devices of a kind, "cpu" or "rocm"  */
yo_api unsigned yo_count (const char *kind);

/* Open "cpu", "rocm" or "rocm:N".  THREADS is the most threads, or 0.  */
yo_api yo_ctx_t *yo_openx (const char *name, unsigned threads, unsigned flags);
#define yo_open(name) yo_openx (name, 0, 0)

/* Wait, and free the context with all of its buffers and functions.  */
yo_api void yo_close (yo_ctx_t *c);

/* Wait for all launches.  This fails if one of them failed.  */
yo_api int yo_sync (yo_ctx_t *c);

/* Return whether all launches have finished.  */
yo_api int yo_idle (yo_ctx_t *c);

/* Give memory that is kept for later back to the system.  */
yo_api void yo_trim (yo_ctx_t *c);

yo_api const yo_info_t *yo_device (yo_ctx_t *c);

/* Return the bytes that buffers, kernels and the kept memory take now.  */
yo_api size_t yo_memused (yo_ctx_t *c);

/* Return whether the device computes with a type.  All store all types.  */
yo_api int yo_supports (yo_ctx_t *c, yo_type_t type);

/* Return the hipStream_t of a GPU, for work of other libraries, or NULL.  */
yo_api void *yo_queue (yo_ctx_t *c);

/* Buffers.  Rows lie one after another without gaps, aligned to 64 bytes. */

/* yo_bufnew (c, yo_f32, 256, 512) returns new memory with any contents.  */
yo_api yo_buf_t *yo_bufnewv (yo_ctx_t *c, yo_type_t type, int rank,
                             const int64_t *shape);

/* Use the memory PTR, which stays yours.  For a GPU, it is one of its
   addresses.  */
yo_api yo_buf_t *yo_bufwrapv (yo_ctx_t *c, void *ptr, yo_type_t type, int rank,
                              const int64_t *shape);

/* Return COUNT rows from row FIRST on, which share the memory of B.  They
   have to begin at a multiple of 64 bytes, and are freed before B.  */
yo_api yo_buf_t *yo_bufsub (yo_buf_t *b, int64_t first, int64_t count);

/* Free a buffer.  Launches that use it still finish.  */
yo_api void yo_buffree (yo_buf_t *b);

/* Copy SIZE bytes, from the byte AT of a buffer on.  */
yo_api int yo_bufwrite (yo_buf_t *b, size_t at, const void *from, size_t size);
yo_api int yo_bufread (yo_buf_t *b, size_t at, void *to, size_t size);
yo_api int yo_bufcopy (yo_buf_t *b, size_t at, yo_buf_t *from, size_t fromat,
                       size_t size);

/* Set all bytes.  */
yo_api int yo_buffill (yo_buf_t *b, uint8_t byte);

/* Return the address on the device.  */
yo_api void *yo_bufptr (yo_buf_t *b);

/* Return the address for this program, or NULL if it cannot read there.  */
yo_api void *yo_bufdata (yo_buf_t *b);

yo_api yo_ctx_t *yo_bufctx (yo_buf_t *b);
yo_api size_t yo_bufsize (yo_buf_t *b);   /* In bytes.  */
yo_api int64_t yo_bufcount (yo_buf_t *b); /* In elements.  */
yo_api yo_type_t yo_buftype (yo_buf_t *b);
yo_api int yo_bufrank (yo_buf_t *b);
yo_api int64_t yo_bufdim (yo_buf_t *b, int i);

/* Kernels and functions.  A kernel stores into its arguments.  A function
   returns a value, and becomes a part of the kernel that calls it.  NAME is
   for errors, and may be NULL.  */

yo_api yo_fn_t *yo_kernel (yo_ctx_t *c, const char *name);
yo_api yo_fn_t *yo_func (yo_ctx_t *c, const char *name);

/* Free it before the context does.  */
yo_api void yo_fnfree (yo_fn_t *f);

/* What is known about it, also after yo_fnload.  */
yo_api yo_ctx_t *yo_fnctx (yo_fn_t *f);
yo_api const char *yo_fnname (yo_fn_t *f);
yo_api int yo_fnargs (yo_fn_t *f); /* How many arguments it has.  */
yo_api yo_type_t yo_argtype (yo_fn_t *f, int arg);
yo_api int yo_argrank (yo_fn_t *f, int arg);
yo_api int64_t yo_argdim (yo_fn_t *f, int arg, int i);
yo_api int yo_argisout (yo_fn_t *f, int arg); /* Whether it is stored to.  */

/* yo_arg (f, yo_f32, n, 8) adds an argument, and yo_arg (f, yo_f32) one that
   is a single number.  */
yo_api yo_val_t yo_argv (yo_fn_t *f, yo_type_t type, int rank,
                         const int64_t *shape);

/* Add memory for one launch, in the same way.  */
yo_api yo_val_t yo_varv (yo_fn_t *f, yo_type_t type, int rank,
                         const int64_t *shape);

/* Return numbers of the program, which are copied, as a value.  */
yo_api yo_val_t yo_datav (yo_fn_t *f, const void *data, yo_type_t type,
                          int rank, const int64_t *shape);

/* Return one number.  */
yo_api yo_val_t yo_int (yo_fn_t *f, yo_type_t type, int64_t n);
yo_api yo_val_t yo_real (yo_fn_t *f, yo_type_t type, double n);

/* The same with the type of V.  */
yo_api yo_val_t yo_num (yo_fn_t *f, yo_val_t v, double n);

/* Return a new axis, which stands for all indices below N, in any order.  */
yo_api yo_val_t yo_axis (yo_fn_t *f, int64_t n);

/* Return a length that only the launch knows.  It works wherever a length
   does, also as n + 1 or n - 1.  Known lengths make faster code.  */
yo_api int64_t yo_dyn (yo_fn_t *f);
yo_api int yo_isdyn (int64_t n);

/* Return a length as a value to compute with.  */
yo_api yo_val_t yo_len (yo_fn_t *f, int64_t n);

/* Set the result of a function, or call one: yo_call (f, g, a, b).  */
yo_api void yo_return (yo_fn_t *f, yo_val_t v);
yo_api yo_val_t yo_callv (yo_fn_t *f, yo_fn_t *callee, int count,
                          const yo_val_t *args);

/* Compile a kernel, or find it in the cache.  yo_launch does it if needed.
 */
yo_api int yo_compile (yo_fn_t *f);

/* yo_launch (f, a, b, y) runs a kernel, with a buffer for each argument.
   Launches take effect in their order.  A GPU may go on after the call. What
   a kernel stores into shares no memory with other arguments.  */
yo_api int yo_launchv (yo_fn_t *f, int count, yo_buf_t *const *args);

/* Write a compiled kernel, and read one.  The bytes have machine code, so
   only load what you trust.  */
yo_api int yo_fnsave (yo_fn_t *f, yo_writer_t write, void *user);
yo_api yo_fn_t *yo_fnload (yo_ctx_t *c, const void *bytes, size_t size);

/* Write a kernel as text, to look at it.  */
yo_api int yo_fndump (yo_fn_t *f, yo_writer_t write, void *user);

/* Return how many steps a compiled kernel has, and the bytes it needs.  */
yo_api unsigned yo_fnsteps (yo_fn_t *f);
yo_api size_t yo_fntmp (yo_fn_t *f);

/* Loops and conditions of a kernel, around whole stores.  */

/* Begin a loop, and return the number of the iteration.  It runs N times. */
yo_api yo_val_t yo_loop (yo_fn_t *f, int64_t n);

/* The same, but only while a condition is true.  It is read again each time.
 */
yo_api yo_val_t yo_while (yo_fn_t *f, yo_val_t cond, int64_t most);

/* End the innermost loop.  yo_endwhile only goes on if COND is true.  */
yo_api void yo_endloop (yo_fn_t *f);
yo_api void yo_endwhile (yo_fn_t *f, yo_val_t cond);

yo_api void yo_if (yo_fn_t *f, yo_val_t cond);
yo_api void yo_else (yo_fn_t *f);
yo_api void yo_endif (yo_fn_t *f);

/* Values.  Both operands have one type, and one shape unless one of them is
   a single number.  */

yo_api yo_type_t yo_typeof (yo_fn_t *f, yo_val_t v);
yo_api int yo_rank (yo_fn_t *f, yo_val_t v);
yo_api int64_t yo_dim (yo_fn_t *f, yo_val_t v, int i);

yo_api yo_val_t yo_unary (yo_fn_t *f, yo_unop_t op, yo_val_t a);
yo_api yo_val_t yo_binary (yo_fn_t *f, yo_binop_t op, yo_val_t a, yo_val_t b);

/* Return A where COND is true, and B elsewhere.  */
yo_api yo_val_t yo_select (yo_fn_t *f, yo_val_t cond, yo_val_t a, yo_val_t b);

/* Return a * b + c, rounded once.  */
yo_api yo_val_t yo_fma (yo_fn_t *f, yo_val_t a, yo_val_t b, yo_val_t c);

/* Convert the number, or keep the bits.  */
yo_api yo_val_t yo_cast (yo_fn_t *f, yo_val_t v, yo_type_t type);
yo_api yo_val_t yo_bitcast (yo_fn_t *f, yo_val_t v, yo_type_t type);

/* yo_load (f, a, i, j) returns an element of an argument, a variable or
   another value.  yo_load (f, a) returns all of what is in memory now.  */
yo_api yo_val_t yo_loadv (yo_fn_t *f, yo_val_t a, int count,
                          const yo_val_t *at);

/* yo_store (f, y, v, i, j) stores V to an element of an argument or a
   variable, for all indices.  yo_store (f, y, v) stores to all of it.  */
yo_api void yo_storev (yo_fn_t *f, yo_val_t a, yo_val_t v, int count,
                       const yo_val_t *at);

/* The same where COND is true.  */
yo_api void yo_storeifv (yo_fn_t *f, yo_val_t cond, yo_val_t a, yo_val_t v,
                         int count, const yo_val_t *at);

/* yo_update (f, yo_op_add, y, v, i) combines V with what is there.  Many
   indices may lead to one element.  */
yo_api void yo_updatev (yo_fn_t *f, yo_binop_t op, yo_val_t a, yo_val_t v,
                        int count, const yo_val_t *at);
yo_api void yo_updateifv (yo_fn_t *f, yo_binop_t op, yo_val_t cond, yo_val_t a,
                          yo_val_t v, int count, const yo_val_t *at);

/* yo_bind (f, v, i, j) is the tensor whose element at the axes I and J is V.
 */
yo_api yo_val_t yo_bindv (yo_fn_t *f, yo_val_t v, int count,
                          const yo_val_t *axes);

/* yo_reduce (f, yo_op_max, v, j) combines V over axes.  */
yo_api yo_val_t yo_reducev (yo_fn_t *f, yo_binop_t op, yo_val_t v, int count,
                            const yo_val_t *axes);

/* yo_add, yo_exp and all others of the tables.  */

/* clang-format off */
#define yo_x(name)                                                            \
    static inline yo_val_t                                                    \
    yo_##name (yo_fn_t *f, yo_val_t a)                                        \
    {                                                                         \
        return yo_unary (f, yo_op_##name, a);                                 \
    }

yo_unops (yo_x)
#undef yo_x

#define yo_x(name)                                                            \
    static inline yo_val_t                                                    \
    yo_##name (yo_fn_t *f, yo_val_t a, yo_val_t b)                            \
    {                                                                         \
        return yo_binary (f, yo_op_##name, a, b);                             \
    }

yo_binops (yo_x)
#undef yo_x
    /* clang-format on */

    static inline yo_val_t yo_gt (yo_fn_t *f, yo_val_t a, yo_val_t b)
{
    return yo_lt (f, b, a);
}

static inline yo_val_t
yo_ge (yo_fn_t *f, yo_val_t a, yo_val_t b)
{
    return yo_le (f, b, a);
}

/* Return V, but at least LOW and at most HIGH.  */
static inline yo_val_t
yo_clamp (yo_fn_t *f, yo_val_t v, yo_val_t low, yo_val_t high)
{
    return yo_min (f, yo_max (f, v, low), high);
}

/* The functions with a list, whose names end in "v", also take it
   as arguments.  */

#ifndef __cplusplus
#define yo_list(type, ...)                                                     \
    (int)(sizeof ((type[]){ __VA_ARGS__ }) / sizeof (type)) - 1,               \
        (type[]){ __VA_ARGS__ } + 1
#define yo_dims(...) yo_list (int64_t, 0, __VA_ARGS__)
#define yo_vals(...) yo_list (yo_val_t, { 0 }, __VA_ARGS__)

#define yo_bufnew(c, type, ...) yo_bufnewv (c, type, yo_dims (__VA_ARGS__))
#define yo_bufwrap(c, ptr, type, ...)                                          \
    yo_bufwrapv (c, ptr, type, yo_dims (__VA_ARGS__))
#define yo_arg(f, type, ...) yo_argv (f, type, yo_dims (__VA_ARGS__))
#define yo_var(f, type, ...) yo_varv (f, type, yo_dims (__VA_ARGS__))
#define yo_data(f, data, type, ...)                                            \
    yo_datav (f, data, type, yo_dims (__VA_ARGS__))
#define yo_load(f, a, ...) yo_loadv (f, a, yo_vals (__VA_ARGS__))
#define yo_store(f, a, v, ...) yo_storev (f, a, v, yo_vals (__VA_ARGS__))
#define yo_storeif(f, cond, a, v, ...)                                         \
    yo_storeifv (f, cond, a, v, yo_vals (__VA_ARGS__))
#define yo_update(f, op, a, v, ...)                                            \
    yo_updatev (f, op, a, v, yo_vals (__VA_ARGS__))
#define yo_updateif(f, op, cond, a, v, ...)                                    \
    yo_updateifv (f, op, cond, a, v, yo_vals (__VA_ARGS__))
#define yo_bind(f, v, ...) yo_bindv (f, v, yo_vals (__VA_ARGS__))
#define yo_reduce(f, op, v, ...) yo_reducev (f, op, v, yo_vals (__VA_ARGS__))
#define yo_sum(f, v, ...) yo_reduce (f, yo_op_add, v, __VA_ARGS__)
#define yo_prod(f, v, ...) yo_reduce (f, yo_op_mul, v, __VA_ARGS__)
#define yo_minof(f, v, ...) yo_reduce (f, yo_op_min, v, __VA_ARGS__)
#define yo_maxof(f, v, ...) yo_reduce (f, yo_op_max, v, __VA_ARGS__)
#define yo_allof(f, v, ...) yo_reduce (f, yo_op_and, v, __VA_ARGS__)
#define yo_anyof(f, v, ...) yo_reduce (f, yo_op_or, v, __VA_ARGS__)
#define yo_call(f, callee, ...) yo_callv (f, callee, yo_vals (__VA_ARGS__))
#define yo_launch(f, ...)                                                      \
    yo_launchv (f, yo_list (yo_buf_t *, NULL, __VA_ARGS__))
#endif

#ifdef __cplusplus
}
#endif

#endif /* YO_H */
