/* yo.h - Fast kernels for processors and GPUs.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A program opens a device, describes a kernel by what it computes, and
   launches it on buffers:

     yo_ctx_t *c = yo_open ("cpu");
     yo_kern_t *f = yo_kernel (c, "matmul");

     yo_val_t a = yo_arg (f, yo_f32, 256, 512);
     yo_val_t b = yo_arg (f, yo_f32, 512, 128);
     yo_val_t y = yo_arg (f, yo_f32, 256, 128);

     yo_val_t i = yo_axis (f, 256), j = yo_axis (f, 128);
     yo_val_t k = yo_axis (f, 512);
     yo_val_t ab = yo_mul (f, yo_load (f, a, i, k), yo_load (f, b, k, j));

     yo_store (f, y, yo_sum (f, ab, k), i, j);

     if (yo_launch (f, abuf, bbuf, ybuf))
         puts (yo_lasterr ());

     yo_close (c);

   Functions that return an int return 0 on success and -1 on errors, unless
   they answer a question.  Functions that return a pointer return NULL on
   errors.  yo_lasterr tells what went wrong.

   A mistake in a kernel makes a value with the id 0, which all functions
   accept.  So it is enough to check yo_compile or yo_launch, which report the
   first mistake.

   Only one thread at a time may use a context and what belongs to it.  */

#ifndef YO_H
#define YO_H

#include <stddef.h>
#include <stdint.h>

/* What the library exports.  */
#ifndef yo_api
#define yo_api __attribute__ ((visibility ("default")))
#endif

#ifdef __cplusplus
extern "C"
{
#endif

/* The most dimensions of a buffer or a value.  */
#define yo_maxrank 8

/* An open device, with all that was made for it.  */
typedef struct yo_ctx yo_ctx_t;

/* Memory of a device, with a type and a shape.  */
typedef struct yo_buf yo_buf_t;

/* A kernel, or a function that kernels call.  */
typedef struct yo_kern yo_kern_t;

/* A value of a kernel: a tensor, or a number for each index of the axes that it
   depends on.  It belongs to the yo_kern_t that made it, and is only a number
   itself: 0 stands for a mistake.  */
struct yo_val
{
    uint32_t id;
};

typedef struct yo_val yo_val_t;

/* The type of an element.  The upper 8 bits are the kind: integers without a
   sign, integers with one, and the kinds of floats.  The lower 24 bits are the
   width.  Integers have from 1 to 128 bits.  */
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

/* Operations.  Each NAME of these lists is the function yo_NAME, such as
   yo_exp (f, a) and yo_add (f, a, b), and the number yo_op_NAME.  */

/* clang-format off */
#define yo_unops(x)                                                           \
    x (neg) x (not) x (abs) x (popcount) x (sqrt) x (exp) x (log) x (sin)     \
    x (cos) x (tanh) x (floor) x (ceil) x (round) x (trunc) x (rsqrt)         \
    x (cbrt) x (exp2) x (expm1) x (log2) x (log10) x (log1p) x (tan)          \
    x (asin) x (acos) x (atan) x (sinh) x (cosh) x (asinh) x (acosh)          \
    x (atanh) x (erf) x (erfc) x (clz) x (ctz) x (isnan) x (isinf)            \
    x (isfinite)

/* Those up to xor also work for yo_reduce and yo_update.  For integers, yo_div
   and yo_rem round to zero, and yo_floordiv and yo_mod round down.  */
#define yo_binops(x)                                                          \
    x (add) x (mul) x (min) x (max) x (and) x (or) x (xor) x (sub) x (div)    \
    x (rem) x (shl) x (shr) x (mulhi) x (pow) x (atan2) x (copysign)         \
    x (floordiv) x (mod) x (eq) x (ne) x (lt) x (le)
/* clang-format on */

#define yo_x(name) yo_op_##name,

enum yo_unop
{
    yo_unops (yo_x)
};

enum yo_binop
{
    yo_binops (yo_x)
};

#undef yo_x

typedef enum yo_unop yo_unop_t;
typedef enum yo_binop yo_binop_t;

/* Errors, types and text.  */

/* Return the version of the library, such as 300 for 0.3.0.  */
yo_api unsigned yo_version (void);

/* Return the text of the last error of this thread, or "" if there was none.
   The next error overwrites it.  */
yo_api const char *yo_lasterr (void);

/* Write the name of TYPE, such as "f32" or "u7", to NAME, and return NAME.  A
   wrong type is "invalid".  */
yo_api char *yo_typename (yo_type_t type, char name[16]);

/* Return the type with the name NAME, or 0 if there is none.  */
yo_api yo_type_t yo_typeby (const char *name);

/* Return the bytes that COUNT elements of TYPE take in a buffer, or 0 if TYPE
   is wrong or they are too many.  Elements below 8 bits are packed.  */
yo_api size_t yo_typesize (yo_type_t type, int64_t count);

/* A function that gets SIZE bytes at BYTES, one piece after another, and the
   pointer USER of the program.  It returns 0 to go on, or else ends the work
   with an error.  */
typedef int (*yo_writer_t) (void *user, const void *bytes, size_t size);

/* Devices.  */

/* What is known about a device.  Sizes are in bytes, and 0 if they are not
   known.  */
struct yo_info
{
    char name[256]; /* The product.  */
    char chip[64];  /* What compilers call it.  */
    size_t l1;      /* The caches, of which the first one is the fastest.  */
    size_t l2;
    size_t l3;
    size_t memory;
    uint32_t cores;  /* The cores that kernels use, or the compute units.  */
    uint32_t vector; /* The bits that one instruction computes at once.  */
    int isgpu;
};

typedef struct yo_info yo_info_t;

/* The flags of yo_openx.  */
enum
{
    yo_nocache = 1 /* Neither read nor keep compiled kernels on disk.  */
};

/* Return the number of devices of the kind KIND, which is "cpu", "rocm" or
   "cuda".  */
yo_api unsigned yo_count (const char *kind);

/* Open the device NAME: "cpu", "rocm" for a GPU of AMD, or "cuda" for one of
   NVIDIA.  "rocm:N" and "cuda:N" are GPU number N.  Kernels for a processor use
   at most THREADS threads, or one for each core if it is 0.  FLAGS is 0 or
   yo_nocache.  */
yo_api yo_ctx_t *yo_openx (const char *name, unsigned threads, unsigned flags);
#define yo_open(name) yo_openx (name, 0, 0)

/* Wait for all launches of C, and free it with all of its buffers and
   functions.  C may be NULL.  */
yo_api void yo_close (yo_ctx_t *c);

/* Wait for all launches of C.  This fails if one of them failed.  */
yo_api int yo_sync (yo_ctx_t *c);

/* Return 1 if all launches of C have finished, and 0 if not.  */
yo_api int yo_idle (yo_ctx_t *c);

/* Give the memory that C keeps for later back to the system.  */
yo_api void yo_trim (yo_ctx_t *c);

/* Return what is known about the device of C, for as long as C is open.  */
yo_api const yo_info_t *yo_device (const yo_ctx_t *c);

/* Return the bytes that the buffers and the kernels of C take, together with
   the memory that it keeps for later.  */
yo_api size_t yo_memused (const yo_ctx_t *c);

/* Return 1 if kernels of C can compute with TYPE, and 0 if not.  Buffers can
   have all types.  */
yo_api int yo_supports (yo_ctx_t *c, yo_type_t type);

/* Return the hipStream_t or CUstream of a GPU, so that work of other libraries
   takes its place among the launches, or NULL for a processor.  */
yo_api void *yo_queue (yo_ctx_t *c);

/* Buffers.  Rows lie one after another without gaps, and the first one is
   aligned to 64 bytes.  */

/* Return a new buffer for elements of TYPE with the RANK lengths SHAPE.  Its
   contents can be anything.  As a macro: yo_bufnew (c, yo_f32, 256, 512).  */
yo_api yo_buf_t *yo_bufnewv (yo_ctx_t *c, yo_type_t type, int rank,
                             const int64_t *shape);

/* Return a buffer for the memory PTR, which stays yours and has to live longer.
   It is aligned to 64 bytes.  For a GPU, it is one of its addresses.  */
yo_api yo_buf_t *yo_bufwrapv (yo_ctx_t *c, void *ptr, yo_type_t type, int rank,
                              const int64_t *shape);

/* Return a buffer for COUNT rows of B from the row FIRST on, which shares the
   memory of B.  They have to begin at a multiple of 64 bytes.  Free it before
   B.  */
yo_api yo_buf_t *yo_bufsub (yo_buf_t *b, int64_t first, int64_t count);

/* Return a buffer that shares the memory of B from its byte AT on, with another
   type or shape.  It has to lie in B, and AT is a multiple of 64.  Free it
   before B.  As a macro: yo_bufview (b, 0, yo_u64, 256, 8).  */
yo_api yo_buf_t *yo_bufviewv (yo_buf_t *b, size_t at, yo_type_t type, int rank,
                              const int64_t *shape);

/* Free B.  Launches that use it still finish.  B may be NULL.  */
yo_api void yo_buffree (yo_buf_t *b);

/* Copy SIZE bytes at FROM into B, from its byte AT on.  FROM can be used again
   when this returns.  */
yo_api int yo_bufwrite (yo_buf_t *b, size_t at, const void *from, size_t size);

/* Copy SIZE bytes of B, from its byte AT on, to the memory TO.  This waits for
   the launches before it, and fails if one of them failed.  */
yo_api int yo_bufread (yo_buf_t *b, size_t at, void *to, size_t size);

/* Copy SIZE bytes of the buffer FROM, from its byte FROMAT on, into B from its
   byte AT on.  Both parts must not overlap.  */
yo_api int yo_bufcopy (yo_buf_t *b, size_t at, yo_buf_t *from, size_t fromat,
                       size_t size);

/* Set all bytes of B to BYTE.  */
yo_api int yo_buffill (yo_buf_t *b, uint8_t byte);

/* Return the address of B on its device.  */
yo_api void *yo_bufptr (const yo_buf_t *b);

/* Return the address of B for this program, or NULL if it is on a GPU.  */
yo_api void *yo_bufdata (const yo_buf_t *b);

/* Return the context that B belongs to.  */
yo_api yo_ctx_t *yo_bufctx (const yo_buf_t *b);

/* Return the size of B in bytes.  */
yo_api size_t yo_bufsize (const yo_buf_t *b);

/* Return the number of elements of B.  */
yo_api int64_t yo_bufcount (const yo_buf_t *b);

/* Return the type of the elements of B.  */
yo_api yo_type_t yo_buftype (const yo_buf_t *b);

/* Return the number of dimensions of B.  */
yo_api int yo_bufrank (const yo_buf_t *b);

/* Return the length of dimension I of B, or -1 if there is none.  */
yo_api int64_t yo_bufdim (const yo_buf_t *b, int i);

/* Kernels and functions.  */

/* Return a new kernel, which stores into its arguments.  NAME is for errors,
   and may be NULL.  */
yo_api yo_kern_t *yo_kernel (yo_ctx_t *c, const char *name);

/* Return a new function, which returns a value and becomes a part of each
   kernel that calls it.  NAME is for errors, and may be NULL.  */
yo_api yo_kern_t *yo_func (yo_ctx_t *c, const char *name);

/* Free F, which nobody needs any more, before its context does.  F may be
   NULL.  */
yo_api void yo_kfree (yo_kern_t *f);

/* Return the context that F belongs to.  */
yo_api yo_ctx_t *yo_kctx (const yo_kern_t *f);

/* Return the name of F, or "".  */
yo_api const char *yo_kname (const yo_kern_t *f);

/* Return the number of arguments of F.  */
yo_api int yo_kargs (const yo_kern_t *f);

/* Return the type of argument number ARG of F, or 0 if there is none.  */
yo_api yo_type_t yo_argtype (const yo_kern_t *f, int arg);

/* Return its number of dimensions, or -1 if there is no such argument.  */
yo_api int yo_argrank (const yo_kern_t *f, int arg);

/* Return the length of its dimension I, or -1 if there is none.  */
yo_api int64_t yo_argdim (const yo_kern_t *f, int arg, int i);

/* Return 1 if F stores into argument number ARG, and 0 if not.  */
yo_api int yo_argisout (const yo_kern_t *f, int arg);

/* Add an argument to F with elements of TYPE and the RANK lengths SHAPE, and
   return it.  Arguments come before variables and loops.  As a macro:
   yo_arg (f, yo_f32, n, 8), or yo_arg (f, yo_f32) for a single number.  */
yo_api yo_val_t yo_argv (yo_kern_t *f, yo_type_t type, int rank,
                         const int64_t *shape);

/* Add a variable to the kernel F, which is memory for one launch, and return
   it.  Its contents can be anything at first.  Variables come before loops.  As
   a macro: yo_var (f, yo_f32, n, 8).  */
yo_api yo_val_t yo_varv (yo_kern_t *f, yo_type_t type, int rank,
                         const int64_t *shape);

/* Return the elements at DATA as a value.  They lie as in a buffer, and F gets
   a copy.  As a macro: yo_data (f, data, yo_f32, 16).  */
yo_api yo_val_t yo_datav (yo_kern_t *f, const void *data, yo_type_t type,
                          int rank, const int64_t *shape);

/* Return the whole number N as a value of TYPE.  */
yo_api yo_val_t yo_int (yo_kern_t *f, yo_type_t type, int64_t n);

/* Return the number N as a value of TYPE, which is a type of floats.  */
yo_api yo_val_t yo_real (yo_kern_t *f, yo_type_t type, double n);

/* Return the number N as a value with the type of V.  */
yo_api yo_val_t yo_num (yo_kern_t *f, yo_val_t v, double n);

/* Return a new axis: a position that stands for all numbers from 0 to below N,
   in any order.  */
yo_api yo_val_t yo_axis (yo_kern_t *f, int64_t n);

/* Return a length of the kernel F that only the launch knows, from the shapes
   of its buffers, or 0 after a mistake.  It works wherever a length does, also
   as n + 1 or n - 1.  Known lengths make faster code.  */
yo_api int64_t yo_dyn (yo_kern_t *f);

/* Return 1 if N is a length that only the launch knows, and 0 if not.  */
yo_api int yo_isdyn (int64_t n);

/* Return the length N as a position to compute with.  */
yo_api yo_val_t yo_len (yo_kern_t *f, int64_t n);

/* Set the result of the function F to V, and end F.  */
yo_api void yo_return (yo_kern_t *f, yo_val_t v);

/* Return the result of the function CALLEE for the COUNT arguments ARGS, which
   are values of F.  CALLEE cannot change after this, but may be freed.  It may
   also be a kernel with known lengths that only stores into its last argument.
   Then ARGS has all others, and the result is what the kernel would store.  As
   a macro: yo_call (f, callee, a, b).  */
yo_api yo_val_t yo_callv (yo_kern_t *f, yo_kern_t *callee, int count,
                          const yo_val_t *args);

/* Compile the kernel F, or find it in the cache.  F cannot change after this.
   yo_launch does it if it is still to do.  */
yo_api int yo_compile (yo_kern_t *f);

/* Run the kernel F on the COUNT buffers ARGS, one for each argument.  Launches
   take effect in their order.  A GPU may still work after this returns.  What F
   stores into shares no memory with other arguments.  As a macro:
   yo_launch (f, a, b, y).  */
yo_api int yo_launchv (yo_kern_t *f, int count, yo_buf_t *const *args);

/* Give the kernel F in its compiled form to WRITE, together with USER.  */
yo_api int yo_ksave (yo_kern_t *f, yo_writer_t write, void *user);

/* Return the kernel in the SIZE bytes at BYTES, which yo_ksave wrote.  This
   fails if another version of the library or another kind of device made them.
   They contain machine code, so only load what you trust.  */
yo_api yo_kern_t *yo_kload (yo_ctx_t *c, const void *bytes, size_t size);

/* Give a text that shows F to WRITE, together with USER.  Its form can change
   at any time.  */
yo_api int yo_ktext (yo_kern_t *f, yo_writer_t write, void *user);

/* Give the machine code of all steps of F as assembly to WRITE, together with
   USER.  This compiles F again.  A loaded kernel has none.  */
yo_api int yo_kasm (yo_kern_t *f, yo_writer_t write, void *user);

/* Return the number of steps of F, which run one after another, or 0 if it is
   not compiled.  */
yo_api unsigned yo_ksteps (const yo_kern_t *f);

/* Return the bytes that a launch of F needs besides the buffers, or 0 if F is
   not compiled.  With dynamic lengths, this tells about the last launch.  */
yo_api size_t yo_ktmp (const yo_kern_t *f);

/* Loops and conditions of a kernel.  They contain whole stores.  */

/* Begin a loop that runs N times, which may be a dynamic length, and return the
   number of the iteration, a position from 0 on.  */
yo_api yo_val_t yo_loop (yo_kern_t *f, int64_t n);

/* The same, but the loop ends as soon as COND is false.  COND is a bool that
   depends on memory, and is computed again before each iteration, of which
   there are at most MOST.  */
yo_api yo_val_t yo_while (yo_kern_t *f, yo_val_t cond, int64_t most);

/* End the innermost loop.  */
yo_api void yo_endloop (yo_kern_t *f);

/* End the innermost loop, which only goes on if the bool COND is true.  If
   yo_while began it, both conditions have to be.  */
yo_api void yo_endwhile (yo_kern_t *f, yo_val_t cond);

/* Only do what comes up to yo_endif or yo_else if the bool COND is true.  It is
   the same for all indices; yo_storeif takes one that is not.  */
yo_api void yo_if (yo_kern_t *f, yo_val_t cond);

/* Only do what comes up to yo_endif if the condition of yo_if is false.  */
yo_api void yo_else (yo_kern_t *f);

/* End what yo_if began.  */
yo_api void yo_endif (yo_kern_t *f);

/* Values.  Both operands of an operation have one type.  They have one shape,
   too, unless one of them is a single number.  */

/* Return the type of V, or 0 if V is a mistake.  */
yo_api yo_type_t yo_typeof (const yo_kern_t *f, yo_val_t v);

/* Return the number of dimensions of V, or -1 if V is a mistake.  A number for
   each index of some axes has none.  */
yo_api int yo_rank (const yo_kern_t *f, yo_val_t v);

/* Return the length of dimension I of V, or -1 if there is none.  */
yo_api int64_t yo_dim (const yo_kern_t *f, yo_val_t v, int i);

/* Write the axes that V depends on to AXES, in the order in which yo_axis made
   them, and return their number, or -1 if V is a mistake.  There may be more
   than MOST, of which only the first MOST are written.  Tensors depend on
   none.  */
yo_api int yo_axesof (const yo_kern_t *f, yo_val_t v, int most, yo_val_t *axes);

/* Return the result of OP for A.  yo_isnan and its like return a bool.  */
yo_api yo_val_t yo_unary (yo_kern_t *f, yo_unop_t op, yo_val_t a);

/* Return the result of OP for A and B.  Comparisons return a bool.  */
yo_api yo_val_t yo_binary (yo_kern_t *f, yo_binop_t op, yo_val_t a, yo_val_t b);

/* Return A where the bool COND is true, and B elsewhere.  */
yo_api yo_val_t yo_select (yo_kern_t *f, yo_val_t cond, yo_val_t a, yo_val_t b);

/* Return A * B + C for floats, rounded once.  */
yo_api yo_val_t yo_fma (yo_kern_t *f, yo_val_t a, yo_val_t b, yo_val_t c);

/* Return the number V as TYPE.  Floats become integers by rounding to zero, and
   the result can be anything if it does not fit.  Integers keep their lower
   bits.  */
yo_api yo_val_t yo_cast (yo_kern_t *f, yo_val_t v, yo_type_t type);

/* Return the bits of V as a number of TYPE, which has the same width.  */
yo_api yo_val_t yo_bitcast (yo_kern_t *f, yo_val_t v, yo_type_t type);

/* Return the element of A at the COUNT positions AT, one for each dimension.  A
   is an argument, a variable or another tensor.  With no positions, return all
   of A as it is now.  As a macro: yo_load (f, a, i, j).  */
yo_api yo_val_t yo_loadv (yo_kern_t *f, yo_val_t a, int count,
                          const yo_val_t *at);

/* Store V to the element of A at the COUNT positions AT, for all indices of
   their axes.  A is an argument or a variable of a kernel.  With no positions,
   store the tensor or the number V to all of A.  As a macro:
   yo_store (f, a, v, i, j).  */
yo_api void yo_storev (yo_kern_t *f, yo_val_t a, yo_val_t v, int count,
                       const yo_val_t *at);

/* The same, but only for the indices where the bool COND is true.  As a macro:
   yo_storeif (f, cond, a, v, i, j).  */
yo_api void yo_storeifv (yo_kern_t *f, yo_val_t cond, yo_val_t a, yo_val_t v,
                         int count, const yo_val_t *at);

/* Combine the element of A at the COUNT positions AT with V by OP, which goes
   up to yo_op_xor.  Many indices may lead to one element, which then gets all
   of them.  As a macro: yo_update (f, yo_op_add, a, v, i, j).  */
yo_api void yo_updatev (yo_kern_t *f, yo_binop_t op, yo_val_t a, yo_val_t v,
                        int count, const yo_val_t *at);

/* The same, but only for the indices where the bool COND is true.  As a macro:
   yo_updateif (f, yo_op_add, cond, a, v, i, j).  */
yo_api void yo_updateifv (yo_kern_t *f, yo_binop_t op, yo_val_t cond,
                          yo_val_t a, yo_val_t v, int count,
                          const yo_val_t *at);

/* Return the tensor whose element at the COUNT axes AXES is V.  V depends on no
   other axes.  As a macro: yo_bind (f, v, i, j).  */
yo_api yo_val_t yo_bindv (yo_kern_t *f, yo_val_t v, int count,
                          const yo_val_t *axes);

/* Return V combined over the COUNT axes AXES by OP, which goes up to yo_op_xor.
   As a macro: yo_reduce (f, yo_op_max, v, i, j).  */
yo_api yo_val_t yo_reducev (yo_kern_t *f, yo_binop_t op, yo_val_t v, int count,
                            const yo_val_t *axes);

/* yo_add, yo_exp and all others of the lists above.  */

/* clang-format off */
#define yo_x(name)                                                            \
    static inline yo_val_t                                                    \
    yo_##name (yo_kern_t *f, yo_val_t a)                                        \
    {                                                                         \
        return yo_unary (f, yo_op_##name, a);                                 \
    }

yo_unops (yo_x)
#undef yo_x

#define yo_x(name)                                                            \
    static inline yo_val_t                                                    \
    yo_##name (yo_kern_t *f, yo_val_t a, yo_val_t b)                            \
    {                                                                         \
        return yo_binary (f, yo_op_##name, a, b);                             \
    }

yo_binops (yo_x)
#undef yo_x

/* Return whether A is above B, for each element.  */
static inline yo_val_t
yo_gt (yo_kern_t *f, yo_val_t a, yo_val_t b)
{
    return yo_lt (f, b, a);
}
/* clang-format on */

/* Return whether A is above B or equal, for each element.  */
static inline yo_val_t
yo_ge (yo_kern_t *f, yo_val_t a, yo_val_t b)
{
    return yo_le (f, b, a);
}

/* Return V, but at least LOW and at most HIGH.  */
static inline yo_val_t
yo_clamp (yo_kern_t *f, yo_val_t v, yo_val_t low, yo_val_t high)
{
    return yo_min (f, yo_max (f, v, low), high);
}

/* The functions with a list, whose names end in "v", also take it as arguments.
   This is only for C.  yo_sum and its like are short for yo_reduce.  */

#ifndef __cplusplus
#define yo_list(type, ...)                                                     \
    (int)(sizeof ((type[]){ __VA_ARGS__ }) / sizeof (type)) - 1,               \
        (type[]){ __VA_ARGS__ } + 1
#define yo_dims(...) yo_list (int64_t, 0, __VA_ARGS__)
#define yo_vals(...) yo_list (yo_val_t, { 0 }, __VA_ARGS__)

#define yo_bufnew(c, type, ...) yo_bufnewv (c, type, yo_dims (__VA_ARGS__))
#define yo_bufwrap(c, ptr, type, ...)                                          \
    yo_bufwrapv (c, ptr, type, yo_dims (__VA_ARGS__))
#define yo_bufview(b, at, type, ...)                                           \
    yo_bufviewv (b, at, type, yo_dims (__VA_ARGS__))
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
