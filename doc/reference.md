# Reference

`#include <yopi.h>` includes the whole interface. The parts are grouped like the headers, whose
comments are the exact description.

- Functions that return `int` return 0, or -1 on errors.
- Functions that return a pointer return `NULL` on errors.
- [`yo_error`](#contexts-and-errors) has the text of the error.

## Element types

Header `yo-type.h`. See [Operations and types](guide/types.md).

| Name                                              | Meaning                                                              |
| ------------------------------------------------- | -------------------------------------------------------------------- |
| `yo_dtype`                                        | the type of an element: the kind in the upper 8 bits, and the width in the lower 24 |
| `YO_BOOL`                                         | `YO_U(1)`                                                            |
| `YO_U8`, `YO_U16`, `YO_U32`, `YO_U64`             | integers without a sign                                              |
| `YO_I8`, `YO_I16`, `YO_I32`, `YO_I64`             | integers with a sign                                                 |
| `YO_U(n)`, `YO_I(n)`                              | integers of `n` bits, from 1 to 128                                  |
| `YO_F16`, `YO_F32`, `YO_F64`                      | floats of IEEE 754                                                   |
| `YO_BF16`                                         | floats of 16 bits with the exponent of `YO_F32`                      |
| `YO_INDEX`                                        | axes and positions: 64 bits with a sign                              |
| `YO_DTYPE(kind, bits)`                            | a type from its parts                                                |
| `YO_KINDOF(t)`, `YO_BITSOF(t)`                    | the parts of a type                                                  |
| `enum yo_kind`                                    | `YO_KIND_UINT`, `YO_KIND_INT`, `YO_KIND_FLOAT`, `YO_KIND_BFLOAT`, `YO_KIND_INDEX` |

| Name                 | Meaning                                                                       |
| -------------------- | ----------------------------------------------------------------------------- |
| `YO_SHAPE(m, n, ...)` | a shape, as the two arguments "number of dimensions, dimensions"             |
| `YO_SCALAR`          | the shape of a single element, without dimensions                             |
| `YO_MAXRANK`         | the most dimensions of a tensor: 8                                            |

| Opaque type | Meaning                                                                 |
| ----------- | ----------------------------------------------------------------------- |
| `yo_ctx`    | a device with everything that belongs to it                             |
| `yo_def`    | a function on symbolic values                                           |
| `yo_kern`   | a definition that stores into its arguments and can be launched         |
| `yo_ten`    | a symbolic value: a tensor, or a scalar that may depend on axes         |
| `yo_buf`    | memory of a device                                                      |

## Contexts and errors

Header `yo-ctx.h`. See [Contexts](guide/index.md#contexts) and [Errors](guide/errors.md).

| Function                           | Meaning                                                               |
| ---------------------------------- | --------------------------------------------------------------------- |
| `yo_ctx *yo_open(const char *name)` | open the device `"cpu"`, `"rocm"` or `"rocm:N"`                      |
| `void yo_close(yo_ctx *c)`         | wait for all launches, and free `c` with everything that belongs to it |
| `const char *yo_error(void)`       | the text of the last error of this thread, or `""`                    |

## Definitions and kernels

Header `yo-def.h`. See [Definitions and kernels](guide/kernels.md) and [Loops](guide/loops.md).

| Function                                                                                | Meaning                                             |
| --------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `yo_def *yo_newdef(yo_ctx *c)`                                                          | begin a definition                                  |
| `yo_kern *yo_newkern(yo_ctx *c)`                                                        | begin a kernel                                      |
| `yo_ten *yo_arg(yo_def *d, yo_dtype t, int rank, const int64_t *shape)`                 | add an argument                                     |
| `yo_ten *yo_var(yo_kern *k, yo_dtype t, int rank, const int64_t *shape)`                | add memory that lives for one launch                |
| `yo_ten *yo_const(yo_def *d, yo_dtype t, int rank, const int64_t *shape, const void *data)` | add a tensor with the elements `data`, which are copied |
| `yo_ten *yo_axis(yo_def *d, int64_t n)`                                                 | a new axis with the indices from 0 to `n - 1`       |
| `yo_ten *yo_for(yo_kern *k, int64_t n)`                                                 | begin a loop, and return the number of the iteration |
| `void yo_end(yo_kern *k)`                                                               | end the innermost loop                              |
| `void yo_ret(yo_def *d, yo_ten *v)`                                                     | make `v` the result of a definition                 |
| `yo_ten *yo_calln(yo_def *d, int n, yo_ten *const *args)`                               | the result of `d` for `n` arguments                 |

| Macro                  | Meaning                                                      |
| ---------------------- | ------------------------------------------------------------ |
| `yo_call(d, a, b, ...)` | `yo_calln` with the arguments as a list                     |
| `YO_TENS(a, b, ...)`   | a list of values, as the two arguments "number, values"      |

## Operations

Header `yo-op.h`. See [Values and axes](guide/axes.md), [Operations and types](guide/types.md),
[Reductions](guide/reductions.md) and [Stores and updates](guide/stores.md).

| Function                                                                          | Meaning                                                        |
| --------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `yo_ten *yo_unary(enum yo_un op, yo_ten *a)`                                      | `op` of `a`                                                    |
| `yo_ten *yo_binary(enum yo_bin op, yo_ten *a, yo_ten *b)`                         | `a op b`                                                       |
| `yo_ten *yo_select(yo_ten *c, yo_ten *a, yo_ten *b)`                              | `a` where `c` is true, and `b` elsewhere                       |
| `yo_ten *yo_cast(yo_ten *a, yo_dtype t)`                                          | the number `a` in the type `t`                                 |
| `yo_ten *yo_bits(yo_ten *a, yo_dtype t)`                                          | the bits of `a` as the type `t` of the same width              |
| `yo_ten *yo_int(yo_ten *like, int64_t v)`                                         | the number `v` in the type of `like`                           |
| `yo_ten *yo_float(yo_ten *like, double v)`                                        | the same, for types of floats                                  |
| `yo_ten *yo_atn(yo_ten *a, int n, yo_ten *const *idx)`                            | the element of `a` at `n` positions                            |
| `yo_ten *yo_bindn(yo_ten *v, int n, yo_ten *const *axes)`                         | the tensor whose element at `n` axes is `v`                    |
| `yo_ten *yo_reducen(enum yo_bin op, yo_ten *v, int n, yo_ten *const *axes)`       | `v` combined over `n` axes                                     |
| `void yo_store(yo_ten *a, yo_ten *v)`                                             | store `v` into memory or an element of it                      |
| `void yo_update(enum yo_bin op, yo_ten *a, yo_ten *v)`                            | combine an element of memory with `v`, for all indices         |
| `yo_dtype yo_typeof(const yo_ten *a)`                                             | the type of the elements, or 0 for `NULL`                      |
| `int yo_rank(const yo_ten *a)`                                                    | the number of dimensions, or -1 for `NULL`                     |
| `int64_t yo_dim(const yo_ten *a, int i)`                                          | the length of dimension `i`, or -1 if there is none            |

| Macro                         | Meaning                                   |
| ----------------------------- | ----------------------------------------- |
| `yo_at(a, i, j, ...)`         | `yo_atn` with the positions as a list     |
| `yo_bind(v, i, j, ...)`       | `yo_bindn` with the axes as a list        |
| `yo_reduce(op, v, k, ...)`    | `yo_reducen` with the axes as a list      |

### One operand

Each function takes `yo_ten *a`, and is `yo_unary` with the operation next to it.

| Function    | `enum yo_un` | Types    | Result                                               |
| ----------- | ------------ | -------- | ---------------------------------------------------- |
| `yo_neg`    | `YO_NEG`     | all      | the negative number                                  |
| `yo_not`    | `YO_NOT`     | integers | all bits inverted                                    |
| `yo_abs`    | `YO_ABS`     | all      | the absolute value                                   |
| `yo_popcnt` | `YO_POPCNT`  | integers | the number of bits that are 1                        |
| `yo_sqrt`   | `YO_SQRT`    | floats   | the square root                                      |
| `yo_exp`    | `YO_EXP`     | floats   | the power of e                                       |
| `yo_log`    | `YO_LOG`     | floats   | the natural logarithm                                |
| `yo_sin`    | `YO_SIN`     | floats   | the sine                                             |
| `yo_cos`    | `YO_COS`     | floats   | the cosine                                           |
| `yo_tanh`   | `YO_TANH`    | floats   | the hyperbolic tangent                               |
| `yo_floor`  | `YO_FLOOR`   | floats   | the next integer that is not larger                  |
| `yo_ceil`   | `YO_CEIL`    | floats   | the next integer that is not smaller                 |
| `yo_round`  | `YO_ROUND`   | floats   | the nearest integer, and the even one of two         |

### Two operands

Each function takes `yo_ten *a, yo_ten *b`, and is `yo_binary` with the operation next to it. Those
with a mark in the column R also work with `yo_reduce` and `yo_update`, but not for `YO_INDEX`.

| Function | `enum yo_bin` | R   | Types    | Result                                                    |
| -------- | ------------- | --- | -------- | --------------------------------------------------------- |
| `yo_add` | `YO_ADD`      | R   | all      | the sum                                                   |
| `yo_mul` | `YO_MUL`      | R   | all      | the product                                               |
| `yo_min` | `YO_MIN`      | R   | all      | the smaller one, or NaN if an operand is NaN              |
| `yo_max` | `YO_MAX`      | R   | all      | the larger one, or NaN if an operand is NaN               |
| `yo_and` | `YO_AND`      | R   | integers | the bits that both have                                   |
| `yo_or`  | `YO_OR`       | R   | integers | the bits that one of them has                             |
| `yo_xor` | `YO_XOR`      | R   | integers | the bits that differ                                      |
| `yo_sub` | `YO_SUB`      |     | all      | the difference                                            |
| `yo_div` | `YO_DIV`      |     | all      | the quotient, which rounds to zero for integers           |
| `yo_rem` | `YO_REM`      |     | all      | the remainder, with the sign of `a`                       |
| `yo_shl` | `YO_SHL`      |     | integers | `a` shifted left by `b`, which is below the width         |
| `yo_shr` | `YO_SHR`      |     | integers | `a` shifted right; copies the sign bit of signed integers |
| `yo_eq`  | `YO_EQ`       |     | all      | `YO_BOOL`: `a` is equal to `b`                            |
| `yo_ne`  | `YO_NE`       |     | all      | `YO_BOOL`: they are not equal                             |
| `yo_lt`  | `YO_LT`       |     | all      | `YO_BOOL`: `a` is less than `b`                           |
| `yo_le`  | `YO_LE`       |     | all      | `YO_BOOL`: `a` is less than or equal to `b`               |
| `yo_gt`  | `YO_LT`       |     | all      | `yo_lt` with exchanged operands                           |
| `yo_ge`  | `YO_LE`       |     | all      | `yo_le` with exchanged operands                           |

## Buffers

Header `yo-buf.h`. See [Buffers](guide/buffers.md#buffers).

| Function                                                                   | Meaning                                                        |
| -------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `yo_buf *yo_newbuf(yo_ctx *c, yo_dtype t, int rank, const int64_t *shape)` | new memory, whose elements have no certain value               |
| `void yo_freebuf(yo_buf *b)`                                               | free `b`; launches that use it still finish                    |
| `int yo_write(yo_buf *b, const void *src)`                                 | copy `yo_size(b)` bytes to `b`                                 |
| `int yo_read(yo_buf *b, void *dst)`                                        | wait for the launches so far, and copy `yo_size(b)` bytes from `b` |
| `size_t yo_size(const yo_buf *b)`                                          | the size in bytes                                              |
| `void *yo_ptr(yo_buf *b)`                                                  | the memory, or `NULL` if the host cannot access it             |

## Compilation and launches

Header `yo-run.h`. See [Launches](guide/buffers.md#launches).

| Function                                                  | Meaning                                                   |
| --------------------------------------------------------- | --------------------------------------------------------- |
| `int yo_compile(yo_kern *k)`                              | compile `k`, or find it in the caches                     |
| `int yo_launchn(yo_kern *k, int n, yo_buf *const *args)`  | run `k` with `n` buffers, one for each argument           |
| `int yo_wait(yo_ctx *c)`                                  | wait until all launches have finished                     |

| Macro                    | Meaning                                                    |
| ------------------------ | ---------------------------------------------------------- |
| `yo_launch(k, x, y, ...)` | `yo_launchn` with the buffers as a list                   |
| `YO_BUFS(x, y, ...)`     | a list of buffers, as the two arguments "number, buffers"  |

## Version and attributes

`yopi.h` has the version of the interface in `YO_MAJOR` and `YO_MINOR`.

`yo-attr.h` has macros for attributes of compilers. They expand to nothing if the compiler lacks
the attribute. Programs do not need them.

| Macro                          | Meaning                                                                    |
| ------------------------------ | -------------------------------------------------------------------------- |
| `YO_HAS(x)`                    | whether the compiler knows the GNU attribute `x`                           |
| `YO_BEGIN`, `YO_END`           | C linkage for the declarations in between                                  |
| `YO_RESTRICT`                  | a pointer that no other pointer in scope aliases                           |
| `YO_INLINE`                    | a small function in a header, which is always inlined                      |
| `YO_API`                       | a symbol that the shared library exports                                   |
| `YO_CHECK`                     | a result that the caller has to use                                        |
| `YO_PURE`, `YO_CONST`          | a function without effects; with `YO_CONST` it depends on its arguments only |
| `YO_COLD`                      | a function that rarely runs                                                |
| `YO_PRINTF(f, a)`              | a function with a format like `printf`                                     |
| `YO_ALIGN(n)`                  | the alignment of an object                                                 |
| `YO_LIKELY(x)`, `YO_UNLIKELY(x)` | the likely or unlikely outcome of a condition                            |
