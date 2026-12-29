# C reference

All names of `yo.h`. The [C guide](index.md) explains them with examples.

```c
#include <yo.h>
```

- A function that returns an `int` returns 0 on success and -1 on errors, unless its meaning below
  says something else. A function that returns a pointer returns `NULL` on errors. The texts are in
  [Errors](errors.md), and so is where `NULL` is allowed.
- A function that returns a `yo_val_t` returns a value with the id 0 after a mistake. All functions
  accept this value.
- A name with `...` is a macro, which takes a list of lengths, values or buffers. It only exists in
  C. The function with a `v` at the end of its name takes the same list as a count and an array.

## Types of the interface

| Name          | What it is                                                                                                                                                                     |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `yo_ctx_t`    | An open device, with all that was made for it.                                                                                                                                 |
| `yo_buf_t`    | Memory of a device, with a type and a shape.                                                                                                                                   |
| `yo_kern_t`   | A kernel, or a function that kernels call.                                                                                                                                     |
| `yo_val_t`    | A value of a kernel. It is `struct yo_val`, with the number `id`, which is 0 for a mistake.                                                                                    |
| `yo_type_t`   | The type of an element, a `uint32_t`.                                                                                                                                          |
| `yo_info_t`   | What is known about a device. It is `struct yo_info`.                                                                                                                          |
| `yo_unop_t`   | `enum yo_unop`: an operation with one operand, such as `yo_op_neg`.                                                                                                            |
| `yo_binop_t`  | `enum yo_binop`: an operation with two operands, such as `yo_op_add`.                                                                                                          |
| `yo_writer_t` | `int (*) (void *user, const void *bytes, size_t size)`: a function of the program that gets bytes, piece by piece. It returns 0 to go on, or else ends the work with an error. |

| Constant     | Meaning                                                                                |
| ------------ | -------------------------------------------------------------------------------------- |
| `yo_maxrank` | 8, the most dimensions of a buffer or a value.                                         |
| `yo_nocache` | A flag of `yo_openx`: neither read nor keep compiled kernels on disk.                  |
| `yo_api`     | Marks what the library exports. A program may define it before it includes the header. |

## Errors and version

| Name         | Signature                     | Meaning                                                                                                                                    |
| ------------ | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `yo_lasterr`   | `const char *yo_lasterr (void)` | The text of the last error of this thread, or `""` if there was none. The next error overwrites it, and a call that succeeds may clear it. |
| `yo_version` | `unsigned yo_version (void)`  | The version of the library, as `major * 10000 + minor * 100 + patch`: 300 for 0.3.0.                                                       |

## Types of elements

The upper 8 bits of a `yo_type_t` are the kind, and the lower 24 the width in bits. 0 is no type.

| Name                                                 | Elements                                               |
| ---------------------------------------------------- | ------------------------------------------------------ |
| `yo_uint (bits)`                                     | Integers without a sign, from 1 to 128 bits.           |
| `yo_sint (bits)`                                     | Integers with a sign, from 1 to 128 bits.              |
| `yo_bool`                                            | 0 or 1, the same as `yo_uint (1)`.                     |
| `yo_u8`, `yo_u16`, `yo_u32`, `yo_u64`                | Integers without a sign.                               |
| `yo_i8`, `yo_i16`, `yo_i32`, `yo_i64`                | Integers with a sign.                                  |
| `yo_f16`, `yo_f32`, `yo_f64`, `yo_f128`              | Floats of IEEE 754.                                    |
| `yo_bf16`                                            | 16 bits, with the exponent of `yo_f32`.                |
| `yo_f80`                                             | The extended floats of x86.                            |
| `yo_index`                                           | Positions: 64 bits with a sign.                        |
| `yo_f8e5m2`, `yo_f8e4m3`, `yo_f8e3m4`                | 8 bits: exponents of 5, 4 and 3 bits, with infinities. |
| `yo_f8e4m3fn`                                        | 8 bits without infinities.                             |
| `yo_f8e5m2fnuz`, `yo_f8e4m3fnuz`, `yo_f8e4m3b11fnuz` | 8 bits without infinities and without a negative zero. |
| `yo_f8e8m0fnu`                                       | 8 bits of exponent: powers of two.                     |
| `yo_f6e3m2fn`, `yo_f6e2m3fn`, `yo_f4e2m1fn`          | 6 and 4 bits, without infinities and NaNs.             |

| Name          | Signature                                            | Meaning                                                                                                                                                                         |
| ------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_width`    | `yo_width (type)`                                    | The width of a type in bits. This is a macro.                                                                                                                                   |
| `yo_typename` | `char *yo_typename (yo_type_t type, char name[16])`  | Writes the name of a type to `name`, and returns `name`. Names are those of the constants without `yo_`, and `"u7"` or `"i12"` for other integers. A wrong type is `"invalid"`. |
| `yo_typeby`   | `yo_type_t yo_typeby (const char *name)`             | The type with a name that `yo_typename` writes, or 0 if there is none. `name` may be `NULL`.                                                                                    |
| `yo_typesize` | `size_t yo_typesize (yo_type_t type, int64_t count)` | The bytes that `count` elements take in a buffer. 0 if the type is wrong, the count is below 1, or the size is above 2^46.                                                      |

[Types and conversions](types.md) has their numbers and how they lie in memory, and [Supported
types](devices.md#supported-types) tells which of them a device computes with.

## Devices

| Name          | Signature                                                                 | Meaning                                                                                                                                                               |
| ------------- | ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_count`    | `unsigned yo_count (const char *kind)`                                    | The number of devices of the kind `"cpu"`, `"rocm"` or `"cuda"`, and 0 for others. It is 0 too if ROCm does not work.                                                           |
| `yo_open`     | `yo_ctx_t *yo_open (const char *name)`                                    | `yo_openx (name, 0, 0)`. This is a macro, also in C++.                                                                                                                |
| `yo_openx`    | `yo_ctx_t *yo_openx (const char *name, unsigned threads, unsigned flags)` | Opens `"cpu"`, `"rocm"`, `"rocm:N"`, `"cuda"` or `"cuda:N"`. Kernels for a processor use at most `threads` threads, or one for each physical core if it is 0. `flags` is 0 or `yo_nocache`. |
| `yo_close`    | `void yo_close (yo_ctx_t *c)`                                             | Waits for all launches, and frees `c` with all of its buffers and functions. `c` may be `NULL`.                                                                       |
| `yo_sync`     | `int yo_sync (yo_ctx_t *c)`                                               | Waits for all launches. It fails if one of them failed.                                                                                                               |
| `yo_idle`     | `int yo_idle (yo_ctx_t *c)`                                               | 1 if all launches have finished, and 0 if not. It does not wait.                                                                                                      |
| `yo_trim`     | `void yo_trim (yo_ctx_t *c)`                                              | Waits, and gives the memory that `c` keeps for later back to the system.                                                                                              |
| `yo_memused`  | `size_t yo_memused (const yo_ctx_t *c)`                                   | The bytes of the buffers and kernels of `c`, and of the memory that it keeps for later.                                                                               |
| `yo_device`   | `const yo_info_t *yo_device (const yo_ctx_t *c)`                          | What is known about the device, for as long as `c` is open.                                                                                                           |
| `yo_supports` | `int yo_supports (yo_ctx_t *c, yo_type_t type)`                           | 1 if kernels can compute with `type`, or at least cast it if it is a small float, and else 0. Buffers can have all types.                                             |
| `yo_queue`    | `void *yo_queue (yo_ctx_t *c)`                                            | The `hipStream_t` or `CUstream` of a GPU, or `NULL` for a processor.                                                                                                  |

The fields of a `yo_info_t`, where sizes are in bytes, and 0 if they are not known:

| Field               | Meaning                                           |
| ------------------- | ------------------------------------------------- |
| `char name[256]`    | The product.                                      |
| `char chip[64]`     | What compilers call it.                           |
| `size_t l1, l2, l3` | The caches. `l1` is the fastest.                  |
| `size_t memory`     | The memory of the device.                         |
| `uint32_t cores`    | The cores that kernels use, or the compute units. |
| `uint32_t vector`   | The bits that one instruction computes at once.   |
| `int isgpu`         | 1 for a GPU, and 0 for a processor.               |

More in [Devices](devices.md).

## Buffers

Rows lie one after another without gaps, and the first one is aligned to 64 bytes. Offsets and sizes
are in bytes. A shape has 0 to `yo_maxrank` lengths, each above 0.

| Name          | Signature                                                                                        | Meaning                                                                                                                                                                 |
| ------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_bufnew`   | `yo_buf_t *yo_bufnew (yo_ctx_t *c, yo_type_t type, ...)`                                         | A new buffer with the lengths `...`. Its contents are undefined.                                                                                                        |
| `yo_bufnewv`  | `yo_buf_t *yo_bufnewv (yo_ctx_t *c, yo_type_t type, int rank, const int64_t *shape)`             | The same with an array of lengths.                                                                                                                                      |
| `yo_bufwrap`  | `yo_buf_t *yo_bufwrap (yo_ctx_t *c, void *ptr, yo_type_t type, ...)`                             | A buffer for the memory `ptr`, which stays yours and has to live longer. It is aligned to 64 bytes. For a GPU, it is one of its addresses.                              |
| `yo_bufwrapv` | `yo_buf_t *yo_bufwrapv (yo_ctx_t *c, void *ptr, yo_type_t type, int rank, const int64_t *shape)` | The same with an array of lengths.                                                                                                                                      |
| `yo_bufsub`   | `yo_buf_t *yo_bufsub (yo_buf_t *b, int64_t first, int64_t count)`                                | A buffer for `count` rows of `b` from row `first` on, which shares its memory. `count` is above 0, and the rows begin at a multiple of 64 bytes. Free it before `b`.    |
| `yo_bufview`  | `yo_buf_t *yo_bufview (yo_buf_t *b, size_t at, yo_type_t type, ...)`                             | A buffer that shares the memory of `b` from its byte `at` on, with another type or the lengths `...`. It lies in `b`, and `at` is a multiple of 64. Free it before `b`. |
| `yo_bufviewv` | `yo_buf_t *yo_bufviewv (yo_buf_t *b, size_t at, yo_type_t type, int rank, const int64_t *shape)` | The same with an array of lengths.                                                                                                                                      |
| `yo_buffree`  | `void yo_buffree (yo_buf_t *b)`                                                                  | Frees `b`. Launches that use it still finish. `b` may be `NULL`.                                                                                                        |
| `yo_bufwrite` | `int yo_bufwrite (yo_buf_t *b, size_t at, const void *from, size_t size)`                        | Copies `size` bytes at `from` into `b`, from its byte `at` on. `from` can be used again when this returns. A GPU may still work.                                        |
| `yo_bufread`  | `int yo_bufread (yo_buf_t *b, size_t at, void *to, size_t size)`                                 | Copies `size` bytes of `b`, from its byte `at` on, to `to`. It waits for the launches before it, and fails if one of them failed.                                       |
| `yo_bufcopy`  | `int yo_bufcopy (yo_buf_t *b, size_t at, yo_buf_t *from, size_t fromat, size_t size)`            | Copies `size` bytes of `from`, from its byte `fromat` on, into `b` from its byte `at` on. Both have one context, and the parts must not overlap.                        |
| `yo_buffill`  | `int yo_buffill (yo_buf_t *b, uint8_t byte)`                                                     | Sets all bytes of `b` to `byte`.                                                                                                                                        |
| `yo_bufptr`   | `void *yo_bufptr (const yo_buf_t *b)`                                                            | The address of `b` on its device.                                                                                                                                       |
| `yo_bufdata`  | `void *yo_bufdata (const yo_buf_t *b)`                                                           | The address of `b` for the program, or `NULL` if it is on a GPU.                                                                                                        |
| `yo_bufctx`   | `yo_ctx_t *yo_bufctx (const yo_buf_t *b)`                                                        | The context of `b`.                                                                                                                                                     |
| `yo_bufsize`  | `size_t yo_bufsize (const yo_buf_t *b)`                                                          | The size in bytes.                                                                                                                                                      |
| `yo_bufcount` | `int64_t yo_bufcount (const yo_buf_t *b)`                                                        | The number of elements.                                                                                                                                                 |
| `yo_buftype`  | `yo_type_t yo_buftype (const yo_buf_t *b)`                                                       | The type of the elements.                                                                                                                                               |
| `yo_bufrank`  | `int yo_bufrank (const yo_buf_t *b)`                                                             | The number of dimensions.                                                                                                                                               |
| `yo_bufdim`   | `int64_t yo_bufdim (const yo_buf_t *b, int i)`                                                   | The length of dimension `i`, or -1 if there is none.                                                                                                                    |

More in [Buffers](buffers.md).

## Kernels

| Name          | Signature                                                | Meaning                                                                                                                                        |
| ------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_kernel`   | `yo_kern_t *yo_kernel (yo_ctx_t *c, const char *name)`   | A new kernel, which stores into its arguments. `name` is copied, is for errors, and may be `NULL`.                                             |
| `yo_func`     | `yo_kern_t *yo_func (yo_ctx_t *c, const char *name)`     | A new function, which returns a value and becomes a part of each kernel that calls it. It has no memory, loops, conditions or dynamic lengths. |
| `yo_kfree`    | `void yo_kfree (yo_kern_t *f)`                           | Frees `f` before its context does. `f` may be `NULL`.                                                                                          |
| `yo_kctx`     | `yo_ctx_t *yo_kctx (const yo_kern_t *f)`                 | The context of `f`.                                                                                                                            |
| `yo_kname`    | `const char *yo_kname (const yo_kern_t *f)`              | The name of `f`, or `""` without one and for a loaded kernel.                                                                                  |
| `yo_kargs`    | `int yo_kargs (const yo_kern_t *f)`                      | The number of arguments.                                                                                                                       |
| `yo_argtype`  | `yo_type_t yo_argtype (const yo_kern_t *f, int arg)`     | The type of argument number `arg`, from 0 on, or 0 if there is none.                                                                           |
| `yo_argrank`  | `int yo_argrank (const yo_kern_t *f, int arg)`           | Its number of dimensions, or -1 if there is no such argument.                                                                                  |
| `yo_argdim`   | `int64_t yo_argdim (const yo_kern_t *f, int arg, int i)` | The length of its dimension `i`, which may be a dynamic one, or -1 if there is none.                                                           |
| `yo_argisout` | `int yo_argisout (const yo_kern_t *f, int arg)`          | 1 if `f` stores into the argument, and 0 if not.                                                                                               |

Arguments, variables and lengths:

| Name       | Signature                                                                         | Meaning                                                                                                                                                                                                            |
| ---------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `yo_arg`   | `yo_val_t yo_arg (yo_kern_t *f, yo_type_t type, ...)`                             | Adds an argument with the lengths `...`, or a single number without them. Arguments come before variables, loops and conditions.                                                                                   |
| `yo_argv`  | `yo_val_t yo_argv (yo_kern_t *f, yo_type_t type, int rank, const int64_t *shape)` | The same with an array of lengths.                                                                                                                                                                                 |
| `yo_var`   | `yo_val_t yo_var (yo_kern_t *f, yo_type_t type, ...)`                             | Adds a variable to a kernel: memory for one launch, whose contents are undefined at first. Variables come before the loops that use them.                                                                          |
| `yo_varv`  | `yo_val_t yo_varv (yo_kern_t *f, yo_type_t type, int rank, const int64_t *shape)` | The same with an array of lengths.                                                                                                                                                                                 |
| `yo_axis`  | `yo_val_t yo_axis (yo_kern_t *f, int64_t n)`                                      | A new axis: a position that stands for all numbers from 0 to below `n`, in any order. `n` is above 0.                                                                                                              |
| `yo_dyn`   | `int64_t yo_dyn (yo_kern_t *f)`                                                   | A new length of the kernel that only the launch knows, or 0 after a mistake. Whole numbers can be added to it. It works in shapes and axes, but not as the number of iterations of a loop. There are at most 1024. |
| `yo_isdyn` | `int yo_isdyn (int64_t n)`                                                        | 1 if `n` is such a length, and 0 if not.                                                                                                                                                                           |
| `yo_len`   | `yo_val_t yo_len (yo_kern_t *f, int64_t n)`                                       | The length `n` as a position.                                                                                                                                                                                      |

Calls of functions:

| Name        | Signature                                                                              | Meaning                                                                                                                                                                                                                                 |
| ----------- | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_return` | `void yo_return (yo_kern_t *f, yo_val_t v)`                                            | Sets the result of the function `f` to `v`, and ends `f`. `v` depends on no axis.                                                                                                                                                       |
| `yo_call`   | `yo_val_t yo_call (yo_kern_t *f, yo_kern_t *callee, ...)`                              | The result of `callee` for values of `f`, which have the types and shapes of its arguments. `callee` cannot change after this, but may be freed. It may be a kernel that only stores into its last argument, which the call leaves out. |
| `yo_callv`  | `yo_val_t yo_callv (yo_kern_t *f, yo_kern_t *callee, int count, const yo_val_t *args)` | The same with an array of values.                                                                                                                                                                                                       |

Compiling, launching and saving:

| Name         | Signature                                                           | Meaning                                                                                                                                                                                                     |
| ------------ | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_compile` | `int yo_compile (yo_kern_t *f)`                                     | Compiles the kernel, or finds it in the cache. `f` cannot change after this. It does nothing if `f` is compiled.                                                                                            |
| `yo_launch`  | `int yo_launch (yo_kern_t *f, ...)`                                 | Runs the kernel on one buffer for each argument, and compiles it before if that is still to do. A GPU may still work after this returns. What the kernel stores into shares no memory with other arguments. |
| `yo_launchv` | `int yo_launchv (yo_kern_t *f, int count, yo_buf_t *const *args)`   | The same with an array of buffers.                                                                                                                                                                          |
| `yo_ksave`   | `int yo_ksave (yo_kern_t *f, yo_writer_t write, void *user)`        | Gives the compiled kernel to `write`, together with `user`. It compiles the kernel if that is still to do.                                                                                                  |
| `yo_kload`   | `yo_kern_t *yo_kload (yo_ctx_t *c, const void *bytes, size_t size)` | The kernel in such bytes. It fails if they are damaged, or from another version of the library or another kind of device. They contain machine code, so only load what you trust.                           |
| `yo_ktext`   | `int yo_ktext (yo_kern_t *f, yo_writer_t write, void *user)`        | Gives a text that shows `f` to `write`. Its form can change at any time. A loaded kernel has none.                                                                                                          |
| `yo_kasm`    | `int yo_kasm (yo_kern_t *f, yo_writer_t write, void *user)`         | Gives the machine code of all steps to `write`, as assembly. This compiles `f` again, which has to be compiled already. A loaded kernel has none.                                                           |
| `yo_ksteps`  | `unsigned yo_ksteps (const yo_kern_t *f)`                           | The number of steps, which run one after another, or 0 if `f` is not compiled. A step in a loop counts once.                                                                                                |
| `yo_ktmp`    | `size_t yo_ktmp (const yo_kern_t *f)`                               | The bytes that a launch needs besides the buffers, or 0 if `f` is not compiled. With dynamic lengths, this is about the last launch, and 0 before the first one.                                            |

More in [Kernels and launches](kernels.md) and [Dynamic lengths](sizes.md).

## Loops and conditions

Only kernels have them. Each condition is one `yo_bool` that depends on no axis.

| Name          | Signature                                                       | Meaning                                                                                                                                                                                                                |
| ------------- | --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_loop`     | `yo_val_t yo_loop (yo_kern_t *f, int64_t n)`                    | Begins a loop that runs `n` times, and returns the number of the iteration, a position from 0 on. `n` is a number from 0 on, or a dynamic length.                                                                      |
| `yo_while`    | `yo_val_t yo_while (yo_kern_t *f, yo_val_t cond, int64_t most)` | The same, but the loop ends as soon as `cond` is false. `cond` depends on memory, and is computed again before each iteration, of which there are at most `most`, a number or a dynamic length. It may not run at all. |
| `yo_endloop`  | `void yo_endloop (yo_kern_t *f)`                                | Ends the innermost loop.                                                                                                                                                                                               |
| `yo_endwhile` | `void yo_endwhile (yo_kern_t *f, yo_val_t cond)`                | Ends the innermost loop, which only goes on if `cond` is true. If `yo_while` began it, both conditions have to hold.                                                                                                   |
| `yo_if`       | `void yo_if (yo_kern_t *f, yo_val_t cond)`                      | Begins steps that only run if `cond` is true.                                                                                                                                                                          |
| `yo_else`     | `void yo_else (yo_kern_t *f)`                                   | Begins the steps that run if it is false.                                                                                                                                                                              |
| `yo_endif`    | `void yo_endif (yo_kern_t *f)`                                  | Ends what `yo_if` began.                                                                                                                                                                                               |

More in [Loops and conditions](loops.md).

## Values

| Name         | Signature                                                                                            | Meaning                                                                                                                                                                                |
| ------------ | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_typeof`  | `yo_type_t yo_typeof (const yo_kern_t *f, yo_val_t v)`                                               | The type of `v`, or 0 for a mistake.                                                                                                                                                   |
| `yo_rank`    | `int yo_rank (const yo_kern_t *f, yo_val_t v)`                                                       | The number of dimensions, or -1 for a mistake. A scalar has none, also if it depends on axes.                                                                                          |
| `yo_dim`     | `int64_t yo_dim (const yo_kern_t *f, yo_val_t v, int i)`                                             | The length of dimension `i`, or -1 if there is none.                                                                                                                                   |
| `yo_axesof`  | `int yo_axesof (const yo_kern_t *f, yo_val_t v, int most, yo_val_t *axes)`                           | The number of axes that `v` depends on, or -1 for a mistake. It writes the first `most` of them to `axes`, in the order in which `yo_axis` made them. A tensor depends on none.        |
| `yo_num`     | `yo_val_t yo_num (yo_kern_t *f, yo_val_t v, double n)`                                               | The number `n` with the type of `v`, as a single number. A fraction, a NaN and a number from 2^63 on need a type of floats.                                                            |
| `yo_int`     | `yo_val_t yo_int (yo_kern_t *f, yo_type_t type, int64_t n)`                                          | The whole number `n` as a value of `type`. It keeps the lowest bits if it does not fit.                                                                                                |
| `yo_real`    | `yo_val_t yo_real (yo_kern_t *f, yo_type_t type, double n)`                                          | The number `n` as a value of `type`, a type of floats.                                                                                                                                 |
| `yo_data`    | `yo_val_t yo_data (yo_kern_t *f, const void *data, yo_type_t type, ...)`                             | A tensor with a copy of the elements at `data`, which lie as in a buffer. Its lengths `...` are known ones.                                                                            |
| `yo_datav`   | `yo_val_t yo_datav (yo_kern_t *f, const void *data, yo_type_t type, int rank, const int64_t *shape)` | The same with an array of lengths.                                                                                                                                                     |
| `yo_cast`    | `yo_val_t yo_cast (yo_kern_t *f, yo_val_t v, yo_type_t type)`                                        | The number `v` as `type`. Floats become integers by rounding to zero, and the result is undefined if it does not fit. Integers keep their lower bits. Others become the nearest float. |
| `yo_bitcast` | `yo_val_t yo_bitcast (yo_kern_t *f, yo_val_t v, yo_type_t type)`                                     | The bits of `v` as a number of `type`, which has the same width. Neither is `yo_index`.                                                                                                |
| `yo_select`  | `yo_val_t yo_select (yo_kern_t *f, yo_val_t cond, yo_val_t a, yo_val_t b)`                           | `a` where the `yo_bool` `cond` is true, and `b` elsewhere. Both are computed. It also works for types that the device cannot compute with.                                             |
| `yo_fma`     | `yo_val_t yo_fma (yo_kern_t *f, yo_val_t a, yo_val_t b, yo_val_t c)`                                 | `a * b + c` for floats, rounded once.                                                                                                                                                  |
| `yo_clamp`   | `yo_val_t yo_clamp (yo_kern_t *f, yo_val_t v, yo_val_t low, yo_val_t high)`                          | `v`, but at least `low` and at most `high`: `yo_min (f, yo_max (f, v, low), high)`.                                                                                                    |
| `yo_bind`    | `yo_val_t yo_bind (yo_kern_t *f, yo_val_t v, ...)`                                                   | The tensor whose element at the axes `...` is the scalar `v`, which depends on no others.                                                                                              |
| `yo_bindv`   | `yo_val_t yo_bindv (yo_kern_t *f, yo_val_t v, int count, const yo_val_t *axes)`                      | The same with an array of axes.                                                                                                                                                        |

More in [Values](values.md).

## Operations

Both operands of an operation have one type. They have one shape, too, unless one of them is a
single number. Each operation `NAME` is the function `yo_NAME`, and the constant `yo_op_NAME`:

| Name        | Signature                                                                  | Meaning                                                                              |
| ----------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `yo_unary`  | `yo_val_t yo_unary (yo_kern_t *f, yo_unop_t op, yo_val_t a)`               | The operation `op` for one operand: `yo_exp (f, a)` is `yo_unary (f, yo_op_exp, a)`. |
| `yo_binary` | `yo_val_t yo_binary (yo_kern_t *f, yo_binop_t op, yo_val_t a, yo_val_t b)` | The operation `op` for two operands.                                                 |
| `yo_unops`  | `yo_unops (x)`                                                             | A macro that expands `x (NAME)` for all operations with one operand.                 |
| `yo_binops` | `yo_binops (x)`                                                            | The same for those with two operands.                                                |

In the next tables, _integers_ are those of any width from 1 to 128 bits, with `yo_bool`, and
_floats_ are those that the device [computes with](devices.md#supported-types). The result has the
type of the operands if nothing else is said, and is NaN if an operand is.

With one operand, as `yo_NAME (f, a)`:

| Name                            | Operands                    | Result                                              | Special values                             |
| ------------------------------- | --------------------------- | --------------------------------------------------- | ------------------------------------------ |
| `yo_neg`                        | integers, floats, positions | `-a`                                                | wraps around: the lowest integer stays     |
| `yo_abs`                        | integers, floats, positions | `a` without its sign                                | wraps around in the same way               |
| `yo_not`                        | integers                    | all bits turned                                     |                                            |
| `yo_popcount`                   | integers                    | the number of set bits                              |                                            |
| `yo_clz`                        | integers                    | the number of zeros above the highest set bit       | the width for 0                            |
| `yo_ctz`                        | integers                    | the number of zeros below the lowest set bit        | the width for 0                            |
| `yo_floor`                      | floats                      | the next whole number below                         | infinities stay                            |
| `yo_ceil`                       | floats                      | the next whole number above                         | -0.2 becomes -0                            |
| `yo_trunc`                      | floats                      | the whole number towards zero                       | -0.2 becomes -0                            |
| `yo_round`                      | floats                      | the nearest whole number, the even one for halves   | 2.5 becomes 2                              |
| `yo_sqrt`                       | floats                      | the root                                            | NaN below 0, and -0 for -0                 |
| `yo_rsqrt`                      | floats                      | one over the root                                   | infinite for 0, NaN below 0                |
| `yo_cbrt`                       | floats                      | the cube root                                       | negative below 0                           |
| `yo_exp`                        | floats                      | e to the power `a`                                  | 0 for -infinity                            |
| `yo_exp2`                       | floats                      | 2 to the power `a`                                  | 0 for -infinity                            |
| `yo_expm1`                      | floats                      | `exp (a) - 1`, exact near 0                         | -1 for -infinity                           |
| `yo_log`                        | floats                      | the logarithm to the base e                         | -infinity for 0, NaN below 0               |
| `yo_log2`                       | floats                      | the logarithm to the base 2                         | the same                                   |
| `yo_log10`                      | floats                      | the logarithm to the base 10                        | the same                                   |
| `yo_log1p`                      | floats                      | `log (1 + a)`, exact near 0                         | -infinity for -1, NaN below -1             |
| `yo_sin`, `yo_cos`, `yo_tan`    | floats                      | of an angle in radians                              | NaN for infinities                         |
| `yo_asin`, `yo_acos`            | floats                      | the angle                                           | NaN outside of -1 to 1                     |
| `yo_atan`                       | floats                      | the angle, from -pi/2 to pi/2                       | -pi/2 and pi/2 for infinities              |
| `yo_sinh`, `yo_cosh`, `yo_tanh` | floats                      | hyperbolic functions                                | `tanh` is -1 and 1 for infinities          |
| `yo_asinh`                      | floats                      | the inverse of `sinh`                               | infinities stay                            |
| `yo_acosh`                      | floats                      | the inverse of `cosh`                               | NaN below 1                                |
| `yo_atanh`                      | floats                      | the inverse of `tanh`                               | infinite for -1 and 1, NaN outside of them |
| `yo_erf`, `yo_erfc`             | floats                      | the error function, and 1 minus it                  | -1 and 1, and 2 and 0, for infinities      |
| `yo_isnan`                      | floats                      | a `yo_bool`: whether `a` is NaN                     |                                            |
| `yo_isinf`                      | floats                      | a `yo_bool`: whether `a` is infinite, with any sign | 0 for NaN                                  |
| `yo_isfinite`                   | floats                      | a `yo_bool`: whether `a` is neither                 | 0 for NaN                                  |

With two operands, as `yo_NAME (f, a, b)`:

| Name                        | Operands                    | Result                                                                  | Special values                                                      |
| --------------------------- | --------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `yo_add`                    | integers, floats, positions | `a + b`                                                                 | integers wrap around                                                |
| `yo_sub`                    | integers, floats, positions | `a - b`                                                                 | integers wrap around                                                |
| `yo_mul`                    | integers, floats, positions | `a * b`                                                                 | integers wrap around                                                |
| `yo_div`                    | integers, floats, positions | `a / b`; integers round to zero                                         | integers by 0 are undefined; floats are infinite, or NaN for 0 by 0 |
| `yo_rem`                    | integers, floats, positions | the rest of `yo_div`, with the sign of `a`                              | integers by 0 are undefined, floats give NaN                        |
| `yo_floordiv`               | integers, floats, positions | `a / b`, rounded down                                                   | as `yo_div`                                                         |
| `yo_mod`                    | integers, floats, positions | the rest of `yo_floordiv`, with the sign of `b`                         | as `yo_rem`                                                         |
| `yo_min`                    | integers, floats, positions | the smaller one                                                         | NaN if one is; -0 is below 0                                        |
| `yo_max`                    | integers, floats, positions | the greater one                                                         | NaN if one is; 0 is above -0                                        |
| `yo_and`, `yo_or`, `yo_xor` | integers                    | bit by bit                                                              |                                                                     |
| `yo_shl`                    | integers                    | `a` shifted to higher bits by `b`                                       | undefined unless `b` is from 0 to below the width                   |
| `yo_shr`                    | integers                    | `a` shifted to lower bits by `b`, with copies of the sign if it has one | the same                                                            |
| `yo_mulhi`                  | integers                    | the upper half of the bits of the product                               |                                                                     |
| `yo_pow`                    | floats                      | `a` to the power `b`                                                    | 1 if `a` is 1 or `b` is 0; NaN for `a` below 0 and a fraction       |
| `yo_atan2`                  | floats                      | the angle of the point with `y = a` and `x = b`, from -pi to pi         | defined for two zeros                                               |
| `yo_copysign`               | floats                      | `a` with the sign of `b`                                                | also for NaN                                                        |
| `yo_eq`                     | integers, floats, positions | a `yo_bool`: `a == b`                                                   | 0 with a NaN; -0 equals 0                                           |
| `yo_ne`                     | integers, floats, positions | a `yo_bool`: `a != b`                                                   | 1 with a NaN                                                        |
| `yo_lt`, `yo_le`            | integers, floats, positions | a `yo_bool`: `a < b`, `a <= b`                                          | 0 with a NaN                                                        |
| `yo_gt`, `yo_ge`            | integers, floats, positions | a `yo_bool`: `a > b`, `a >= b`                                          | 0 with a NaN                                                        |

- `yo_op_add`, `yo_op_mul`, `yo_op_min`, `yo_op_max`, `yo_op_and`, `yo_op_or` and `yo_op_xor` also
  work for reductions and updates.
- `yo_gt` and `yo_ge` are `yo_lt` and `yo_le` with the operands exchanged, and have no constants.
- The lowest integer divided by -1 is undefined too.

More in [Operations](operations.md).

## Loads, stores and updates

`a` is an argument or a variable, and for loads also another tensor. The positions `...` or `at` are
`yo_index`, one for each dimension.

| Name           | Signature                                                                                                               | Meaning                                                                                                                                                                                                                                           |
| -------------- | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_load`      | `yo_val_t yo_load (yo_kern_t *f, yo_val_t a, ...)`                                                                      | The element of `a` at the positions. Without positions, all of `a` as it is now.                                                                                                                                                                  |
| `yo_loadv`     | `yo_val_t yo_loadv (yo_kern_t *f, yo_val_t a, int count, const yo_val_t *at)`                                           | The same with an array of positions.                                                                                                                                                                                                              |
| `yo_store`     | `void yo_store (yo_kern_t *f, yo_val_t a, yo_val_t v, ...)`                                                             | Stores `v` to the element of `a` at the positions, for all indices of their axes, which are all that `v` depends on. Without positions, stores a tensor or a number to all of `a`. If several indices reach one element, one of the values stays. |
| `yo_storev`    | `void yo_storev (yo_kern_t *f, yo_val_t a, yo_val_t v, int count, const yo_val_t *at)`                                  | The same with an array of positions.                                                                                                                                                                                                              |
| `yo_storeif`   | `void yo_storeif (yo_kern_t *f, yo_val_t cond, yo_val_t a, yo_val_t v, ...)`                                            | A store only for the indices where the `yo_bool` `cond` is true.                                                                                                                                                                                  |
| `yo_storeifv`  | `void yo_storeifv (yo_kern_t *f, yo_val_t cond, yo_val_t a, yo_val_t v, int count, const yo_val_t *at)`                 | The same with an array of positions.                                                                                                                                                                                                              |
| `yo_update`    | `void yo_update (yo_kern_t *f, yo_binop_t op, yo_val_t a, yo_val_t v, ...)`                                             | Combines the element of `a` at the positions with `v` by `op`. Many indices may lead to one element, which then gets all of them.                                                                                                                 |
| `yo_updatev`   | `void yo_updatev (yo_kern_t *f, yo_binop_t op, yo_val_t a, yo_val_t v, int count, const yo_val_t *at)`                  | The same with an array of positions.                                                                                                                                                                                                              |
| `yo_updateif`  | `void yo_updateif (yo_kern_t *f, yo_binop_t op, yo_val_t cond, yo_val_t a, yo_val_t v, ...)`                            | An update only for the indices where `cond` is true.                                                                                                                                                                                              |
| `yo_updateifv` | `void yo_updateifv (yo_kern_t *f, yo_binop_t op, yo_val_t cond, yo_val_t a, yo_val_t v, int count, const yo_val_t *at)` | The same with an array of positions.                                                                                                                                                                                                              |

More in [Memory access](memory.md).

## Reductions

The axes `...` are those that the reduction takes away.

| Name         | Signature                                                                                        | Meaning                                                                                                                                                                     |
| ------------ | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yo_reduce`  | `yo_val_t yo_reduce (yo_kern_t *f, yo_binop_t op, yo_val_t v, ...)`                              | The scalar `v` combined over the axes by `op`, in an undefined order. The type stays the same. `and`, `or` and `xor` do not work on floats, and no operation on `yo_index`. |
| `yo_reducev` | `yo_val_t yo_reducev (yo_kern_t *f, yo_binop_t op, yo_val_t v, int count, const yo_val_t *axes)` | The same with an array of axes.                                                                                                                                             |
| `yo_sum`     | `yo_val_t yo_sum (yo_kern_t *f, yo_val_t v, ...)`                                                | The sum, by `yo_op_add`.                                                                                                                                                    |
| `yo_prod`    | `yo_val_t yo_prod (yo_kern_t *f, yo_val_t v, ...)`                                               | The product, by `yo_op_mul`.                                                                                                                                                |
| `yo_minof`   | `yo_val_t yo_minof (yo_kern_t *f, yo_val_t v, ...)`                                              | The least value, by `yo_op_min`.                                                                                                                                            |
| `yo_maxof`   | `yo_val_t yo_maxof (yo_kern_t *f, yo_val_t v, ...)`                                              | The greatest value, by `yo_op_max`.                                                                                                                                         |
| `yo_allof`   | `yo_val_t yo_allof (yo_kern_t *f, yo_val_t v, ...)`                                              | The bits that are set in all values, by `yo_op_and`.                                                                                                                        |
| `yo_anyof`   | `yo_val_t yo_anyof (yo_kern_t *f, yo_val_t v, ...)`                                              | The bits that are set in any value, by `yo_op_or`.                                                                                                                          |

## Helpers of the macros

The macros with `...` use these to make a count and an array of their list:

| Name                  | Meaning                                                                              |
| --------------------- | ------------------------------------------------------------------------------------ |
| `yo_list (type, ...)` | The number of elements after the first one, and a pointer to them, as two arguments. |
| `yo_dims (...)`       | The same for lengths, as `rank` and `shape`.                                         |
| `yo_vals (...)`       | The same for values, as `count` and `at`, `axes` or `args`.                          |
