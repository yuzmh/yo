# Reference

`#include <yo.h>` is the whole interface. The [guide](guide.md) explains the ideas.

## Conventions

- **Results.** A function that returns an `int` returns 0 on success and -1 on errors. The questions
  `yo_idle`, `yo_supports`, `yo_isdyn` and `yo_argisout` return 1 for yes and 0 for no. A few
  functions return a count, a length or a rank, as told below.
- **Pointers.** A function that makes an object returns `NULL` on errors. `yo_error` tells why.
- **Values.** A function that makes a `yo_val_t` returns a value with the id 0 after a mistake. All
  functions accept this value, so there is nothing to check in between.
- **Mistakes in kernels.** A kernel or function remembers its first mistake. `yo_compile` and
  `yo_launch` fail with it. The text begins with the name of the kernel.
- **NULL.** `yo_close`, `yo_buffree` and `yo_fnfree` accept `NULL`. The functions that build a
  kernel, `yo_compile` and `yo_launch` accept a `NULL` kernel and fail. All other pointers to a
  context, buffer or kernel must be valid.
- **Lists.** The functions whose names end in `v` take a count and an array. In C, a macro without
  the `v` takes the elements themselves, as in `yo_load (f, a, i, j)`. The arrays are only read
  during the call.
- **Threads.** Only one thread at a time may use a context and what belongs to it.

`yo_maxrank`, which is 8, is the largest number of dimensions. `yo_api` marks what the library
exports; a program may define it before it includes the header.

## Types of the interface

| Type          | What it is                                                               |
| ------------- | ------------------------------------------------------------------------ |
| `yo_ctx_t`    | an open device, with all that was made for it                            |
| `yo_buf_t`    | memory of a device, with a type and a shape                              |
| `yo_fn_t`     | a kernel, or a function that kernels call                                |
| `yo_val_t`    | a value of a kernel: a struct with one number `id`, where 0 is a mistake |
| `yo_type_t`   | the type of an element, a `uint32_t`                                     |
| `yo_info_t`   | what is known about a device                                             |
| `yo_unop_t`   | an operation with one operand, `yo_op_neg` and so on                     |
| `yo_binop_t`  | an operation with two operands, `yo_op_add` and so on                    |
| `yo_writer_t` | a function of the program that receives bytes                            |

A `yo_val_t` belongs to the `yo_fn_t` that made it. `struct yo_val`, `struct yo_info`,
`enum yo_unop` and `enum yo_binop` are the types behind these names.

## Errors and version

```c
const char *yo_error (void);
unsigned yo_version (void);
```

`yo_error` returns the text of the last error of this thread, or `""` if there was none. A success
does not clear it. The next error overwrites the text, and it must not be freed.

`yo_version` returns the version of the library as `major * 10000 + minor * 100 + patch`, such as
300 for 0.3.0.

## Element types

A `yo_type_t` has a kind in its upper 8 bits and a width in bits in the lower 24. Two types are
equal if the numbers are. 0 is no type.

| Macro or constant                  | Elements                                      |
| ---------------------------------- | --------------------------------------------- |
| `yo_uint (bits)`                   | integers without a sign, from 1 to 128 bits   |
| `yo_sint (bits)`                   | integers with a sign, from 1 to 128 bits      |
| `yo_width (type)`                  | the width of a type in bits                   |
| `yo_bool`                          | 0 or 1; the same as `yo_uint (1)`             |
| `yo_u8` `yo_u16` `yo_u32` `yo_u64` | the common integers without a sign            |
| `yo_i8` `yo_i16` `yo_i32` `yo_i64` | the common integers with a sign               |
| `yo_f16` `yo_f32` `yo_f64`         | floats of IEEE 754                            |
| `yo_bf16`                          | 16 bits with the exponent of `yo_f32`         |
| `yo_f80` `yo_f128`                 | larger floats, which few devices compute with |
| `yo_index`                         | positions: 64 bits with a sign                |

The small floats are `yo_f8e5m2`, `yo_f8e4m3`, `yo_f8e3m4`, `yo_f8e4m3fn`, `yo_f8e5m2fnuz`,
`yo_f8e4m3fnuz`, `yo_f8e4m3b11fnuz`, `yo_f8e8m0fnu`, `yo_f6e3m2fn`, `yo_f6e2m3fn` and `yo_f4e2m1fn`.
[Devices](devices.md#supported-types) tells which types a device can compute with.

### Names and sizes

```c
char *yo_typename (yo_type_t type, char name[16]);
yo_type_t yo_typeby (const char *name);
size_t yo_typesize (yo_type_t type, int64_t count);
```

- `yo_typename` writes the name of a type to `name` and returns `name`. Names are those of the
  constants without `yo_`, such as `"f32"`, and `"u7"` or `"i12"` for other integers. A wrong type
  is `"invalid"`.
- `yo_typeby` returns the type with a name, or 0 if there is none.
- `yo_typesize` returns the bytes that `count` elements take in a buffer, or 0 if the type is wrong,
  the count is 0 or the size is too large.

In memory, an element takes the next power of two of its bits: 17 bits take 32, and 3 bits take 4.
Elements of less than 8 bits are packed, the first one in the lowest bits of a byte.

```c
char name[16];

printf ("%s %zu\n", yo_typename (yo_uint (3), name), yo_typesize (yo_uint (3), 8));
```

## Devices

```c
unsigned yo_count (const char *kind);
yo_ctx_t *yo_openx (const char *name, unsigned threads, unsigned flags);
yo_ctx_t *yo_open (const char *name);
void yo_close (yo_ctx_t *c);
```

- `yo_count` returns the number of devices of the kind `"cpu"` or `"rocm"`. It is 0 for GPUs if ROCm
  or its driver is missing.
- `yo_openx` opens `"cpu"`, `"rocm"` (the first GPU of AMD) or `"rocm:N"` (GPU number `N`, from 0).
  Kernels for a processor use at most `threads` threads, or one for each core if it is 0. `flags` is
  0 or `yo_nocache`, which means that compiled kernels are neither read from nor kept on disk. It
  fails if there is no such device or it cannot be used.
- `yo_open (name)` is `yo_openx (name, 0, 0)`.
- `yo_close` waits for all launches and frees the context with all of its buffers and functions.

```c
yo_ctx_t *two = yo_openx ("cpu", 2, yo_nocache);
```

```c
int yo_sync (yo_ctx_t *c);
int yo_idle (yo_ctx_t *c);
```

`yo_sync` waits for all launches and fails if one of them failed. `yo_idle` returns 1 if all of them
have finished, without waiting. On a processor, a launch has finished when it returns.

```c
const yo_info_t *yo_device (yo_ctx_t *c);
int yo_supports (yo_ctx_t *c, yo_type_t type);
void *yo_queue (yo_ctx_t *c);
```

- `yo_device` returns what is known about the device, valid as long as the context is open.
- `yo_supports` returns 1 if kernels can compute with `type`. Buffers can have all types.
- `yo_queue` returns the `hipStream_t` of a GPU, so that the work of other libraries takes its place
  among the launches, or `NULL` for a processor.

The fields of `yo_info_t` are below. Sizes are in bytes and 0 if they are not known.

| Field               | Meaning                                          |
| ------------------- | ------------------------------------------------ |
| `char name[256]`    | the product                                      |
| `char chip[64]`     | what compilers call it                           |
| `size_t l1, l2, l3` | the caches, of which `l1` is the fastest         |
| `size_t memory`     | the memory of the device                         |
| `uint32_t cores`    | the cores that kernels use, or the compute units |
| `uint32_t vector`   | the bits that one instruction computes at once   |
| `int isgpu`         | 1 for a GPU                                      |

[Devices and memory](devices.md#what-is-known-about-a-device) tells what they are on each device.

```c
size_t yo_memused (yo_ctx_t *c);
void yo_trim (yo_ctx_t *c);
```

`yo_memused` returns the bytes that the buffers and kernels of the context take, together with the
memory that it keeps for later. `yo_trim` gives that kept memory back to the system.

## Buffers

Rows lie one after another without gaps, and the first one is aligned to 64 bytes.

```c
yo_buf_t *yo_bufnewv (yo_ctx_t *c, yo_type_t type, int rank, const int64_t *shape);
yo_buf_t *yo_bufnew (yo_ctx_t *c, yo_type_t type, ...);
```

A new buffer with the `rank` lengths `shape`, from 0 to `yo_maxrank` of them, whose contents can be
anything. It fails for a wrong type, a length below 1, a size that is too large or a lack of memory.
`yo_bufnew` is the macro: `yo_bufnew (c, yo_f32, 256, 512)`, and `yo_bufnew (c, yo_f32)` for one
number.

```c
yo_buf_t *yo_bufwrapv (yo_ctx_t *c, void *ptr, yo_type_t type, int rank, const int64_t *shape);
yo_buf_t *yo_bufwrap (yo_ctx_t *c, void *ptr, yo_type_t type, ...);
```

A buffer for memory of the program, without a copy. The memory stays the property of the program and
must live longer than the buffer. It must be aligned to 64 bytes, and for a GPU it is one of its
addresses. The errors are those of `yo_bufnew`, and a wrong alignment.

```c
_Alignas (64) float memory[16];

yo_buf_t *wrapped = yo_bufwrap (c, memory, yo_f32, 16);
```

```c
yo_buf_t *yo_bufsub (yo_buf_t *b, int64_t first, int64_t count);
```

A buffer for `count` rows of `b` from row `first` on, which shares its memory. It fails if `b` has
no dimension, if the rows are not inside of `b`, or if they do not begin at a multiple of 64 bytes.
Free it before `b`.

```c
yo_buf_t *part = yo_bufsub (b, 16, 8); /* rows 16 to 23 */
```

```c
void yo_buffree (yo_buf_t *b);
```

Free a buffer. Launches that use it still finish.

```c
int yo_bufwrite (yo_buf_t *b, size_t at, const void *from, size_t size);
int yo_bufread (yo_buf_t *b, size_t at, void *to, size_t size);
int yo_bufcopy (yo_buf_t *b, size_t at, yo_buf_t *from, size_t fromat, size_t size);
int yo_buffill (yo_buf_t *b, uint8_t byte);
```

All sizes and offsets are in bytes, and all of these take effect in order with the launches.

- `yo_bufwrite` copies `size` bytes at `from` into `b` from its byte `at` on. `from` can be used
  again when the call returns.
- `yo_bufread` copies `size` bytes of `b` from its byte `at` on to `to`. It waits for the launches
  before it and fails if one of them failed.
- `yo_bufcopy` copies `size` bytes of the buffer `from` from its byte `fromat` on into `b` from its
  byte `at` on. Both buffers belong to one context, and the two parts must not overlap.
- `yo_buffill` sets all bytes of `b` to `byte`.

They fail for a `NULL` pointer and for a part that reaches out of a buffer, and then copy nothing.

```c
void *yo_bufptr (yo_buf_t *b);
void *yo_bufdata (yo_buf_t *b);
yo_ctx_t *yo_bufctx (yo_buf_t *b);
size_t yo_bufsize (yo_buf_t *b);
int64_t yo_bufcount (yo_buf_t *b);
yo_type_t yo_buftype (yo_buf_t *b);
int yo_bufrank (yo_buf_t *b);
int64_t yo_bufdim (yo_buf_t *b, int i);
```

- `yo_bufptr` is the address of the buffer on its device.
- `yo_bufdata` is the address for the program, or `NULL` for a GPU.
- `yo_bufctx` is the context, `yo_bufsize` the size in bytes, and `yo_bufcount` the number of
  elements.
- `yo_buftype`, `yo_bufrank` and `yo_bufdim` are the type, the number of dimensions, and the length
  of dimension `i`, which is -1 if there is none.

## Kernels and functions

```c
yo_fn_t *yo_kernel (yo_ctx_t *c, const char *name);
yo_fn_t *yo_func (yo_ctx_t *c, const char *name);
void yo_fnfree (yo_fn_t *f);
```

- `yo_kernel` returns a new kernel, which stores into its arguments.
- `yo_func` returns a new function, which returns a value and becomes a part of each kernel that
  calls it.
- `yo_fnfree` frees a kernel or function before its context does.

`name` appears in error texts and may be `NULL`.

```c
yo_ctx_t *yo_fnctx (yo_fn_t *f);
const char *yo_fnname (yo_fn_t *f);
int yo_fnargs (yo_fn_t *f);
yo_type_t yo_argtype (yo_fn_t *f, int arg);
int yo_argrank (yo_fn_t *f, int arg);
int64_t yo_argdim (yo_fn_t *f, int arg, int i);
int yo_argisout (yo_fn_t *f, int arg);
```

- `yo_fnctx` is the context, `yo_fnname` the name or `""`, and `yo_fnargs` the number of arguments.
- `yo_argtype`, `yo_argrank` and `yo_argdim` describe argument number `arg`, from 0: its type (0 if
  there is no such argument), its number of dimensions (-1 if there is none), and the length of
  dimension `i` (-1 if there is none).
- `yo_argisout` returns 1 if the function stores into the argument.

### Arguments, variables and constants

```c
yo_val_t yo_argv (yo_fn_t *f, yo_type_t type, int rank, const int64_t *shape);
yo_val_t yo_arg (yo_fn_t *f, yo_type_t type, ...);
```

Add an argument and return it. Arguments come before variables, loops and conditions. It fails for a
wrong type or shape. `yo_arg (f, yo_f32, n, 8)` is a tensor, and `yo_arg (f, yo_f32)` a single
number.

```c
yo_val_t yo_varv (yo_fn_t *f, yo_type_t type, int rank, const int64_t *shape);
yo_val_t yo_var (yo_fn_t *f, yo_type_t type, ...);
```

Add a variable to a kernel: memory for one launch, whose contents can be anything at first. It comes
before the loops that use it. Only kernels have variables.

```c
yo_val_t yo_datav (yo_fn_t *f, const void *data, yo_type_t type, int rank,
                   const int64_t *shape);
yo_val_t yo_data (yo_fn_t *f, const void *data, yo_type_t type, ...);
```

The elements at `data` as a value, laid out as in a buffer. The function takes a copy. All lengths
must be known, and `data` must not be `NULL`.

```c
const float weights[3] = { 0.25f, 0.5f, 0.25f };
yo_val_t w = yo_data (f, weights, yo_f32, 3);
```

### Numbers, axes and lengths

```c
yo_val_t yo_int (yo_fn_t *f, yo_type_t type, int64_t n);
yo_val_t yo_real (yo_fn_t *f, yo_type_t type, double n);
yo_val_t yo_num (yo_fn_t *f, yo_val_t v, double n);
yo_val_t yo_axis (yo_fn_t *f, int64_t n);
int64_t yo_dyn (yo_fn_t *f);
int yo_isdyn (int64_t n);
yo_val_t yo_len (yo_fn_t *f, int64_t n);
```

- `yo_int` is the whole number `n` as a value of `type`. An integer type keeps the lower bits.
- `yo_real` is `n` as a value of a float type. It fails for other types.
- `yo_num` is `n` with the type of `v`. A fraction needs a float type.
- `yo_axis` is a new axis, a position that stands for all numbers from 0 to below `n`. `n` must be
  positive or a dynamic length.
- `yo_dyn` is a new length that only the launch knows, or 0 after a mistake. It works wherever a
  length does, also as `n + 1` or `n - 1`. Only kernels have them, and each must be the length of a
  dimension of an argument.
- `yo_isdyn` returns 1 if `n` is such a length.
- `yo_len` is the length `n` as a position to compute with.

```c
int64_t n = yo_dyn (f);
yo_val_t x = yo_arg (f, yo_f32, n), i = yo_axis (f, n);
yo_val_t last = yo_len (f, n - 1);
```

### Functions

```c
void yo_return (yo_fn_t *f, yo_val_t v);
yo_val_t yo_callv (yo_fn_t *f, yo_fn_t *callee, int count, const yo_val_t *args);
yo_val_t yo_call (yo_fn_t *f, yo_fn_t *callee, ...);
```

`yo_return` sets the result of a function and ends it. It fails for a kernel, for a second result
and for a value that depends on an axis.

`yo_call` returns the result of `callee` for arguments that are values of `f`. Their types and
shapes must be those of the arguments of `callee`, which must be a function of the same context and
not `f`. `callee` cannot change after its first use, and may be freed after the call.

```c
yo_fn_t *half = yo_func (c, "half");
yo_val_t p = yo_arg (half, yo_f32);

yo_return (half, yo_mul (half, p, yo_num (half, p, 0.5)));
```

```c
yo_val_t h = yo_call (f, half, x);
```

### Compiling and launching

```c
int yo_compile (yo_fn_t *f);
int yo_launchv (yo_fn_t *f, int count, yo_buf_t *const *args);
int yo_launch (yo_fn_t *f, ...);
```

`yo_compile` compiles a kernel, or finds it in the cache. A kernel cannot change after this.

`yo_launch` compiles the kernel if that is still to do, and runs it on one buffer for each argument,
in their order. Launches take effect in their order, and a GPU may still work when the call returns.
The call fails if

- the kernel has a mistake, or the device cannot compile it,
- the number of buffers is wrong, or one is `NULL` or belongs to another context,
- a type or shape is not that of the argument, or the dynamic lengths do not agree,
- a position would be out of bounds for these dynamic lengths,
- a buffer that the kernel stores into shares memory with another argument,
- there is not enough memory.

```c
if (yo_launch (f, a, b))
    puts (yo_error ());
```

### Saved kernels and text

```c
typedef int (*yo_writer_t) (void *user, const void *bytes, size_t size);

int yo_fnsave (yo_fn_t *f, yo_writer_t write, void *user);
yo_fn_t *yo_fnload (yo_ctx_t *c, const void *bytes, size_t size);
int yo_fndump (yo_fn_t *f, yo_writer_t write, void *user);
```

A writer gets `size` bytes at `bytes`, one piece after another, and the pointer `user`. It returns 0
to go on, or something else to end the work with an error.

- `yo_fnsave` compiles the kernel if needed and gives its compiled form to `write`.
- `yo_fnload` returns a kernel from such bytes. It fails if they are damaged, or come from another
  version of the library or another kind of device. They contain machine code, so only load what you
  trust.
- `yo_fndump` gives a text that shows the kernel or function to `write`. Its form can change at any
  time. A loaded kernel has no text.

[Devices and memory](devices.md#save-a-kernel) has a complete example.

```c
unsigned yo_fnsteps (yo_fn_t *f);
size_t yo_fntmp (yo_fn_t *f);
```

`yo_fnsteps` is the number of steps of a compiled kernel, which run one after another, and
`yo_fntmp` the bytes that a launch needs besides the buffers. Both are 0 if the kernel is not
compiled. With dynamic lengths, `yo_fntmp` tells about the last launch.

## Loops and conditions

Only kernels have loops and conditions. They contain whole stores. A value computed inside of a
block cannot be used after it.

```c
yo_val_t yo_loop (yo_fn_t *f, int64_t n);
yo_val_t yo_while (yo_fn_t *f, yo_val_t cond, int64_t most);
void yo_endloop (yo_fn_t *f);
void yo_endwhile (yo_fn_t *f, yo_val_t cond);
void yo_if (yo_fn_t *f, yo_val_t cond);
void yo_else (yo_fn_t *f);
void yo_endif (yo_fn_t *f);
```

- `yo_loop` begins a loop of `n` iterations and returns the number of the iteration, a position from
  0 on. `yo_endloop` ends the innermost loop.
- `yo_while` is a loop that ends as soon as `cond` is false, after at most `most` iterations. `cond`
  is a single bool that depends on memory, and is computed again before each iteration.
- `yo_endwhile` ends a loop that was begun with `yo_loop`, which goes on only if the bool `cond` is
  true at the end of an iteration.
- `yo_if` runs what comes up to `yo_else` or `yo_endif` only if the bool `cond` is true, and
  `yo_else` begins the other case. The condition is the same for all indices; `yo_storeif` takes one
  that is not.

A condition is a single `yo_bool` without axes. Errors are a missing or extra end, a second
`yo_else`, and a negative number of iterations.

## Values

Both operands of an operation have one type. They have one shape, too, unless one of them is a
single number.

```c
yo_type_t yo_typeof (yo_fn_t *f, yo_val_t v);
int yo_rank (yo_fn_t *f, yo_val_t v);
int64_t yo_dim (yo_fn_t *f, yo_val_t v, int i);
```

The type of `v` (0 for a mistake), its number of dimensions (-1 for a mistake; a number for each
index of some axes has 0), and the length of dimension `i` (-1 if there is none).

### Operations

```c
yo_val_t yo_unary (yo_fn_t *f, yo_unop_t op, yo_val_t a);
yo_val_t yo_binary (yo_fn_t *f, yo_binop_t op, yo_val_t a, yo_val_t b);
```

Each operation `NAME` of the tables below is the function `yo_NAME (f, a)` or `yo_NAME (f, a, b)`
and the number `yo_op_NAME` for `yo_unary` and `yo_binary`. The macros `yo_unops` and `yo_binops`
expand `x (NAME)` for all of them.

```c
yo_val_t e = yo_exp (f, a);
yo_val_t s = yo_binary (f, yo_op_add, a, e);
```

One operand, `yo_unops`:

| Operations                                        | Types            | Result                                                      |
| ------------------------------------------------- | ---------------- | ----------------------------------------------------------- |
| `neg`, `abs`                                      | integers, floats | the sign turned or removed                                  |
| `not`                                             | integers         | all bits turned                                             |
| `popcount`, `clz`, `ctz`                          | integers         | the number of set bits, of leading zeros, of trailing zeros |
| `floor`, `ceil`, `trunc`                          | floats           | rounded down, up, to zero                                   |
| `round`                                           | floats           | rounded to the nearest whole number, halves to the even one |
| `sqrt`, `rsqrt`, `cbrt`                           | floats           | root, one over the root, cube root                          |
| `exp`, `exp2`, `expm1`                            | floats           | e and 2 to the power, `exp(a) - 1`                          |
| `log`, `log2`, `log10`, `log1p`                   | floats           | logarithms; `log1p` is `log(1 + a)`                         |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`       | floats           | trigonometry                                                |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | floats           | hyperbolic functions                                        |
| `erf`, `erfc`                                     | floats           | error function and its complement                           |
| `isnan`, `isinf`, `isfinite`                      | floats           | a `yo_bool`                                                 |

Two operands, `yo_binops`. Those up to `xor` also work for reductions and updates:

| Operations                 | Types            | Result                                                    |
| -------------------------- | ---------------- | --------------------------------------------------------- |
| `add`, `mul`, `sub`        | integers, floats | integers wrap around                                      |
| `min`, `max`               | integers, floats | the smaller and the larger                                |
| `and`, `or`, `xor`         | integers         | bit by bit                                                |
| `div`, `rem`               | integers, floats | integers round to zero; `rem` has the sign of `a`         |
| `shl`, `shr`               | integers         | shifts; `shr` keeps the sign of signed numbers            |
| `mulhi`                    | integers         | the upper half of the product                             |
| `pow`, `atan2`, `copysign` | floats           | `a` to the power `b`, the angle, `a` with the sign of `b` |
| `eq`, `ne`, `lt`, `le`     | integers, floats | a `yo_bool`; with a NaN only `ne` is true                 |

Division of an integer by zero, a quotient that does not fit, and a shift by the width of the type
or more give results that are not defined.

```c
yo_val_t yo_gt (yo_fn_t *f, yo_val_t a, yo_val_t b);
yo_val_t yo_ge (yo_fn_t *f, yo_val_t a, yo_val_t b);
yo_val_t yo_clamp (yo_fn_t *f, yo_val_t v, yo_val_t low, yo_val_t high);
```

`a > b`, `a >= b`, and `v` limited to at least `low` and at most `high`.

```c
yo_val_t yo_select (yo_fn_t *f, yo_val_t cond, yo_val_t a, yo_val_t b);
yo_val_t yo_fma (yo_fn_t *f, yo_val_t a, yo_val_t b, yo_val_t c);
yo_val_t yo_cast (yo_fn_t *f, yo_val_t v, yo_type_t type);
yo_val_t yo_bitcast (yo_fn_t *f, yo_val_t v, yo_type_t type);
```

- `yo_select` is `a` where the `yo_bool` `cond` is true and `b` elsewhere. `a` and `b` have one
  type.
- `yo_fma` is `a * b + c` for floats, rounded once.
- `yo_cast` converts the number. Floats become integers by rounding to zero, and the result can be
  anything if it does not fit. Integers keep their lower bits, so a cast to `yo_bool` takes the
  lowest bit; compare with 0 instead to test for it.
- `yo_bitcast` keeps the bits and needs a type of the same width, which is not `yo_index`.

```c
yo_val_t wide = yo_cast (f, v, yo_i32);
```

## Loads and stores

```c
yo_val_t yo_loadv (yo_fn_t *f, yo_val_t a, int count, const yo_val_t *at);
yo_val_t yo_load (yo_fn_t *f, yo_val_t a, ...);
```

The element of `a` at the positions `at`, one for each dimension, each of type `yo_index`. `a` is an
argument, a variable or another tensor. With no positions, it is all of `a` as it is now. It fails
for the wrong number of positions, for a position of another type, and for a position that is out of
bounds in all cases.

```c
void yo_storev (yo_fn_t *f, yo_val_t a, yo_val_t v, int count, const yo_val_t *at);
void yo_store (yo_fn_t *f, yo_val_t a, yo_val_t v, ...);
void yo_storeifv (yo_fn_t *f, yo_val_t cond, yo_val_t a, yo_val_t v, int count,
                  const yo_val_t *at);
void yo_storeif (yo_fn_t *f, yo_val_t cond, yo_val_t a, yo_val_t v, ...);
```

Store `v` to the element of `a` at the positions, for all indices of their axes. `a` is an argument
or a variable of a kernel. With no positions, store a tensor or a number to all of `a`. `v` has the
type of `a`, and all of its axes must be in the positions. `yo_storeif` only stores where the bool
`cond` is true.

```c
yo_storeif (f, yo_gt (f, x, yo_num (f, x, 0)), y, x, i);
```

```c
void yo_updatev (yo_fn_t *f, yo_binop_t op, yo_val_t a, yo_val_t v, int count,
                 const yo_val_t *at);
void yo_update (yo_fn_t *f, yo_binop_t op, yo_val_t a, yo_val_t v, ...);
void yo_updateifv (yo_fn_t *f, yo_binop_t op, yo_val_t cond, yo_val_t a, yo_val_t v,
                   int count, const yo_val_t *at);
void yo_updateif (yo_fn_t *f, yo_binop_t op, yo_val_t cond, yo_val_t a, yo_val_t v, ...);
```

Combine the element of `a` with `v` by `op`, which goes up to `yo_op_xor`. Many indices may lead to
one element, which then gets all of them, so `v` may have axes that the positions do not have.
`and`, `or` and `xor` do not exist for floats, and no operation for `yo_index`.

```c
yo_update (f, yo_op_add, bins, yo_int (f, yo_u32, 1), bin);
```

## Bound tensors and reductions

```c
yo_val_t yo_bindv (yo_fn_t *f, yo_val_t v, int count, const yo_val_t *axes);
yo_val_t yo_bind (yo_fn_t *f, yo_val_t v, ...);
```

The tensor whose element at the axes is `v`. All axes that `v` depends on must be named, and `v` is
a number and not a tensor.

```c
yo_val_t squares = yo_bind (f, yo_mul (f, x, x), i);
```

```c
yo_val_t yo_reducev (yo_fn_t *f, yo_binop_t op, yo_val_t v, int count, const yo_val_t *axes);
yo_val_t yo_reduce (yo_fn_t *f, yo_binop_t op, yo_val_t v, ...);
```

`v` combined over the axes by `op`, which goes up to `yo_op_xor`. The restrictions are those of
`yo_update`. The order is not defined. These are short forms:

| Macro                  | Operation   |
| ---------------------- | ----------- |
| `yo_sum (f, v, ...)`   | `yo_op_add` |
| `yo_prod (f, v, ...)`  | `yo_op_mul` |
| `yo_minof (f, v, ...)` | `yo_op_min` |
| `yo_maxof (f, v, ...)` | `yo_op_max` |
| `yo_allof (f, v, ...)` | `yo_op_and` |
| `yo_anyof (f, v, ...)` | `yo_op_or`  |

```c
yo_val_t row = yo_sum (f, yo_load (f, m, i, j), j);
```

## Helper macros

`yo_list`, `yo_dims` and `yo_vals` turn the arguments of a macro into the count and array of a
function with a `v`. The macros above use them. None of the macros with lists exist in C++.
