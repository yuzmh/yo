# C guide

The interface for C is one header, `yo.h`, and one library, `libyo`. A program opens a device,
describes a _kernel_ by calls of functions, and launches it on _buffers_, which are memory of the
device. Yo compiles the kernel at its first launch.

This program adds the elements of each row of a matrix:

```c
#include <assert.h>
#include <stdio.h>
#include <yo.h>

int
main (void)
{
    float data[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } }, sums[2];
    yo_ctx_t *c = yo_open ("cpu");

    if (!c)
        return puts (yo_error ()), 1;

    /* y[i] = the sum of x[i][j] over all j.  */
    yo_fn_t *f = yo_kernel (c, "rows");
    yo_val_t x = yo_arg (f, yo_f32, 2, 3), y = yo_arg (f, yo_f32, 2);
    yo_val_t i = yo_axis (f, 2), j = yo_axis (f, 3);

    yo_store (f, y, yo_sum (f, yo_load (f, x, i, j), j), i);

    yo_buf_t *in = yo_bufnew (c, yo_f32, 2, 3), *out = yo_bufnew (c, yo_f32, 2);

    if (yo_bufwrite (in, 0, data, sizeof data) || yo_launch (f, in, out)
        || yo_bufread (out, 0, sums, sizeof sums))
        return puts (yo_error ()), 1;

    assert (sums[0] == 6 && sums[1] == 15);
    yo_close (c);

    return 0;
}
```

Read the steps in order:

1. `yo_open ("cpu")` opens the processor and returns a _context_, to which all later objects belong.
2. `yo_kernel` begins a kernel, and `yo_arg` adds an _argument_, with its type and its shape.
3. `yo_axis` makes an _axis_, which stands for all indices from 0 to below its length.
4. `yo_load`, `yo_sum` and `yo_store` describe the work. They compute nothing yet. Each returns a
   `yo_val_t`, a value that the kernel will have when it runs.
5. `yo_bufnew` makes a buffer. `yo_bufwrite` and `yo_bufread` copy bytes to it and from it.
6. `yo_launch` compiles the kernel, and runs it on one buffer for each argument. Later launches only
   run it, so build a kernel once and launch it often.
7. `yo_close` frees the context, with its kernels and buffers.

## Compile a program

With pkg-config:

```sh
cc program.c $(pkg-config --cflags --libs yo) -o program
```

With CMake:

```cmake
cmake_minimum_required(VERSION 3.25)
project(Example LANGUAGES C)

find_package(Yo 0.3 REQUIRED)
add_executable(program program.c)
target_link_libraries(program PRIVATE Yo::Yo)
```

A program needs a compiler for C99 or later, or for C++. [Install](../install.md) tells how to get
the library, and what to do if it is in another folder.

## Guide

**Kernels**

- [Kernels and launches](kernels.md): arguments, axes, stores, launches, and functions that kernels
  call.
- [Values](values.md): types, numbers, operations, casts, bound tensors and reductions.
- [Memory access](memory.md): positions, conditions, updates, gather and scatter, variables.
- [Loops and conditions](loops.md): steps that repeat, or that may be left out.
- [Dynamic lengths](sizes.md): one kernel for buffers of any length.

**Running**

- [Devices and buffers](devices.md): contexts, copies, memory of the program, slices, threads, HIP
  and saved kernels.

**Kernels to copy**

- [Cookbook](cookbook.md): complete kernels, from a matrix product to random numbers.

The complete list of names is in the [C reference](reference.md).
[Performance](../python/performance.md) tells what makes a kernel fast, and [From calls to machine
code](../how/pipeline.md) what happens to it.

## The examples

The examples of the next pages leave out what they have in common: the includes, `main`, and an open
context `c`. Each block stands alone. They are for a processor, where a kernel can work on an array
of the program without a copy:

```c
_Alignas (64) float x[4] = { 1, 2, 3, 4 };

yo_fn_t *f = yo_kernel (c, "twice");
yo_val_t a = yo_arg (f, yo_f32, 4);

yo_store (f, a, yo_add (f, a, a));

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 4)))
    puts (yo_error ());

assert (x[0] == 2 && x[3] == 8);
```

`yo_bufwrap` makes a buffer of such an array, which has to be aligned to 64 bytes. On a GPU, use
`yo_bufnew` with `yo_bufwrite` and `yo_bufread`, as in the first program. More in [Devices and
buffers](devices.md).

## Errors

A function that returns an `int` returns 0 on success and -1 on errors. A function that returns a
pointer returns `NULL` on errors. `yo_error` is the text of the last error of the thread.

A mistake in a kernel does not have to be checked at each call. It gives a value with the id 0,
which all functions accept, and the kernel remembers its first mistake. `yo_compile` and `yo_launch`
then fail with it:

```c
yo_fn_t *f = yo_kernel (c, "bad");
yo_val_t x = yo_arg (f, yo_f32, 4), i = yo_axis (f, 4);
yo_val_t next = yo_add (f, i, yo_num (f, i, 1));

yo_store (f, x, yo_load (f, x, next), i);

if (yo_compile (f))
    puts (yo_error ());
```

```text
bad: 'yo.load' op reaches position 4 of a dimension of length 4
```

These are frequent texts:

| Text                                                      | What to do                                 |
| --------------------------------------------------------- | ------------------------------------------ |
| two operands have different types; cast one of them       | Types never change alone: use `yo_cast`.   |
| a value has another type than its memory; cast it         | The same, for a store.                     |
| the value depends on an axis that the place does not have | Reduce over the axis, or use `yo_update`.  |
| a position needs the type of an index; cast it            | Use `yo_cast (f, v, yo_index)`.            |
| a scalar that depends on axes is used with a tensor       | Use `yo_load` for the tensor too.          |
| a function cannot change after its first use              | Build another one.                         |
| this device has no instructions for ...                   | Cast to a type that the device has.        |

Some mistakes are not found, and the results are undefined: they can be anything, or the process
stops.

- a position out of bounds that is only known while the kernel runs;
- an integer division by zero, or whose result does not fit into the type;
- a shift by the width of the type or more;
- a load of memory before anything is stored there.

## Ownership

- A context owns all that was made for it. `yo_close` waits for its launches and frees everything.
- `yo_buffree` and `yo_fnfree` free a buffer or a kernel earlier.
- A `yo_val_t` belongs to its kernel, and is never freed. No other kernel can use it.
- Arrays that a function takes, such as shapes and data, are only read during the call. The one
  exception is the memory of `yo_bufwrap`, which has to live longer than the buffer.
- The text of `yo_error` belongs to the thread, until its next error.

## Threads

Only one thread at a time may use a context and what belongs to it. Threads of the program either
have a context each, or share one with a lock. More in [Several
contexts](devices.md#several-contexts-and-threads).

## C++

The header works from C++. The macros that take lists, such as `yo_arg`, `yo_load` and `yo_launch`,
only exist in C. The functions whose names end in `v` take a count and an array instead:

```cpp
const int64_t shape[1] = { 4 };
const float data[4] = { 1, 2, 3, 4 };
float out[4];

yo_fn_t *f = yo_kernel (c, "twice");
yo_val_t x = yo_argv (f, yo_f32, 1, shape);
yo_val_t i = yo_axis (f, 4);
yo_val_t v = yo_loadv (f, x, 1, &i);

yo_storev (f, x, yo_add (f, v, v), 1, &i);

yo_buf_t *b = yo_bufnewv (c, yo_f32, 1, shape);

if (yo_bufwrite (b, 0, data, sizeof data) || yo_launchv (f, 1, &b)
    || yo_bufread (b, 0, out, sizeof out))
    puts (yo_error ());

assert (out[0] == 2 && out[3] == 8);
```

They are also the way to go in C when the number of dimensions is only known while the program runs.

For limits that all interfaces share, see [Limits and FAQ](../faq.md).
