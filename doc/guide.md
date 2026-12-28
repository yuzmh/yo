# Guide

This guide explains how to write kernels, from the start: no knowledge of compilers or GPUs is
needed. The [cookbook](cookbook.md) has complete kernels to copy, and the [reference](reference.md)
every function.

## The idea

A *kernel* is a small program that computes with arrays, such as a matrix product. With Yo, a program
does not contain its kernels as code. It *describes* them by calls of functions, and Yo makes machine
code from the description while the program runs. So the compiler knows the processor or GPU that is
really there, and it knows all sizes.

There are always two moments:

1. **Building.** `yo_add (f, a, b)` adds nothing yet. It notes that the kernel will add, and returns
   a `yo_val_t` that stands for the result.
2. **Launching.** `yo_launch` runs the finished kernel on memory. The first launch compiles it, and
   all others only run it. So build a kernel once, and launch it often.

These are the types that a program meets:

| Type        | What it is                                                                 |
| ----------- | -------------------------------------------------------------------------- |
| `yo_ctx_t`  | a device with everything that belongs to it                                |
| `yo_fn_t`   | a kernel, or a function that kernels call                                  |
| `yo_val_t`  | a value of a kernel: it says how elements will be computed when it runs    |
| `yo_buf_t`  | memory of the device, with a type and a shape                              |
| `yo_type_t` | the type of an element, such as `yo_f32`                                   |

## A first program

```c
#include <stdio.h>
#include <yo.h>

int
main (void)
{
    float data[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } }, sums[2];

    /* 1. Open a device. */
    yo_ctx_t *c = yo_open ("cpu");

    if (!c)
        return puts (yo_error ()), 1;

    /* 2. Describe the kernel: y[i] = the sum of x[i][j] over all j. */
    yo_fn_t *f = yo_kernel (c, "rows");
    yo_val_t x = yo_arg (f, yo_f32, 2, 3), y = yo_arg (f, yo_f32, 2);
    yo_val_t i = yo_axis (f, 2), j = yo_axis (f, 3);

    yo_store (f, y, yo_sum (f, yo_load (f, x, i, j), j), i);

    /* 3. Give it memory, and run it. */
    yo_buf_t *in = yo_bufnew (c, yo_f32, 2, 3), *out = yo_bufnew (c, yo_f32, 2);

    if (yo_bufwrite (in, 0, data, sizeof data) || yo_launch (f, in, out)
        || yo_bufread (out, 0, sums, sizeof sums))
        return puts (yo_error ()), 1;

    printf ("%g %g\n", sums[0], sums[1]);

    /* 4. Free everything. */
    yo_close (c);

    return 0;
}
```

```text
6 15
```

Functions that return an `int` return **0 on success**. The names without a `v` at the end, such as
`yo_load (f, x, i, j)`, are macros that take lists as they are. The functions behind them, such as
`yo_loadv`, take a count and an array, whose length may only be known at run time.

The rest of the guide uses an open context `c`.

## Contexts and buffers

`yo_open` opens a device: `"cpu"` for the processor, `"rocm"` for the first GPU of AMD, or `"rocm:N"`
for GPU number `N`. A context owns its kernels, buffers and compiled code, and `yo_close` frees all
of it. [Devices and memory](devices.md) has the settings.

A *buffer* is memory of the device. It has a type, which is that of all its elements, and a *shape*,
the length of each dimension. There are 0 to 8 dimensions, and a buffer without dimensions has one
element:

```c
yo_buf_t *matrix = yo_bufnew (c, yo_f32, 2, 3), *number = yo_bufnew (c, yo_f32);
float data[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } }, half = 0.5f;

if (yo_bufwrite (matrix, 0, data, sizeof data)
    || yo_bufwrite (number, 0, &half, sizeof half))
    puts (yo_error ());
```

The elements are in the order of rows without gaps, like those of an array in C: the last dimension
is contiguous. New memory contains anything, so write to a buffer before a kernel reads it. The
offset and size of `yo_bufwrite` and `yo_bufread` are in bytes, and `yo_bufsize` is the size of the
whole buffer. `yo_buffree` frees a buffer early.

## Types

Common types are `yo_i8` to `yo_i64`, `yo_u8` to `yo_u64`, `yo_f16`, `yo_bf16`, `yo_f32`, `yo_f64`
and `yo_bool`. Integers can have any width from 1 to 128 bits, as `yo_sint (7)` or `yo_uint (3)`. The
[reference](reference.md#element-types) has all types, and how they lie in memory. What a device has
no instructions for is an error when the kernel is compiled; `yo_supports` tells this before.

**Types never change by themselves.** Both operands of an operation have the same type, and the
result has it too. `yo_cast` converts numbers, and `yo_bitcast` keeps the bits:

```c
yo_fn_t *f = yo_kernel (c, "scale");
yo_val_t x = yo_arg (f, yo_u8, 100), y = yo_arg (f, yo_f32, 100);
yo_val_t i = yo_axis (f, 100);
yo_val_t v = yo_cast (f, yo_load (f, x, i), yo_f32); /* From 0 to 255. */

yo_store (f, y, yo_div (f, v, yo_num (f, v, 255)), i);
```

- A cast to a smaller integer keeps the lowest bits.
- A cast from a float to an integer rounds to zero. The result is not defined if it does not fit.
- Integers wrap around when a result is too large.

## Numbers

`yo_num (f, v, 3)` is a number with the type of another value, which is what most operations need.
`yo_int (f, yo_i32, 3)` and `yo_real (f, yo_f32, 0.5)` name the type. A number with a fraction needs
a type of floats.

## Operations on whole tensors

An argument of a kernel is a *tensor*: an array with a type and a shape. Operations work on each
element, and take tensors of the same shape:

```c
yo_fn_t *f = yo_kernel (c, "mean");
yo_val_t x = yo_arg (f, yo_f32, 4, 8), y = yo_arg (f, yo_f32, 4, 8);
yo_val_t sum = yo_add (f, x, y);

yo_store (f, y, yo_mul (f, sum, yo_num (f, sum, 0.5))); /* y = (x + y) / 2 */
```

A single number goes with every tensor, as `0.5` here. There is no other way to combine different
shapes: axes say which element belongs to which. The [reference](reference.md#operations) lists all
operations.

## Axes

An *axis* stands for all indices from 0 to its length - 1. `yo_load (f, x, i, j)` is the element of
`x` at the positions `i` and `j`. What is computed from an axis *depends* on it: it has one value for
each index.

```c
yo_fn_t *f = yo_kernel (c, "shift");
yo_val_t x = yo_arg (f, yo_f32, 4, 8), shift = yo_arg (f, yo_f32, 8);
yo_val_t y = yo_arg (f, yo_f32, 4, 8);
yo_val_t i = yo_axis (f, 4), j = yo_axis (f, 8);
yo_val_t v = yo_add (f, yo_load (f, x, i, j), yo_load (f, shift, j));

/* y[i][j] = x[i][j] + shift[j] for all i and j. */
yo_store (f, y, v, i, j);
```

In C, this would be two loops around one line. But an axis is not a loop: it has no order. All indices
are computed as if at once, and the compiler decides about the order, threads and vectors. Use the
same axis for things that go together: with two different axes of the same length, all indices of the
first meet all of the second.

## Positions

A position is any value of the type `yo_index`: an axis, a number such as `yo_int (f, yo_index, 0)`,
something computed from them, the number of an iteration of a loop, or an element of memory after
`yo_cast (f, v, yo_index)`.

```c
yo_fn_t *f = yo_kernel (c, "difference");
yo_val_t x = yo_arg (f, yo_f32, 100), y = yo_arg (f, yo_f32, 99);
yo_val_t i = yo_axis (f, 99);
yo_val_t next = yo_load (f, x, yo_add (f, i, yo_num (f, i, 1)));

/* The difference of neighbors. */
yo_store (f, y, yo_sub (f, next, yo_load (f, x, i)), i);
```

The axis has 99 indices and not 100, so that `i + 1` stays below 100.

!!! warning

    Positions have to be inside of the shape. Yo checks those whose range it knows when the kernel
    is built or launched, and none while the kernel runs. All others that are out of bounds read or
    write other memory.

Positions are numbers too: `yo_cast (f, i, yo_f32)` is the index as a float.

## Reductions

A *reduction* combines a value over all indices of some axes, and takes these axes away. `yo_sum
(f, v, j)` is the most frequent one. The others are `yo_prod`, `yo_minof`, `yo_maxof`, `yo_allof`
and `yo_anyof`, and `yo_reduce` takes the operation, such as `yo_op_xor`.

```c
yo_fn_t *f = yo_kernel (c, "most");
yo_val_t x = yo_arg (f, yo_f32, 8, 4);
yo_val_t most = yo_arg (f, yo_f32, 8), total = yo_arg (f, yo_f32);
yo_val_t i = yo_axis (f, 8), j = yo_axis (f, 4);
yo_val_t v = yo_load (f, x, i, j);

yo_store (f, most, yo_maxof (f, v, j), i); /* For each row. */
yo_store (f, total, yo_sum (f, v, i, j));  /* For all. */
```

The first result still depends on `i`, so it needs a place for each `i`. The second one depends on no
axis, and `total` has no dimensions, so it needs no positions. A reduction is a value like all
others, and can be a part of a larger computation, as in the [softmax](cookbook.md#softmax).

- The order is not defined, so a sum of floats may differ a little between devices and numbers of
  threads.
- The type stays the same, so a sum of many small integers wraps around. Cast them to a wider type
  before the sum.
- Reductions do not work on positions. Cast them to an integer first.

## Stores

`yo_store (f, a, v, i, j)` changes the memory of a kernel. `a` is an argument or variable. Two rules
explain almost all mistakes:

1. The value has the type of the memory.
2. All axes that the value depends on are in the positions. If one is not, it is not clear which
   index to store: use a reduction, or an update.

Stores take effect in the order of the calls. A value that was read before keeps the old elements,
also in a store that writes the memory that it reads:

```c
yo_fn_t *f = yo_kernel (c, "reverse");
yo_val_t x = yo_arg (f, yo_f32, 100);
yo_val_t i = yo_axis (f, 100);
yo_val_t back = yo_sub (f, yo_num (f, i, 99), i);

yo_store (f, x, yo_load (f, x, back), i);
```

If two indices lead to the same element, one of their values stays, and it is not defined which.

To choose for each element, `yo_select (f, cond, a, b)` takes one of two values, and
`yo_storeif (f, cond, a, v, i)` only stores where the condition is true:

```c
yo_fn_t *f = yo_kernel (c, "positive");
yo_val_t x = yo_arg (f, yo_f32, 100);
yo_val_t i = yo_axis (f, 100);
yo_val_t v = yo_load (f, x, i), zero = yo_num (f, v, 0);

/* Replace all negative numbers by 0. */
yo_storeif (f, yo_lt (f, v, zero), x, zero, i);
```

## Updates

`yo_update (f, op, a, v, i)` combines the value with what is there. Any number of indices may lead to
the same element, and none of them gets lost:

```c
yo_fn_t *f = yo_kernel (c, "groups");
yo_val_t group = yo_arg (f, yo_u8, 1000), price = yo_arg (f, yo_f32, 1000);
yo_val_t sums = yo_arg (f, yo_f32, 256);
yo_val_t i = yo_axis (f, 1000);
yo_val_t g = yo_cast (f, yo_load (f, group, i), yo_index);

/* sums[group[i]] += price[i] */
yo_store (f, sums, yo_num (f, sums, 0));
yo_update (f, yo_op_add, sums, yo_load (f, price, i), g);
```

The operations are those of reductions. `yo_updateif` does the same where a condition is true.

## Bound tensors

`yo_bind (f, v, j, i)` is the opposite of `yo_load`: it is the tensor whose element at `j, i` is `v`.
It has to name all axes that `v` depends on. This names an intermediate result, to read it at other
positions:

```c
yo_fn_t *f = yo_kernel (c, "squares");
yo_val_t x = yo_arg (f, yo_f32, 10), y = yo_arg (f, yo_f32, 9);
yo_val_t i = yo_axis (f, 10), j = yo_axis (f, 9);
yo_val_t v = yo_load (f, x, i);
yo_val_t squares = yo_bind (f, yo_mul (f, v, v), i);
yo_val_t next = yo_load (f, squares, yo_add (f, j, yo_num (f, j, 1)));

yo_store (f, y, yo_add (f, yo_load (f, squares, j), next), j);
```

A bound tensor does not have to be in memory: the compiler decides whether it stores the elements or
computes them where they are used.

## Variables and constants

`yo_var` adds memory to a kernel that lives for one launch. Its elements have no certain value before
the first store. Most kernels need no variables, as each value can be used more than once. They are
for loops, and for memory that is changed step by step.

`yo_data` makes a tensor whose elements are known when the kernel is built. The data is copied.

```c
yo_fn_t *f = yo_kernel (c, "smooth");
yo_val_t x = yo_arg (f, yo_f32, 98), y = yo_arg (f, yo_f32, 98);
const float third[3] = { 0.25f, 0.5f, 0.25f };
yo_val_t weights = yo_data (f, third, yo_f32, 3);

/* A copy of x with a zero at both ends. */
yo_val_t wide = yo_var (f, yo_f32, 100);
yo_val_t i = yo_axis (f, 98), l = yo_axis (f, 3);
yo_val_t one = yo_num (f, i, 1);

yo_store (f, wide, yo_num (f, wide, 0));
yo_store (f, wide, yo_load (f, x, i), yo_add (f, i, one));

yo_val_t point = yo_load (f, wide, yo_add (f, i, l));
yo_val_t term = yo_mul (f, point, yo_load (f, weights, l));

yo_store (f, y, yo_sum (f, term, l), i);
```

Arguments come before variables, and neither can be added inside of a loop.

## Loops

A loop runs its iterations one after another. Everything between `yo_loop` and `yo_endloop` belongs to
it. Memory brings a value from one iteration to the next:

```c
yo_fn_t *f = yo_kernel (c, "heat");
yo_val_t heat = yo_arg (f, yo_f32, 100);

yo_loop (f, 1000);

yo_val_t i = yo_axis (f, 98);
yo_val_t mid = yo_add (f, i, yo_num (f, i, 1));
yo_val_t right = yo_add (f, i, yo_num (f, i, 2));
yo_val_t middle = yo_load (f, heat, mid);
yo_val_t sides = yo_add (f, yo_load (f, heat, i), yo_load (f, heat, right));
yo_val_t next = yo_add (f, yo_mul (f, middle, yo_num (f, middle, 0.5)),
                        yo_mul (f, sides, yo_num (f, sides, 0.25)));

yo_store (f, heat, next, mid);
yo_endloop (f);
```

`yo_loop` returns the number of the iteration, which starts with 0 and is a position. Loops can be
inside of others, and `yo_endloop` ends the innermost one. A value that was computed in a loop cannot
be used after it: store it.

Each iteration launches its work again. So it should be a pass over much data, and not a loop over
single elements. For those, use an axis.

A loop of C around the calls works too. It runs while the kernel is built, and adds its body several
times. This is right for a few different steps, as in the [prefix sum](cookbook.md#prefix-sums).

## Conditions

A loop can also go on while something is true, and a block of steps can be left out. Both conditions
are a single `yo_bool` without axes:

```c
yo_fn_t *f = yo_kernel (c, "halve");
yo_val_t x = yo_arg (f, yo_f32, 100), count = yo_arg (f, yo_i32);
yo_val_t i = yo_axis (f, 100);
yo_val_t v = yo_load (f, x, i), one = yo_num (f, v, 1);

yo_store (f, count, yo_int (f, yo_i32, 0));

/* Halve all numbers until none is above 1, but at most 50 times. */
yo_while (f, yo_gt (f, yo_maxof (f, v, i), one), 50);
yo_store (f, x, yo_mul (f, x, yo_num (f, x, 0.5)));
yo_store (f, count, yo_add (f, count, yo_num (f, count, 1)));
yo_endloop (f);

/* Without any halving, all numbers become 1. */
yo_if (f, yo_eq (f, count, yo_num (f, count, 0)));
yo_store (f, x, yo_num (f, x, 1));
yo_endif (f);
```

The condition of `yo_while` is computed again before each iteration, from what the memory in it
contains then. `yo_endwhile (f, cond)` ends a loop that began with `yo_loop` and tests at the end
instead, with values of the iteration. `yo_else` starts the other case of a block.

What does not run costs nothing. But each condition needs a result before the next step can start, so
a launch on a GPU waits for it. To choose for single elements, take `yo_select` or `yo_storeif`.

## Dynamic sizes

All lengths are known numbers unless you ask for something else, and the code for them is the fastest.
If a length changes from launch to launch, `yo_dyn` leaves it open. Then one compiled kernel runs for
buffers of any size:

```c
yo_fn_t *f = yo_kernel (c, "columns");
int64_t n = yo_dyn (f);
yo_val_t x = yo_arg (f, yo_f32, n, 8), y = yo_arg (f, yo_f32, 8);
yo_val_t i = yo_axis (f, n), j = yo_axis (f, 8);
yo_val_t sum = yo_sum (f, yo_load (f, x, i, j), i);
yo_val_t count = yo_cast (f, yo_len (f, n), yo_f32);

/* The mean of each column. */
yo_store (f, y, yo_div (f, sum, count), j);
```

- `n` goes wherever a length goes: into shapes, axes and variables. A constant can be added, as in
  `n - 2`, but there is no other arithmetic with it.
- `yo_len` is the length as a number to compute with.
- Each launch finds `n` in the shapes of its buffers, so an argument has to have it. All places with
  the same `n` need the same length, and the launch fails otherwise.
- `yo_isdyn` tells which lengths are dynamic.

Known and dynamic lengths can be mixed, as here. [Performance](performance.md#known-and-dynamic-sizes)
tells what a dynamic length costs.

## Functions

A function computes one value from others, and kernels and other functions call it:

```c
yo_fn_t *mix = yo_func (c, "mix");
yo_val_t a = yo_arg (mix, yo_f32), b = yo_arg (mix, yo_f32);
yo_val_t t = yo_arg (mix, yo_f32);

yo_return (mix, yo_fma (mix, t, yo_sub (mix, b, a), a)); /* a + t * (b - a) */

yo_fn_t *f = yo_kernel (c, "blend");
yo_val_t x = yo_arg (f, yo_f32, 50), y = yo_arg (f, yo_f32, 50);
yo_val_t i = yo_axis (f, 50);
yo_val_t v = yo_load (f, x, i), w = yo_load (f, y, i);

yo_store (f, y, yo_call (f, mix, v, w, yo_num (f, v, 0.25)), i);
```

The arguments of a function are values and not memory, so there is nothing to store to. They can be
tensors with a shape, and so can the result: `yo_bind` makes one from axes of the function. A result
must not depend on an axis that is not bound. The arguments of a call have exactly the type and shape
of those of the function.

A call costs nothing when the kernel runs, as the compiler optimizes both together. A function cannot
call itself. After its first use, nothing can be added to it, and it may be freed with `yo_fnfree`.

## Launches

`yo_launch (f, in, out)` runs a kernel with one buffer for each argument, in the order in which the
arguments were added. The types and shapes have to be the same.

Launches, reads and writes of a context take effect in their order. The processor has finished when a
launch returns. A GPU may still run, and `yo_bufread` and `yo_sync` wait for it. So a mistake that
only the GPU finds may be the result of these functions.

What a kernel stores into must not share memory with another argument of the same launch. Two
arguments that are only read may be the same buffer. To work in place, build a kernel with one
argument that it reads and writes.

`yo_compile` compiles without a launch, to find mistakes early or to have a fast first launch. Equal
kernels of a context are compiled once, and the [cache on disk](devices.md#compiled-kernels) keeps
them for the next process.

## Errors

A kernel remembers its first mistake, and a value made after a mistake is accepted everywhere. So
there is no need to check each call: `yo_compile` and `yo_launch` fail, and `yo_error` tells the
first mistake of the kernel, with its name.

```c
yo_fn_t *f = yo_kernel (c, "bad");
yo_val_t x = yo_arg (f, yo_f32, 4), i = yo_axis (f, 4);

yo_store (f, x, yo_load (f, x, yo_add (f, i, yo_num (f, i, 1))), i);

if (yo_compile (f))
    puts (yo_error ());
```

```text
bad: 'yo.load' op reaches position 4 of a dimension of length 4
```

Some frequent texts, and what to do:

| Text                                                      | Reason                                  |
| --------------------------------------------------------- | --------------------------------------- |
| two operands have different types; cast one of them       | types never change by themselves         |
| a value has another type than its memory; cast it         | the same for a store                    |
| the value depends on an axis that the place does not have | a reduction or an update is missing     |
| a position needs the type of an index; cast it            | `yo_cast (f, v, yo_index)` is missing   |
| a scalar that depends on axes is used with a tensor       | use `yo_load` for the tensor too        |
| a function cannot change after its first use              | it was called, compiled or launched     |
| this device has no instructions for ...                   | cast to a type that the device has      |

These mistakes are **not** found, and the result is not defined:

- positions out of bounds that depend on data,
- divisions of integers by zero, and quotients that do not fit into their type,
- shifts by the width of the type or more,
- reads of memory before the first store.

`yo_fndump` gives a function as text, to look at what was built. The [environment
variables](compiler.md#environment-variables) show what the compiler makes of it.

## Using yo.h from C++

The header works from C++ too. The macros that take lists, such as `yo_arg`, `yo_load`, `yo_store`,
`yo_sum` and `yo_launch`, do not exist there. Use the functions whose names end in `v`, which take a
count and an array:

```cpp
const int64_t shape[1] = { 4 };
yo_fn_t *f = yo_kernel (c, "twice");
yo_val_t x = yo_argv (f, yo_f32, 1, shape);
yo_val_t i = yo_axis (f, 4);

yo_storev (f, x, yo_mul (f, yo_loadv (f, x, 1, &i), yo_num (f, x, 2)), 1, &i);

yo_buf_t *b = yo_bufnewv (c, yo_f32, 1, shape);

yo_buffill (b, 0);

if (yo_launchv (f, 1, &b))
    puts (yo_error ());
```

## Limits

- Lengths are known when the kernel is built, or come from the shapes of the buffers. They cannot
  depend on what a buffer contains.
- There are at most 8 dimensions, and none of length 0.
- There is no operation for prefix sums or sorting.
- A context has one device. Kernels live at most as long as their context.
