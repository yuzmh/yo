# Kernels and launches

A _kernel_ is a function that computes with arrays, and stores into its arguments. A program builds
it from _values_, which stand for elements that are computed when the kernel runs.

```c
_Alignas (64) float x[2][4] = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } };
_Alignas (64) float s[4] = { 10, 20, 30, 40 }, y[2][4];

/* c[i][j] = a[i][j] + b[j] for all i and j.  */
yo_fn_t *f = yo_kernel (c, "shift");
yo_val_t a = yo_arg (f, yo_f32, 2, 4), b = yo_arg (f, yo_f32, 4);
yo_val_t r = yo_arg (f, yo_f32, 2, 4);
yo_val_t i = yo_axis (f, 2), j = yo_axis (f, 4);
yo_val_t v = yo_add (f, yo_load (f, a, i, j), yo_load (f, b, j));

yo_store (f, r, v, i, j);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2, 4),
               yo_bufwrap (c, s, yo_f32, 4), yo_bufwrap (c, y, yo_f32, 2, 4)))
    puts (yo_error ());

assert (y[0][0] == 11 && y[0][3] == 44 && y[1][0] == 15 && y[1][3] == 48);
```

The name of a kernel is for the texts of errors, and may be `NULL`.

## Arguments

`yo_arg (f, type, ...)` adds an argument, and returns it. After the type come the lengths of its
dimensions, from none to 8:

- `yo_arg (f, yo_f32, 2, 4)` is a tensor of 2 rows with 4 elements each. A _tensor_ is an array with
  a type and a shape. The elements of the last dimension lie next to each other.
- `yo_arg (f, yo_f32)` is a single number. A launch gives it as a buffer with one element.

Each length is above 0. Arguments come before all variables, loops and conditions of the kernel. A
number that is the same in all launches is better as a [constant](values.md#numbers), which the
compiler knows.

## Axes

`yo_axis (f, n)` is an axis: it stands for all indices from 0 to `n - 1`. What is computed from an
axis _depends_ on it, and has a value for each index. In the example, `yo_load (f, b, j)` depends on
`j`, and `v` on `i` and `j`.

An axis is not a loop, as its indices have no order. All of them are computed as if at once, and the
compiler decides about the order, the threads and the vectors.

Use one axis for elements that belong together. With two axes of the same length, all indices of the
first one meet all of the second. This makes every pair of two arrays:

```c
_Alignas (64) int32_t x[3] = { 1, 2, 3 }, y[2] = { 10, 20 }, out[3][2];

yo_fn_t *f = yo_kernel (c, "pairs");
yo_val_t a = yo_arg (f, yo_i32, 3), b = yo_arg (f, yo_i32, 2);
yo_val_t r = yo_arg (f, yo_i32, 3, 2);
yo_val_t i = yo_axis (f, 3), j = yo_axis (f, 2);

yo_store (f, r, yo_mul (f, yo_load (f, a, i), yo_load (f, b, j)), i, j);

if (yo_launch (f, yo_bufwrap (c, x, yo_i32, 3), yo_bufwrap (c, y, yo_i32, 2),
               yo_bufwrap (c, out, yo_i32, 3, 2)))
    puts (yo_error ());

assert (out[0][0] == 10 && out[0][1] == 20 && out[2][1] == 60);
```

## Loads and stores

`yo_load (f, a, i, j)` is the element of `a` at the positions `i` and `j`, one for each dimension.
`yo_store (f, a, v, i, j)` stores `v` there, for all indices of the axes. There are two rules:

1. The value has the type of the memory.
2. All axes that the value depends on are in the positions. If one is not, use a
   [reduction](values.md#reductions) or an [update](memory.md#updates).

Stores take effect in the order of the calls. A value that was loaded before a store keeps the old
elements. This also holds for the memory that the store itself changes, so this kernel turns an
array around in its place:

```c
_Alignas (64) float x[5] = { 1, 2, 3, 4, 5 };

yo_fn_t *f = yo_kernel (c, "reverse");
yo_val_t a = yo_arg (f, yo_f32, 5);
yo_val_t i = yo_axis (f, 5);
yo_val_t back = yo_sub (f, yo_num (f, i, 4), i);

yo_store (f, a, yo_load (f, a, back), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 5)))
    puts (yo_error ());

assert (x[0] == 5 && x[2] == 3 && x[4] == 1);
```

Without positions, `yo_store (f, a, v)` stores a tensor of the same shape, or one number, to all of
`a`. More about positions in [Memory access](memory.md).

## Launches

`yo_launch (f, in, out)` runs the kernel on one buffer for each argument, in the order in which the
arguments were added. The launch fails, and `yo_error` tells why, if

- the kernel has a mistake, or the device cannot compile it;
- the number of buffers is wrong, or one is `NULL` or belongs to another context;
- a buffer has another type or shape than its argument;
- a buffer that the kernel stores into shares memory with another argument;
- there is not enough memory.

To work in place, build the kernel with one argument that it loads from and stores to, as `reverse`
does. Two arguments that are only loaded from may be the same buffer.

Launches and copies of a context take effect in their order. On a processor, the kernel has finished
when `yo_launch` returns. A GPU may still work. `yo_bufread` and `yo_sync` wait for it, and also
return the errors that only the GPU finds. More in [Order and
waiting](devices.md#order-and-waiting).

## Compile ahead

The first launch compiles the kernel. `yo_compile` does this alone, which finds mistakes early and
makes the first launch fast. After it, the kernel cannot change.

```c
yo_fn_t *f = yo_kernel (c, "chain");
yo_val_t x = yo_arg (f, yo_f32, 1000), y = yo_arg (f, yo_f32, 1000);
yo_val_t v = yo_mul (f, x, yo_num (f, x, 0.5));

v = yo_add (f, v, yo_num (f, v, 1));
yo_store (f, y, yo_max (f, v, yo_num (f, v, 0)));

if (yo_compile (f))
    puts (yo_error ());

assert (yo_fnsteps (f) == 1 && yo_fntmp (f) == 0);
```

- `yo_fnsteps` is the number of _steps_ of the compiled kernel, which run one after another. The
  three operations here became one step, a single pass over the memory.
- `yo_fntmp` is the number of bytes that a launch needs for results between the steps.

Equal kernels of a context are compiled once. Compiled kernels also stay on disk for the next
process, and can be saved as bytes. More in [Compiled kernels](devices.md#compiled-kernels).

## Functions

`yo_func` begins a _function_, which computes one value from its arguments. `yo_return` sets the
result, and `yo_call` uses the function in a kernel or in another function:

```c
_Alignas (64) float x[2] = { 0, 4 }, y[2] = { 8, 8 };

/* a + t * (b - a)  */
yo_fn_t *mix = yo_func (c, "mix");
yo_val_t a = yo_arg (mix, yo_f32), b = yo_arg (mix, yo_f32);
yo_val_t t = yo_arg (mix, yo_f32);

yo_return (mix, yo_fma (mix, t, yo_sub (mix, b, a), a));

yo_fn_t *f = yo_kernel (c, "blend");
yo_val_t p = yo_arg (f, yo_f32, 2), q = yo_arg (f, yo_f32, 2);
yo_val_t i = yo_axis (f, 2);
yo_val_t v = yo_load (f, p, i), w = yo_load (f, q, i);

yo_store (f, q, yo_call (f, mix, v, w, yo_num (f, v, 0.25)), i);
yo_fnfree (mix);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2), yo_bufwrap (c, y, yo_f32, 2)))
    puts (yo_error ());

assert (y[0] == 2 && y[1] == 5);
```

- The arguments of a function are values, and not memory, so a function cannot store to them.
- Arguments and results can be tensors. A result must not depend on an axis;
  [`yo_bind`](values.md#bound-tensors) makes a tensor of it.
- The values of a call have exactly the types and shapes of the arguments of the function.
- A function becomes a part of its caller, and both are optimized together.
- After its first use, a function cannot change. It may be freed then, as `mix` is here.
- A function cannot call itself, and has no loops, conditions, variables or dynamic lengths.

A function of C that takes the kernel and some values, and calls `yo_add` and so on, does the same
without `yo_func`. It also works for values of several types.

## Look at a kernel

`yo_fnargs`, `yo_argtype`, `yo_argrank`, `yo_argdim` and `yo_argisout` describe the arguments of a
kernel, for programs that launch kernels which they did not build. `yo_fndump` gives a text of the
kernel to a function:

```c
yo_fn_t *f = yo_kernel (c, "copy");
yo_val_t x = yo_arg (f, yo_u8, 7), y = yo_arg (f, yo_u8, 7);

yo_store (f, y, x);

assert (yo_fnargs (f) == 2);
assert (yo_argtype (f, 0) == yo_u8 && yo_argdim (f, 0, 0) == 7);
assert (!yo_argisout (f, 0) && yo_argisout (f, 1));
```

[Environment variables](../how/pipeline.md#look-inside) show what the compiler makes of a kernel.
