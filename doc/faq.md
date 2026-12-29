# Limits and FAQ

## Limits

- **`cuda` is new.** It was tested with all kernels of the tests, but only with a driver that does
  not run them. Please [report](https://github.com/yuzmh/yo/issues) what goes wrong on a real GPU.
- **Kernels are traced.** Python runs the body once for each compiled form, not for each call. So
  `print` in it shows up once, and a later change of a Python variable around it has no effect until
  `kernel.clear()`.
- **No Python `if` or `while` on values of a kernel.** They raise `TypeError`. Use `yo.where`,
  `yo.when`, `yo.loop` and `yo.until`; see [Loops and conditions](python/flow.md).
- **No `break` in a `yo.loop`.** Use `yo.until`.
- **Known lengths for some functions.** Sorting and scans do not take [dynamic
  lengths](python/params.md#dynamic-lengths).
- **At most 8 axes**, and no axis of the length 0.
- **The number of results is known.** `x[x > 0]` does not exist, since its length is only known
  later. Use `yo.where`, or a reduction.
- **The interface may still change** until the stable version, but large changes are not expected.
- **No gradients, networks or random numbers.** Yo has what is needed to write them.

These are undefined: they can give any result, or stop the process.

- a position out of bounds that comes from the elements of an array, as in `x[places]`. Others are
  checked when the kernel is compiled;
- a division of integers by zero, a shift by the width of the type or more, and a float that does
  not fit into the integer that it becomes;
- a plain store of different values to one element from several positions: one of them stays.

## FAQ

**Which device should I use?** A GPU for large arrays with much arithmetic, and `cpu` for small
ones: a launch on a GPU costs some microseconds, whatever it computes.

**Why does my kernel compile again?** Another type, shape or constant is another compiled form. Give
numbers that change a type, as in `rate: yo.f32`, and lengths that change a name, as in
`yo.f32["n"]`. See [Parameters](python/params.md).

**Why is the first call slow?** It compiles. Later processes find the code on disk. `compile` does
it ahead; see [Kernels](python/kernels.md#compiling-ahead).

**Why is my time for the GPU so short?** A launch returns before the GPU is done. Call `dev.sync()`
before you stop the clock.

**Do `x[2:5]` and `x.T` share memory with `x`?** No, they are values. `x[2:5] = v` writes to `x`,
and a [view](python/arrays.md#views) saves the copy.

**Why does my write not show in the array that I took a view of?** All arrays are values, so each
one keeps its elements. Write to a part with `x[16:24] = v`, or give the whole array to the kernel.

**Can I change an array of NumPy in place?** Yes, if it begins at a multiple of 64 bytes: see
[Memory of others](python/arrays.md#memory-of-others).

**Why is `a * b` of two `i8` arrays wrong?** The result is an `i8` and wraps around. Convert first,
as in `yo.i32(a) * yo.i32(b)`. See [Types](python/types.md#overflow).

**Do results differ between devices?** The last digits of floats can: sums are added in another
order, and functions such as `exp` have another code. Integers are the same.

**Is a device safe to use from several threads?** In Python, yes: they take turns. In C, only one
thread at a time may use a context; see [Threads](c/threads.md).

**How do I remove Yo's files?** Delete `$HOME/.yo`, and uninstall the package.

**Can I use Yo without Python?** Yes, the library has an interface in C. See the [C
guide](c/index.md).

**Where are compiled kernels kept?** In `$HOME/.yo`, up to 512 MiB. See
[Caches](how/pipeline.md#caches).
