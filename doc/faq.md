# Limits and FAQ

## Limits

- **GPUs of AMD only.** The devices are `cpu`, and `rocm` for GPUs of AMD on Linux.
- **Kernels are traced.** Python runs the body once for each compiled form, not for each call. So
  `print` in it shows up once, and a later change of a Python variable around it has no effect until
  `kernel.clear()`.
- **No Python `if` or `while` on values of a kernel.** They raise `TypeError`. Use `yo.where`,
  `yo.when` and `yo.loop`; see [Loops and conditions](python/flow.md).
- **At most 8 axes**, and no axis of the length 0.
- **The number of results is known.** `x[x > 0]` does not exist, since its length is only known
  later. Use `yo.where`, or a reduction.
- **No gradients, networks or random numbers.** Yo has what is needed to write them.

These are undefined: they can give any result, or stop the process.

- a position out of bounds that comes from the elements of an array, as in `x[places]`. Others are
  checked when the kernel is compiled;
- a division of integers by zero, a shift by the width of the type or more, and a float that does
  not fit into the integer that it becomes;
- a plain store of different values to one element from several positions: one of them stays.

## FAQ

**Which device should I use?** `rocm` for large arrays with much arithmetic, and `cpu` for small
ones: a launch on a GPU costs some microseconds, whatever it computes.

**Why does my kernel compile again?** Another type, shape or constant is another compiled form. Give
numbers that change a type, as in `rate: yo.f32`, and lengths that change a name, as in
`yo.f32["n"]`. See [Parameters](python/params.md).

**Why is the first call slow?** It compiles. Later processes find the code on disk. `compile` does
it ahead; see [Kernels and functions](python/kernels.md#compiling-ahead).

**Why is my time for the GPU so short?** A launch returns before the GPU is done. Call `dev.sync()`
before you stop the clock.

**Do `x[2:5]` and `x.T` share memory with `x`?** No, they are values. `x[2:5] = v` writes to `x`,
and `x.slice(2, 3)` shares memory. See [Tensors](python/tensors.md).

**Can I use Yo without Python?** Yes, the library has an interface in C. See the [C
guide](c/index.md).

**Where are compiled kernels kept?** In `$HOME/.yo`. See [The cache](how/pipeline.md#the-cache).
