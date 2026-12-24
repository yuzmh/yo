# Limits and FAQ

## Limits

- **One CPU backend and the reference interpreter.** Devices are `ref` and `cpu`. There is no GPU
  backend at present.
- **Groups of one thread on `ref` and `cpu`.** A kernel with `yl.group(threads=...)` needs a device with
  that many threads per group, which `dev.max_threads` tells. Those devices have 1 today, so such a
  kernel runs there only with one thread.
- **No tiles in kernels with threads.** Use scalars and vectors there.
- **Bounds are not checked unless you ask.** An index outside of an array without `boundary=True` is
  undefined. The reference device finds most of these; `cpu` runs them without a check.
- **Integer division by zero, shifts by the width or more, and a wrong `yl.assume` are undefined.**
- **A race is undefined.** Two groups that write the same element without atomics, one of them
  writing, give undefined results.
- **Kernels are traced, not run.** A Python effect in the body runs once per variant, not once per
  launch. Changing a Python variable after the compile does not change the kernel until
  `add.clear()`.
- **Control flow in kernels** has to be one of the forms of [Loops and conditions](python/flow.md).
  `return` and `break` in a condition of the kernel are errors.
- **Narrow types** of less than a byte have packed memory; a slice has to start at a multiple of 32
  bits.
- **NumPy is optional.** Arrays of lists and of buffers work without it.

## FAQ

**Which device should I use?** `cpu` for real work, and `ref` while you develop a kernel, because it
reports the mistakes that `cpu` would hide.

**Why does my kernel compile again?** A launch that changes a constant, a type, or whether two arrays
overlap, or whether they are aligned, is another variant. `kernel.stats` tells how many there are.
Keep constants fixed and pass the changing values as arguments.

**Why is `level="max"` not faster?** O3 is slower to compile, and it helps only some kernels. Measure
it with your kernel; see [Devices and levels](python/devices.md).

**How do I find the best tile size?** Use [`yo.tune`](python/tuning.md) with arrays of your sizes.

**Why does `x[i]` give a wrong value near the edge?** An access outside of the array is undefined
without `boundary=True`. Use the boundary option, or a mask with `where=`.

**Can I use Yo from Rust without Python?** Yes. See the [Rust guide](rust/index.md). The crates
`yo` and `yo-yl` are enough for kernels and arrays.

**Where are compiled kernels kept?** In `$XDG_CACHE_HOME/yo`, or `$HOME/.cache/yo`. See
[How it works](how/pipeline.md).

**Does Yo need the GPU?** No. Yo runs on the CPU and on the reference interpreter.
