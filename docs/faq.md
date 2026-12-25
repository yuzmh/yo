# Limits and FAQ

## Limits

- **GPUs of AMD only.** The devices are `cpu`, `rocm` for GPUs of AMD on Linux, and `ref`, an
  interpreter. There is no backend for other GPUs.
- **One thread per group.** `yl.group(threads=...)` with more needs a GPU. Such kernels cannot use tiles.
- **Kernels are traced.** Python runs the body once for each variant, not for each launch. So
  `print` in it shows up once, and a later change of a Python variable around it has no effect
  until `kernel.clear()`.
- **No early exit.** `return`, `break` and `continue` cannot stand in a loop or condition that
  runs with the kernel. See [Loops and conditions](python/flow.md#limits).

These are undefined on `cpu` and `rocm`: they can give any result, or stop the process.

- an index out of bounds without `boundary=True`;
- an element that one group writes while another reads or writes it, without atomics;
- an integer division by zero, a shift by the width of the type or more, and a wrong `yl.assume`.

`ref` reports all of them but the second.

## FAQ

**Which device should I use?** `cpu` or `rocm` for real work, and `ref` with small arrays while you develop a
kernel.

**Why does my kernel compile again?** A launch that changes a constant, a type, or whether two arrays
overlap or are aligned, needs another variant. `kernel.stats` tells how many there are.
Keep constants fixed and pass the changing values as arguments.

**Why is `level="max"` not faster?** It helps only some kernels; see
[Devices and levels](python/devices.md#levels).

**How do I find the best tile size?** Use [`yo.tune`](python/tuning.md) with arrays of your sizes.

**Why does `x[i]` give a wrong value near the edge?** The index is out of bounds. Use
`boundary=True`, or a mask with `where=`; see [Memory access](python/memory.md).

**Can I use Yo from Rust without Python?** Yes. See the [Rust guide](rust/index.md). The crates
`yo` and `yo-yl` are enough for kernels and arrays.

**Where are compiled kernels kept?** In `$XDG_CACHE_HOME/yo`, or `$HOME/.cache/yo`. See
[Caches](how/pipeline.md#caches).
