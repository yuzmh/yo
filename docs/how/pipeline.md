# From Python to machine code

A kernel passes through the same steps whether it comes from Python or from Rust.

```text
Python kernel
  -> Yolang             one trace for each variant
  -> optimized Yolang   the passes of yo-opt
  -> LLVM IR            yo-llvm
  -> machine code       yo-cpu, yo-rocm
  -> launch
```

## 1. Trace

Python runs the body of the kernel once for each variant. Kernels for
[certain sizes](../python/kernels.md#sizes) come from the same trace, where lengths and extents of
the grid become constants. Each operation on a `Value` appends
an instruction to a `Func` of Yolang. Control flow that depends on values of the kernel was
rewritten before, so that loops and conditions are instructions and not Python code; see
[Loops and conditions](../python/flow.md). The trace gives the `yl` text of a variant.

## 2. Optimize

`yo_opt::optimize(f, caps, level)` runs the passes in this order (from `crates/opt/src/pipe.rs`).
The simplifier, which applies the rewrite rules, runs after each pass.

1. **Simplify.** Rules of the catalogs, with the facts of `yo-ana` (bits, ranges, aliasing).
   On a CPU, a product that is the same for a long row is not joined with a sum before.
2. **Version.** If the kernel has boundary checks, a copy without them is made for groups
   that are inside all bounds, and the simplifier runs on it. Groups that are beyond the
   bounds of all their stores do nothing.
3. **Pack.** Narrow elements (less than a byte) are computed in whole words.
4. **Distribute.** Tiles are cut into the work of one group and one thread. Vectors
   transpose a tile in square blocks.
5. **Combine late.** Threads of a subgroup add their own values first, also over a whole loop, and
   combine the sums once.
6. **Jam or unroll.** On a CPU, loops are joined or split so that their running values fit the
   registers. On a GPU, loops that walk along memory are unrolled, so that neighbors are read
   together. LLVM unrolls those with small bodies.
7. **Lower.** Operations that the backend lacks are replaced by sequences that it has. On a
   GPU so are those that LLVM makes worse code for: divisions by constants, products without
   carries, and choices of lanes.

With `Level::None` only the compaction, the distribution of tiles and the lowering run. That is
what the `none` level of a device runs.

## 3. Backend

`yo-llvm` turns the lowered `Func` into an LLVM module with one public function (`yo_llvm::ENTRY`). On
a CPU it runs the grid points of a part of one row, and on a GPU it is what each thread runs. LLVM
then runs its pipeline: O2 for `balanced` and `none`, O3 for `max`. The machine code goes into the
cache on disk. [Backends](backends.md) says how it is loaded and launched.

## Caches

| What                        | Where                                 | Key                                            |
| --------------------------- | ------------------------------------- | ---------------------------------------------- |
| compiled CPU code           | `$XDG_CACHE_HOME/yo/cpu/`             | a hash of the kernel, processor and compiler   |
| compiled GPU code           | `$XDG_CACHE_HOME/yo/rocm/`            | a hash of the kernel, chip and compiler        |
| results of `yo.tune`        | `$XDG_CACHE_HOME/yo/tune/`            | the kernel name, device, level, choices, sizes |
| variants of a Python kernel | memory, until `clear()` of the kernel | types, constants, device and layout            |
| kernels for certain sizes   | memory, 8 for each variant            | the lengths and extents that count             |
| compiled kernels of Rust    | memory of the device                  | the text of the `Func`                         |

If `XDG_CACHE_HOME` is not an absolute path, `$HOME/.cache` takes its place, and without `HOME`
`%LOCALAPPDATA%`. When the folder of compiled code grows above 256 MiB, the oldest files go. A
result of tuning is used again only if it leads to the same kernel as before.
