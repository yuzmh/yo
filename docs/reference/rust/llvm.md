# yo-llvm

Yolang to LLVM IR, through the bindings of LLVR.

- `translate(ctx, func, name)` turns a lowered `Func` into an LLVM module with one public function,
  `ENTRY`. That function runs the grid points of a part of one row.
- `Entry` is the signature of that function. `VERSION` changes with the generated code, so that the cache
  does not use old code.
- `gpu(ctx, func, machine)` does the same for a GPU of AMD, where each thread runs `ENTRY`. `group(func)` tells how
  grid points become threads, as a `Group`.
- `Cache` keeps machine code on disk, for `yo-cpu` and `yo-rocm`. `key(func, tag)` gives the `Key` of a kernel in it.
- `scratch(f)` gives the bytes of scratch memory that `ENTRY` needs for the kernel `f`.

The crate depends on [LLVR](https://github.com/yuzmh/llvr), which Cargo fetches, and on LLVM 23.
