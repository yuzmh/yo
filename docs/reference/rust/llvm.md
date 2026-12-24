# yo-llvm

Yolang to LLVM IR, through the bindings of LLVR.

- `translate(ctx, func, name)` turns a lowered `Func` into an LLVM module with one public function,
  `ENTRY`. That function runs the grid points of a part of one row.
- `Entry` describes the signature of that function. `VERSION` is the version of the generated code, which
  the cache of the CPU backend uses.
- `scratch(f)` gives the bytes of scratch memory that `ENTRY` needs for the kernel `f`.

The crate depends on [LLVR](https://github.com/yuzmh/llvr), which Cargo fetches, and on LLVM 23.
