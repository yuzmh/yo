# Changes

## 0.3.0

The first version with one interface in C, `yo.h`, and the module `yothon` for Python on top of it.

Interfaces may still change before 1.0, but large changes are not planned. Each one will be listed
here, with what to write instead.

**Python**

- `@yo.kernel` and `@yo.func` turn functions into kernels, with type parameters, dynamic lengths,
  loops and conditions.
- Arrays compute on their own, with the operators and methods of NumPy. Each formula becomes one
  kernel.
- `yo.axes(x)` takes the lengths of an array, and a `@yo.func` returns values that depend on axes.
- `x.at(i - 1, edge="wrap")` reads next to an array, and `yo.until(...)` ends a loop.
- Wheels for Linux contain LLVM and MLIR.

**C**

- One library, and one header with about 230 names.
- Values are numbers, not pointers. A mistake is kept until the kernel is compiled.
- `yo_floordiv` and `yo_mod` round down, `yo_bufview` shows a buffer as another type, `yo_axesof`
  tells which axes a value depends on, and `yo_while` can end with a second condition.

**Devices**

- `cpu`: x86-64 and ARM64. `rocm`: GPUs of AMD on Linux.
