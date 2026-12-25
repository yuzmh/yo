# Python guide

A kernel is a Python function with the decorator `@yl.kernel`. Python traces its body once
for each variant, which is a combination of the types, the constants, the device and the
layout of the arrays. The trace is Yolang, which Yo optimizes and compiles. The guide
goes through the language in the order that you need it:

1. [Kernels and launches](kernels.md): the decorator, the grid, variants and compiling ahead.
2. [Parameters](params.md): arrays, numbers, constants, and their checks.
3. [Type parameters](generics.md): kernels that are generic over types.
4. [Types and conversions](types.md): the types of values, and how they combine.
5. [Tiles and broadcasting](tiles.md): work on whole groups of elements at once.
6. [Reductions and scans](reductions.md): combining the elements of a tile.
7. [Loops and conditions](flow.md): run-time control flow, and helpers with `@yl.func`.
8. [Memory access](memory.md): indices, boundaries, masks and atomics.
9. [Threads, shared memory and barriers](threads.md): a kernel that controls the threads.
10. [Vectors and scalars](vectors.md): lanes, and values that are not tiles.
11. [Math and precision](math.md): functions of floats, and the `fast` setting.
12. [Bits, multiword arithmetic and random numbers](bits.md).
13. [Narrow types](narrow.md): elements of less than 8 bits.
14. [Devices and levels](devices.md): where kernels run, and how hard the optimizer works.
15. [Arrays and NumPy](arrays.md): creating arrays, sharing memory, files.
16. [Tensors](tensors.md): arrays that compute, with operators and reductions.
17. [Tuning](tuning.md): choosing constants by measurement.
18. [Debugging](debug.md) and [Performance](performance.md).

The complete list of names is in the [Python reference](../reference/python/index.md).
