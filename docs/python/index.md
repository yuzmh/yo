# Python guide

A kernel is a Python function with the decorator `@yl.kernel`. Python runs its body once for
each _variant_, a combination of types, constants, device and layout of the arrays. Yo records
the operations, optimizes them and compiles them. The [quick start](../start.md) shows the main
parts on one page, and this guide explains each of them. Every page begins with its own imports
and can be read alone.

**Kernels**

- [Kernels and launches](kernels.md): the decorator, the grid, variants and compiling ahead.
- [Parameters](params.md): arrays, numbers, constants, and their checks.
- [Types and conversions](types.md): the types of values, and how they combine.
- [Tiles and broadcasting](tiles.md): work on all elements of a group at once.
- [Reductions and scans](reductions.md): combining the elements of a tile.
- [Loops and conditions](flow.md): control flow that runs with the kernel, and helpers.
- [Memory access](memory.md): indices, boundaries, masks and atomics.
- [Type parameters](generics.md): kernels for several types, and arrays of vectors.

**Functions and special cases**

- [Math and precision](math.md): functions of floats, and the `fast` setting.
- [Bits, multiword arithmetic and random numbers](bits.md)
- [Vectors and scalars](vectors.md): values with a fixed number of lanes.
- [Narrow types](narrow.md): elements of less than 8 bits.
- [Threads, shared memory and barriers](threads.md): kernels written for one thread.

**Arrays**

- [Arrays and NumPy](arrays.md): creating arrays, sharing memory, files.
- [Tensors](tensors.md): arrays that compute, with operators and reductions.

**Running**

- [Devices and levels](devices.md): where kernels run, and how hard the optimizer works.
- [Debugging](debug.md): finding mistakes, and reading the generated code.
- [Tuning](tuning.md): choosing constants by measurement.
- [Performance](performance.md): what makes a kernel fast.

The complete list of names is in the [Python reference](../reference/python/index.md).
