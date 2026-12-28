# Python guide

`yothon` is the module of Yo for Python. A kernel is a Python function with the decorator
`@yo.kernel` or `@yo.func`. Python runs its body once for each combination of types, shapes and
constants. Yo records the operations, and compiles them. The [quick start](../start.md) shows the
main parts on one page, and this guide explains each of them. Every page begins with its own import
and can be read alone.

**Kernels**

- [Kernels and functions](kernels.md): the decorators, axes, compiled forms and compiling ahead.
- [Parameters](params.md): arrays, numbers, constants, and lengths that change.
- [Type parameters](generics.md): kernels for several types and lengths.
- [Memory access](memory.md): positions, stores, updates and variables.
- [Reductions, scans and sorting](reductions.md): combining elements.
- [Loops and conditions](flow.md): control flow that runs with the kernel.
- [Types and conversions](types.md): the types of elements, and how they combine.
- [Math and bits](math.md): functions of numbers.

**Arrays**

- [Arrays and NumPy](arrays.md): creating arrays, sharing and copying memory.
- [Tensors](tensors.md): arrays that compute, with operators and reductions.

**Running**

- [Devices](devices.md): where kernels run, and what a device can do.
- [Debugging](debug.md): finding mistakes, and looking at the compiled kernel.
- [Performance](performance.md): what makes a kernel fast.
- [Cookbook](cookbook.md): complete kernels to copy.

The [reference](reference.md) lists every name.
