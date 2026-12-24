# Python reference

The reference has every public name of the two modules of Yo:

- [yothon](yothon.md): devices, arrays, the functions of arrays, and tuning.
- [yothon.lang](lang.md): the language of kernels.

Each table gives the name, its signature and its meaning. The signatures are those of the
type stub `yothon/_yo.pyi` in the repository, and the names are checked against it, so a name
that the stub has is listed here.

The guide explains how to use these names: start with [Kernels and launches](../../python/kernels.md)
and [Arrays and NumPy](../../python/arrays.md).

Types written as `int | Sequence[int]` mean that either is accepted. A `shape` is a number
or a sequence of numbers. `_Num` in the stub stands for a Python number, and `_Operand` for
a number or a value of a kernel.
