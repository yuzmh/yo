# yo-py

The Python bindings. They convert objects and errors, and leave the language to `yo-lang` and the rest to
`yo`. The crate builds the module `yothon._yo`, which the package `yothon` in `python/` imports.

- `Kernel` runs the Python function of a kernel to trace it. `Value` and `Pointer` are what the
  function gets; each operation adds to the trace of the thread.
- `Array` and `Device` hold memory and run kernels, and `DType` is the type of an element, with its
  sign.
- `Compiled` shows a `Variant` of `yo::Spec`, which finds and keeps them.
- `tune` hands kernels to `yo::Tuner`.
- `math` holds the operators and functions of arrays, and `host` converts numbers and lists.

The Python names are in the [Python reference](../python/index.md).
