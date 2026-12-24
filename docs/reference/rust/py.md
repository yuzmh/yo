# yo-py

The Python bindings. It builds the module `yothon._yo`, which the package `yothon` in `python/` imports.

- `Kernel` runs the Python function of a kernel to trace it. `Value` and `Pointer` are what the
  function gets; each operation adds to the trace of the thread.
- `Array` and `Device` hold memory and run kernels, and `DType` is the type of an element, with its
  sign.
- `Variant` and the cache of kernels keep the compiled variants.
- `tune` hands kernels to `yo::Tuner`.
- `math` holds the operators and functions of arrays, and `host` converts numbers and lists.

The Python names are in the [Python reference](../python/index.md).
