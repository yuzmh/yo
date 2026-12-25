# yo

The crate that a Rust program uses. It opens devices, makes arrays, compiles and launches kernels,
and builds tensors and tuning on top of them.

- `open(name, level)` gives a `Device` by name: `ref`, `cpu` or `rocm`. The same name and level give the same
  device. `Device` holds `Array`s and compiles kernels.
- `Device::array`, `Array` (`elem`, `len`, `slice`, `read`, `write`, `fill`, `overlaps`), see
  [Devices and arrays](../../rust/devices.md).
- `Device::compile` gives an `Arc<Kernel>`. `Kernel::launch(grid, args)` checks the arguments and runs
  the kernel. `Arg` is an array or the bits of a number. `access` tells how a `Func` uses its
  arrays, and `overlaps` which arrays share memory. `Kernel::report` is the `Report` of the optimizer.
- `Program` is a kernel whose body is a closure in the [typed language](../../rust/lang.md), compiled for
  each combination of types and constants. The closure gets its parameters as `Args`, and a launch gives a
  `Given` for each. `Spec` is the part of it that the Python bindings share: the
  `Key` and cache of `Variant`s with its `Stats`, and the checks that lead to a `Launch`. A `Fit` is a kernel
  for certain [sizes](../../python/kernels.md#sizes).
- `Tensor` is a lazy array. Its methods and operators build expressions, which run when the elements
  are needed: `read`, `to_vec`, `numbers`, `item` or `eval`. `min` and `max` take two tensors, or one and a number.
  `At` is an index along one axis, such as
  `At::from(1..)`, and `Axes` names those that a reduction takes away: `x.sum(..)`, `x.sum(-1)`.
- `Tuner` searches constants over named choices. `Pick` is one choice for each axis, `Trial` a measured
  pick, and `Tuned` the result of a search.
- `Level`, `Caps`, `Error`, `Result` and `Kind` are re-exported from the crates below.
- `Operand`, `Element`, `Num`, `DType` and `Fun` describe the values and functions that expressions take.
  `Element`, `Num` and `DType` come from [`yo-lang`](lang.md).

- `pack` and `unpack` convert elements to bytes, with those of less than a byte packed. `count` gives the number of
  elements of a shape.

The crate has tests in `crates/yo/tests` and an example, `crates/yo/examples/tune.rs`.
