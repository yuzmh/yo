# yo

The crate that a Rust program uses. It opens devices, makes arrays, compiles and launches kernels,
and builds tensors and tuning on top of them.

- `open(name, level)` gives a `Device` by name: `ref`, `cpu` or `rocm`. The same name and level give the same
  device. `Device` holds `Array`s and compiles kernels.
- `Device::array`, `Array` (`elem`, `len`, `slice`, `read`, `write`, `fill`, `overlaps`), see
  [Devices and arrays](../../rust/devices.md).
- `Device::compile` gives an `Arc<Kernel>`. `Kernel::launch(grid, args)` checks the arguments and runs
  the kernel. `Arg` is an array or the bits of a number. `access` and `overlaps` describe memory.
- `Program` is a kernel whose body is a closure in the [typed language](../../rust/lang.md), compiled for
  each combination of types and constants. `Spec` is the part of it that the Python bindings share: the
  `Key` and cache of `Variant`s, and the checks of a launch.
- `Tensor` is a lazy array. The operations of `ops` and `fold` build expressions, `fuse` turns an
  expression into one kernel, and `plan` cuts it into tiles. `At` is an index along one axis, such as
  `At::from(1..)`, and `Axes` names those that a reduction takes away: `x.sum(..)`, `x.sum(-1)`.
- `Tuner` searches constants over named choices. `Pick` is one choice for each axis, `Trial` a measured
  pick, and `Tuned` the result of a search.
- `Level`, `Caps`, `Error`, `Result` and `Kind` are re-exported from the crates below.
- `Operand`, `Element`, `Num`, `DType` and `Fun` describe the values and functions that expressions take.
  `Element`, `Num` and `DType` come from [`yo-lang`](lang.md).

The crate has tests in `crates/yo/tests` and an example, `crates/yo/examples/tune.rs`.
