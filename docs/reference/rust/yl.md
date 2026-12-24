# yo-yl

The representation: Yolang. It knows nothing of the other crates.

- `Func` is one kernel: its parameters, its blocks and its instructions. Values are `Val`s, blocks
  are `Blk`s, and an instruction is an `Inst`.
- `Builder` appends instructions to a `Func`. Its methods build values, memory accesses, and the
  control flow `for_loop`, `open` and `close`, `repeat` and `branch`. See [Building kernels](../../rust/builder.md).
- `Op` is an operation, with `arity` and `has` for its properties (`Class`), and `Flags` for the
  flags that an instruction may carry.
- `Ty` is a type, and `Scalar` is an element type. `Shape` has the dimensions of a tile.
- `Param` describes a parameter, with `Access` (`Read`, `Write`, `ReadWrite`) and `ParamKind`.
- `verify` checks a `Func`, and gives `Invalid`. `eval` computes an operation on constants.
- `Machine` runs a `Func` in the interpreter, which the device `ref` uses. It returns a `Trap`
  for undefined behavior.
- `word`, `math` and the half-precision conversions are helpers for the same types.

The operations and their semantics are in [Operations](../../yolang/ops.md).
