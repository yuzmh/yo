# yo-yl

The representation: Yolang. It knows nothing of the other crates.

- `Func` is one kernel: its parameters, its blocks and its instructions. Values are `Val`s, blocks
  are `Blk`s, and an instruction is an `Inst`. A `Block` lists them.
- `Builder` appends instructions to a `Func`. Its methods build values, memory accesses, and the
  control flow `for_loop`, `open` and `close`, `repeat` and `branch`. See [Building kernels](../../rust/builder.md).
- `Op` is an operation, with `arity` and `has` for its properties (`Class`), and `Flags` for the
  flags that an instruction may carry.
- `Ty` is a type, `Scalar` an element type, and `Space` the memory of a pointer. `Shape` has the dimensions of a
  tile, of which there are at most `MAX_RANK`.
- `Param` describes a parameter, with `Access` (`Read`, `Write`, `ReadWrite`) and `ParamKind`.
- `verify` checks a `Func`, and gives `Invalid`. `eval` computes an operation on constants.
- `Machine` runs a `Func` in the interpreter, which the device `ref` uses. An `Arg` is a number or a
  place in memory. Undefined behavior ends the run with a `Trap`.
- `word` and `math` have functions of integers and floats that are made of several operations.

The operations and their semantics are in [Operations](../../yolang/ops.md).
