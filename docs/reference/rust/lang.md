# yo-lang

The typed language of kernels, on top of Yolang. It knows the rules of `yothon.lang`, but nothing of
Python. See [The typed language](../../rust/lang.md).

- `Trace` is a kernel under construction. It has a method for each function of the language: `add`, `load`,
  `reduce`, `for_loop` and so on. `Trace::finish` gives a `Traced`: the `Func`, and what a launch has to know
  of it.
- `Value` and `Pointer` are what a kernel computes and the memory that it uses. An `Operand` is a `Value`
  or a number, `Num`. `Element` is a type of Rust that has a `DType`, and `literal` gives the bits of a number.
- `Arith` is an operation on two operands. `Arith::monoid` finds that of a reduction by its name.
- `Guard` says which elements an access leaves out.
- `FAST` has the flags of `math="fast"`.
- `DType` is an element type with its sign. `DType::UINT`, `SINT`, `INT`, `FLOAT` and `NUM` are groups of
  them.
- `Fault` is why the language refuses something: the wrong type or the wrong value. `Res` is a result with it.
- `Param`, with `Elem`, `Lanes` and `Range`, says what a launch gives. Its `Kind` is an array, a number or a
  constant, and `Argument` is what the body gets for it. `ALIGN` is the greatest alignment of an array.
- `Generic` is a type parameter, `Generics` a list of them, and `Pick` what one stands for.
- `Loop` has the bounds of a loop. `Var` lets a host have variables of its own in loops and conditions,
  which `Trace::count`, `Trace::repeat` and `Trace::choose` trace. `Content` is what is in such a variable, and
  `Unset` one without a value.
- `check_step` and `check_lanes` refuse steps and numbers of lanes that cannot be.
- `emit` has casts and integer arithmetic on the values of a `Builder`, which `yo` uses for tensors.
