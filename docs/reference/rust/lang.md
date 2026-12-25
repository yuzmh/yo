# yo-lang

The typed language of kernels, on top of Yolang. It knows the rules of `yothon.lang`, but nothing of
Python. See [The typed language](../../rust/lang.md).

- `Trace` is a kernel under construction. It has a method for each function of the language: `add`, `load`,
  `reduce`, `for_loop` and so on. `Trace::finish` gives the `Func`.
- `Value` and `Pointer` are what a kernel computes and the memory that it uses. An `Operand` is a `Value`
  or a number, `Num`.
- `DType` is an element type with its sign. `DType::UINT`, `SINT`, `INT`, `FLOAT` and `NUM` are groups of
  them.
- `Fault` is why the language refuses something: the wrong type or the wrong value.
- `Param`, with `Elem`, `Lanes` and `Range`, says what a launch gives. `Generic` is a type parameter, and
  `Pick` what it stands for.
- `Loop` has the bounds of a loop. `Var` lets a host have variables of its own in loops and conditions.
- `emit` has casts and integer arithmetic on the values of a `Builder`, which `yo` uses for tensors.
