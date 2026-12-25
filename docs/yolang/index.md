# Yolang

Yolang (YL) is the intermediate representation of Yo. A kernel from Python, or one built with
`yo_yl::Builder`, becomes a `Func` of Yolang. The optimizer rewrites it, and a backend turns
it into machine code. The crate is `yo-yl`.

## Types

| Kind    | Types                                       | Meaning                                                                                     |
| ------- | ------------------------------------------- | ------------------------------------------------------------------------------------------- |
| integer | `i1`, `i2`, `i4`, `i8`, `i16`, `i32`, `i64` | integers of 1 to 64 bits. `i1` is a Boolean. The type has no sign: the operations choose it |
| float   | `f16`, `bf16`, `f32`, `f64`                 | IEEE floating point; `bf16` has the range of `f32`                                          |
| pointer | `ptr<T>` with a space                       | a pointer to elements of type `T`, in global, group or thread memory                        |
| vector  | `<N x T>`                                   | `N` lanes of one type, computed side by side                                                |
| tile    | `[d0 x d1 ... x T]`                         | an array of values that a whole group computes together                                     |

Each value has one type. Operands of an operation have the same type, or a type that the
operation names. Integers of less than a byte are packed in memory, from the least bit on.

## Structure of a function

A `Func` has parameters, a body block, and blocks nested in control-flow instructions. It is
in SSA form: each value is defined once, by one instruction. There is no control-flow graph.
Loops and conditions are instructions that own blocks, so a value is visible in the blocks
nested below the place where it is defined. Results of loops, conditions and repeats are
values in the enclosing block.

Parameters are pointers and numbers. Each pointer has an access (`Read`, `Write` or
`ReadWrite`), an alignment, and whether it is `noalias`. A number may have a range. Launches check
these promises, so the optimizer relies on them.
A grid point runs the body of the kernel once; grid points may run in any order and in parallel.

Two grid points that touch the same element without atomics, one of them writing, are a race,
which is undefined.

## Semantics in brief

- Arithmetic on integers wraps unless a flag says that it does not, in which case wrapping
  gives poison.
- Conversions from floats to integers saturate, and turn NaN into zero.
- A masked load gives zero where the mask is false.
- Memory is addressed by element.

The full list of operations is in [Operations](ops.md). The printed form is described in
[Text form](text.md).
