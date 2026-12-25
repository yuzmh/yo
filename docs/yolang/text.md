# Text form

`println!("{func}")` in Rust, and `.yl` of a `Compiled` object in Python, print a kernel in
the text form. It is meant for reading. The kernel below is the `add` of the
[Python guide](../python/kernels.md), traced for the reference device with `B=4`:

```text
kernel add(%0 a: ptr<f32> Read align 64 noalias, %1 b: ptr<f32> Read align 64 noalias, %2 y: ptr<f32> Write align 64 noalias) {
  %3 = group_id.0 : i32
  %5 = mul.nsw.nuw %3, 4 : i32
  %6 = splat %5 : [4xi32]
  %7 = iota : [4xi32]
  %8 = add.nsw.nuw %6, %7 : [4xi32]
  %9 = load %0, %8 : [4xf32]
  %10 = load %1, %8 : [4xf32]
  %11 = fadd %9, %10 : [4xf32]
  store %2, %8, %11
}
```

## Reading a line

- `kernel add(...)` names the kernel and lists its parameters. Each one has a number, `%0`
  to `%2`, a name, and a type. A pointer prints its element type, its access (`Read`, `Write`
  or `ReadWrite`), its `align` in bytes, and `noalias` if no other parameter shares memory with it
  that the kernel writes. A number with a range prints as `n: i32 in 0..=9`.
- `threads 64` after the parameters is the number of threads of a group, if there are several.
- `%3 = group_id.0 : i32` defines a value. The number after the `=` is the value; `group_id.0`
  is the operation with its immediate, the axis, and `: i32` is its type. A line without a value
  is an instruction that writes memory. `reduce.fadd` and others name the operation that combines.
- `#2` behind the operands is the number of a lane, and `axes 0b1` the set of the dimensions of a
  `reduce`, with the outermost in the lowest bit.
- Operands are the numbers of the values they read: `mul.nsw.nuw %3, 4` multiplies `%3` by the
  constant `4`. Constants print as their numbers, and Booleans as `true` and `false`.
- A type with brackets is a tile: `[4xi32]` is a tile of four `i32`. The tile is the group's
  share of the indices; the kernel computes it as a whole.
- `iota` is the number of each element of the tile, `splat` gives a value in every element.

So `%5` to `%8` compute the indices `group * 4 + 0..4`, and `%9` to `%11` add the elements of
`a` and `b` at those indices. The store writes the sums into `y`. This is the offset of the
group, which `yl.range(B)` includes, written out.

## Flags {#flags}

A flag after an operation says what it may assume or relax. `add.nsw.nuw` has no signed or
unsigned wrap, so it may be computed without a check. The integer flags are:

| Flag       | Meaning                                 |
| ---------- | --------------------------------------- |
| `nsw`      | the signed result does not wrap         |
| `nuw`      | the unsigned result does not wrap       |
| `exact`    | a division or shift leaves no remainder |
| `disjoint` | the operands of `or` share no bit       |

The floating-point flags, of which Python sets the last five with `math="fast"`, are:

| Flag       | Meaning                                 |
| ---------- | --------------------------------------- |
| `nnan`     | no operand or result is NaN             |
| `ninf`     | no operand or result is infinite        |
| `nsz`      | the sign of zero is insignificant       |
| `arcp`     | division may multiply with a reciprocal |
| `contract` | a product and a sum may round once      |
| `reassoc`  | operations may be regrouped             |
| `afn`      | functions may be approximated           |

So a kernel with `math="fast"` shows operations such as `fmul.nsz.arcp.contract.reassoc.afn`. All seven
together print as `fast`.

A `loop` may be `parallel`: no iteration needs the result of another. A `load` may be `invariant`:
nothing writes the memory while the kernel runs.

## After optimization

The text of the same kernel for the `cpu` device, after Yo's optimizer, is shorter and has
vector types:

```text
kernel add(%0 a: ptr<f32> Read align 64 noalias, %1 b: ptr<f32> Read align 64 noalias, %2 y: ptr<f32> Write align 64 noalias) {
  %3 = group_id.0 : i32
  %5 = shl.nsw.nuw %3, 2 : i32
  %6 = load %0, %5 : <4 x f32>
  %7 = load %1, %5 : <4 x f32>
  %8 = fadd %6, %7 : <4 x f32>
  store %2, %5, %8
}
```

The tile has become one vector of four lanes, `<4 x f32>`, and `shl` replaces the
multiplication by 4. Python shows the two stages as `.yl` and `.opt`, see
[Debugging](../python/debug.md).

## Control flow

A loop, a repeat or a condition is an instruction with blocks, which print between braces. The
parentheses before a block have its parameters. This loop adds `n` elements of `x`:

```text
%12 = loop 0, %2, 1, 0.0 (%6: i32, %7: f32) {
  %8 = load %0, %6 : f32
  %9 = fadd %7, %8 : f32
  yield %9
}
```

It counts from 0 to `%2` in steps of 1. `%6` is the counter, and `%7` the sum, which starts as `0.0`. The
`yield` gives its next value, and `%12` is the last one. The section
[Control flow](ops.md#control-flow) of the operations has the exact operands.
