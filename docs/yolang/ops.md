# Operations

Every operation of Yolang, in the order of its definition in `crates/yl/src/op.rs`. The
`Op` column is the name in the text form. Operands are the values the operation reads;
for operations with an immediate (such as `extract` or `round_shift`), the number is given
in the instruction itself.

The properties say how the optimizer may treat an operation:

| Property        | Meaning                                                                 |
| --------------- | ----------------------------------------------------------------------- |
| `pure`          | the result depends only on the operands                                 |
| `comm`          | the first two operands may be exchanged                                 |
| `elem`          | works on each element; operands and result have the same lanes or shape |
| `int`, `float`  | operands are integers, or floating-point numbers                        |
| `cmp`           | compares, and gives a Boolean                                           |
| `cast`          | converts the element type                                               |
| `trap`          | may be undefined, so it must not run where the program would not        |
| `read`, `write` | reads memory, or writes it or orders it                                 |
| `flow`          | owns blocks, or ends one                                                |
| `free`          | lies outside of blocks: constants, parameters and results               |

Integers have no sign; the operation has one. `sdiv` and `srem` are signed, `udiv` and
`urem` unsigned. Shifts by the width or more give poison; division by zero is undefined,
as is `sdiv` of the least value by -1. Arithmetic wraps unless a flag says that it does
not (see the [text form](text.md#flags)). Floating-point operations follow IEEE 754 with
rounding to nearest, unless a flag permits more.

## Constants and parameters

| Op       | Operands | Properties | Meaning                                                                                          |
| -------- | -------: | ---------- | ------------------------------------------------------------------------------------------------ |
| `const`  |        0 | pure, free | A constant. Its bits stand in place of the operands. Tiles and vectors have it in every element. |
| `param`  |        0 | pure, free | A parameter of the kernel.                                                                       |
| `arg`    |        0 | pure, free | A parameter of a block.                                                                          |
| `result` |        0 | pure, free | One result of a `Loop`, `Repeat` or `If`.                                                        |

## Integer arithmetic and bits

| Op         | Operands | Properties            | Meaning                                                                                                                                    |
| ---------- | -------: | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `add`      |        2 | pure, comm, elem, int | Sum.                                                                                                                                       |
| `sub`      |        2 | pure, elem, int       | Difference.                                                                                                                                |
| `mul`      |        2 | pure, comm, elem, int | Product.                                                                                                                                   |
| `udiv`     |        2 | pure, elem, int, trap | Unsigned quotient.                                                                                                                         |
| `sdiv`     |        2 | pure, elem, int, trap | Signed quotient, rounded toward zero.                                                                                                      |
| `urem`     |        2 | pure, elem, int, trap | Unsigned remainder.                                                                                                                        |
| `srem`     |        2 | pure, elem, int, trap | Signed remainder with the sign of the dividend.                                                                                            |
| `mulhi_u`  |        2 | pure, comm, elem, int | Upper half of the unsigned product.                                                                                                        |
| `mulhi_s`  |        2 | pure, comm, elem, int | Upper half of the signed product.                                                                                                          |
| `and`      |        2 | pure, comm, elem, int | Bitwise and.                                                                                                                               |
| `or`       |        2 | pure, comm, elem, int | Bitwise or.                                                                                                                                |
| `xor`      |        2 | pure, comm, elem, int | Bitwise exclusive or.                                                                                                                      |
| `shl`      |        2 | pure, elem, int       | Shift to the left.                                                                                                                         |
| `lshr`     |        2 | pure, elem, int       | Shift to the right that fills with zeros.                                                                                                  |
| `ashr`     |        2 | pure, elem, int       | Shift to the right that fills with the sign.                                                                                               |
| `umin`     |        2 | pure, comm, elem, int | Unsigned minimum.                                                                                                                          |
| `umax`     |        2 | pure, comm, elem, int | Unsigned maximum.                                                                                                                          |
| `smin`     |        2 | pure, comm, elem, int | Signed minimum.                                                                                                                            |
| `smax`     |        2 | pure, comm, elem, int | Signed maximum.                                                                                                                            |
| `uadd_sat` |        2 | pure, comm, elem, int | Unsigned sum that stops at the greatest value.                                                                                             |
| `usub_sat` |        2 | pure, elem, int       | Unsigned difference that stops at zero.                                                                                                    |
| `sadd_sat` |        2 | pure, comm, elem, int | Signed sum that stops at the limits.                                                                                                       |
| `ssub_sat` |        2 | pure, elem, int       | Signed difference that stops at the limits.                                                                                                |
| `popcnt`   |        1 | pure, elem, int       | Number of ones.                                                                                                                            |
| `clz`      |        1 | pure, elem, int       | Number of leading zeros, which is the width for zero.                                                                                      |
| `ctz`      |        1 | pure, elem, int       | Number of trailing zeros, which is the width for zero.                                                                                     |
| `bitrev`   |        1 | pure, elem, int       | Bits in the opposite order.                                                                                                                |
| `fshl`     |        3 | pure, elem, int       | Upper bits of `a:b` shifted to the left by `c` modulo the width.                                                                           |
| `pdep`     |        2 | pure, elem, int       | Puts the lowest bits of the first operand, in their order, where the second has ones. All others are zero.                                 |
| `pext`     |        2 | pure, elem, int       | Moves the bits of the first operand where the second has ones to the lowest places, in their order. The upper bits are zero.               |
| `clmul`    |        2 | pure, comm, elem, int | Lower half of the product without carries, where partial products are combined by exclusive or.                                            |
| `clmul_hi` |        2 | pure, comm, elem, int | Upper half of the product without carries.                                                                                                 |
| `udot4`    |        3 | pure, comm, elem, int | `a, b, c`: the sum of `c` and the four products of the bytes of `a` and `b`, which have no sign. Elements have 32 bits, and the sum wraps. |
| `sdot4`    |        3 | pure, comm, elem, int | Like `udot4`, where all bytes have a sign.                                                                                                 |
| `usdot4`   |        3 | pure, elem, int       | Like `udot4`, where only the bytes of `b` have a sign.                                                                                     |
| `sdot2`    |        3 | pure, comm, elem, int | Like `sdot4`, but with two products of halves of 16 bits, which have a sign.                                                               |

## Integer comparisons

| Op    | Operands | Properties                 | Meaning                      |
| ----- | -------: | -------------------------- | ---------------------------- |
| `eq`  |        2 | pure, comm, elem, int, cmp | Equal.                       |
| `ne`  |        2 | pure, comm, elem, int, cmp | Not equal.                   |
| `ult` |        2 | pure, elem, int, cmp       | Unsigned less than.          |
| `ule` |        2 | pure, elem, int, cmp       | Unsigned less than or equal. |
| `slt` |        2 | pure, elem, int, cmp       | Signed less than.            |
| `sle` |        2 | pure, elem, int, cmp       | Signed less than or equal.   |

## Floating-point arithmetic

| Op         | Operands | Properties              | Meaning                                              |
| ---------- | -------: | ----------------------- | ---------------------------------------------------- |
| `fadd`     |        2 | pure, comm, elem, float | Floating-point sum.                                  |
| `fsub`     |        2 | pure, elem, float       | Floating-point difference.                           |
| `fmul`     |        2 | pure, comm, elem, float | Floating-point product.                              |
| `fdiv`     |        2 | pure, elem, float       | Floating-point quotient.                             |
| `fmin`     |        2 | pure, comm, elem, float | Minimum that ignores a NaN, and orders -0 before +0. |
| `fmax`     |        2 | pure, comm, elem, float | Maximum that ignores a NaN, and orders -0 before +0. |
| `fma`      |        3 | pure, comm, elem, float | `a * b + c`, rounded once.                           |
| `fneg`     |        1 | pure, elem, float       | Changes the sign.                                    |
| `fabs`     |        1 | pure, elem, float       | Clears the sign.                                     |
| `copysign` |        2 | pure, elem, float       | Magnitude of the first with the sign of the second.  |
| `sqrt`     |        1 | pure, elem, float       | Square root.                                         |
| `floor`    |        1 | pure, elem, float       | Rounds down.                                         |
| `ceil`     |        1 | pure, elem, float       | Rounds up.                                           |
| `round`    |        1 | pure, elem, float       | Rounds to nearest, ties to even.                     |
| `ftrunc`   |        1 | pure, elem, float       | Rounds toward zero.                                  |
| `exp`      |        1 | pure, elem, float       | Natural exponential.                                 |
| `exp2`     |        1 | pure, elem, float       | Power of two.                                        |
| `log`      |        1 | pure, elem, float       | Natural logarithm.                                   |
| `log2`     |        1 | pure, elem, float       | Binary logarithm.                                    |
| `sin`      |        1 | pure, elem, float       | Sine.                                                |
| `cos`      |        1 | pure, elem, float       | Cosine.                                              |
| `tanh`     |        1 | pure, elem, float       | Hyperbolic tangent.                                  |
| `pow`      |        2 | pure, elem, float       | Power.                                               |

## Floating-point comparisons

| Op    | Operands | Properties                   | Meaning                         |
| ----- | -------: | ---------------------------- | ------------------------------- |
| `feq` |        2 | pure, comm, elem, float, cmp | Equal, and no NaN.              |
| `fne` |        2 | pure, comm, elem, float, cmp | Not equal, or a NaN.            |
| `flt` |        2 | pure, elem, float, cmp       | Less than, and no NaN.          |
| `fle` |        2 | pure, elem, float, cmp       | Less than or equal, and no NaN. |

## Selection and conversions

| Op        | Operands | Properties              | Meaning                                                     |
| --------- | -------: | ----------------------- | ----------------------------------------------------------- |
| `select`  |        3 | pure, elem              | The second operand where the first is true, else the third. |
| `zext`    |        1 | pure, elem, int, cast   | Widens with zeros.                                          |
| `sext`    |        1 | pure, elem, int, cast   | Widens with the sign.                                       |
| `trunc`   |        1 | pure, elem, int, cast   | Keeps the lower bits.                                       |
| `stof`    |        1 | pure, elem, int, cast   | Converts a signed integer.                                  |
| `utof`    |        1 | pure, elem, int, cast   | Converts an unsigned integer.                               |
| `ftos`    |        1 | pure, elem, float, cast | Converts to a signed integer, with saturation.              |
| `ftou`    |        1 | pure, elem, float, cast | Converts to an unsigned integer, with saturation.           |
| `fcast`   |        1 | pure, elem, float, cast | Converts between floating-point types.                      |
| `bitcast` |        1 | pure, elem, cast        | Reinterprets the bits.                                      |

## Tiles, vectors and shapes

| Op          | Operands | Properties | Meaning                                                                                                                                                                                    |
| ----------- | -------: | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `splat`     |        1 | pure       | A scalar in every element.                                                                                                                                                                 |
| `iota`      |        0 | pure       | The index of each lane, or of each element of a tile in row-major order.                                                                                                                   |
| `extract`   |        1 | pure       | One lane, whose number is the immediate.                                                                                                                                                   |
| `insert`    |        2 | pure       | A vector with one lane replaced, whose number is the immediate.                                                                                                                            |
| `lookup`    |        2 | pure       | For each element of the second operand, the lane of the first with this number. The first is a vector and shared by all elements. Numbers have no sign. One that no lane has gives poison. |
| `compress`  |        2 | pure       | The lanes of a vector where a mask is true, in their order, then zeros: `vector, mask`.                                                                                                    |
| `reshape`   |        1 | pure       | The same elements in row-major order with another shape.                                                                                                                                   |
| `broadcast` |        1 | pure       | Repeats dimensions of extent 1, and adds outer ones.                                                                                                                                       |
| `permute`   |        1 | pure       | Exchanges dimensions. Four bits of the immediate name the source of each.                                                                                                                  |
| `reduce`    |        1 | pure       | Combines a vector, or the dimensions of a tile in the bit set of the immediate, with the operation in `sub`. The order is unspecified.                                                     |
| `scan`      |        1 | pure       | Combines each element of the last dimension with all before it.                                                                                                                            |

## Places in the grid and threads

| Op           | Operands | Properties  | Meaning                                                    |
| ------------ | -------: | ----------- | ---------------------------------------------------------- |
| `group_id`   |        0 | pure        | The index of the grid point in dimension `sub`.            |
| `grid`       |        0 | pure        | The extent of the grid in dimension `sub`.                 |
| `local_id`   |        0 | pure        | The number of this thread within its group.                |
| `sub_reduce` |        1 |             | Combines a value over the subgroup.                        |
| `sub_scan`   |        1 |             | Combines a value over the subgroup threads up to this one. |
| `sub_id`     |        0 | pure        | The number of this subgroup within its group.              |
| `barrier`    |        0 | read, write | Waits for the group, and makes its writes visible to it.   |

## Memory and effects

| Op           | Operands | Properties  | Meaning                                                                                                                                               |
| ------------ | -------: | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `alloc`      |        0 |             | Memory of the group or thread. The elements have the type in `sub`, and their number is the immediate. Its contents are undefined at first.           |
| `load`       |        2 | read, trap  | Reads elements: `ptr, index`. A vector with a scalar index is contiguous.                                                                             |
| `load_mask`  |        3 | read        | Reads elements where a mask is true: `ptr, index, mask`.                                                                                              |
| `store`      |        3 | write       | Writes elements: `ptr, index, value`.                                                                                                                 |
| `store_mask` |        4 | write       | Writes elements where a mask is true: `ptr, index, value, mask`.                                                                                      |
| `atomic`     |        3 | read, write | Replaces an element by its combination with a value through the operation in `sub`, and returns the old one: `ptr, index, value`. `Select` exchanges. |
| `cas`        |        4 | read, write | Replaces an element that equals the third operand by the fourth, and returns the old one: `ptr, index, expected, new`.                                |
| `assume`     |        1 | write       | States that a condition holds. Undefined if it does not.                                                                                              |

## Control flow

| Op       | Operands | Properties | Meaning                                                                                                                                              |
| -------- | -------: | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `loop`   |        3 | flow       | Counts from the first operand up to the second, exclusive and signed, in steps of the third, which is positive. The others start the carried values. |
| `repeat` |        0 | flow       | Runs its block, whose `yield` gives a condition to go on, then the carried values.                                                                   |
| `if`     |        1 | flow       | Runs the first block if the condition is true, else the second.                                                                                      |
| `yield`  |        0 | flow       | Ends a block with the values it gives.                                                                                                               |
