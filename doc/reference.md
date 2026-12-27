# Reference

`#include "yo/Yo.h"` is the whole interface for C++, in the namespace `yo`, and
`#include "yo-c/Core.h"` the one for C. The comments in the headers are the exact description.

## Types

| Name                         | Elements                                                              |
| ---------------------------- | --------------------------------------------------------------------- |
| `Bool`                       | 0 or 1; the same as `getUnsigned(1)`                                  |
| `U8` `U16` `U32` `U64`       | integers without a sign                                               |
| `I8` `I16` `I32` `I64`       | integers with a sign, in two's complement                             |
| `getUnsigned(N)` `getSigned(N)` | integers of `N` bits, from 1 to 128                                |
| `F16` `F32` `F64` `F80` `F128` | floats of IEEE 754, and those of x87 with 80 bits                   |
| `BF16`                       | floats of 16 bits with the exponent of `F32`                          |
| `F8E5M2` `F8E4M3` `F8E3M4` `F8E4M3FN` `F8E5M2FNUZ` `F8E4M3FNUZ` `F8E4M3B11FNUZ` `F8E8M0FNU` | floats of 8 bits, which only casts compute with |
| `F6E3M2FN` `F6E2M3FN` `F4E2M1FN` | the same with 6 and 4 bits                                        |
| `Index`                      | axes and positions: 64 bits with a sign                               |

In memory, an integer takes the next power of two of bits: `getUnsigned(17)` takes 32, and
`getSigned(3)` takes 4. Elements with less than 8 bits are packed, the first one in the lowest bits.
The arithmetic has the exact width.

Not every device has every type. What it cannot compute is an error when the kernel is compiled.

## Operations with one operand

`unary(UnaryOp::Neg, A)` is the same as `neg(A)`, and `-A` is a short form.

| C++        | Operation  | Types    | Result                                        |
| ---------- | ---------- | -------- | --------------------------------------------- |
| `neg`      | `Neg`      | all      | The negative number.                          |
| `bitNot`   | `Not`      | integers | All bits inverted.                            |
| `abs`      | `Abs`      | all      | The absolute value.                           |
| `popCount` | `PopCount` | integers | The number of bits that are 1.                |
| `sqrt`     | `Sqrt`     | floats   | The square root.                              |
| `exp`      | `Exp`      | floats   | The power of e.                               |
| `log`      | `Log`      | floats   | The natural logarithm.                        |
| `sin`      | `Sin`      | floats   | As in the C library.                          |
| `cos`      | `Cos`      | floats   | As in the C library.                          |
| `tanh`     | `Tanh`     | floats   | As in the C library.                          |
| `floor`    | `Floor`    | floats   | The next integer that is not larger.          |
| `ceil`     | `Ceil`     | floats   | The next integer that is not smaller.         |
| `round`    | `Round`    | floats   | The nearest integer, and the even one of two. |
| `trunc`    | `Trunc`    | floats   | Rounds to zero.                               |
| `rsqrt`    | `Rsqrt`    | floats   | 1 / sqrt(A).                                  |
| `cbrt`     | `Cbrt`     | floats   | The cube root.                                |
| `exp2`     | `Exp2`     | floats   | The power of 2.                               |
| `expm1`    | `Expm1`    | floats   | exp(A) - 1.                                   |
| `log2`     | `Log2`     | floats   | As in the C library.                          |
| `log10`    | `Log10`    | floats   | As in the C library.                          |
| `log1p`    | `Log1p`    | floats   | log(1 + A).                                   |
| `tan`      | `Tan`      | floats   | As in the C library.                          |
| `asin`     | `Asin`     | floats   | As in the C library.                          |
| `acos`     | `Acos`     | floats   | As in the C library.                          |
| `atan`     | `Atan`     | floats   | As in the C library.                          |
| `sinh`     | `Sinh`     | floats   | As in the C library.                          |
| `cosh`     | `Cosh`     | floats   | As in the C library.                          |
| `asinh`    | `Asinh`    | floats   | As in the C library.                          |
| `acosh`    | `Acosh`    | floats   | As in the C library.                          |
| `atanh`    | `Atanh`    | floats   | As in the C library.                          |
| `erf`      | `Erf`      | floats   | The error function.                           |
| `erfc`     | `Erfc`     | floats   | 1 - erf(A).                                   |
| `clz`      | `Clz`      | integers | The zeros above the highest 1.                |
| `ctz`      | `Ctz`      | integers | The zeros below the lowest 1.                 |
| `isNaN`    | `IsNaN`    | floats   | `Bool`: whether it is NaN.                    |
| `isInf`    | `IsInf`    | floats   | `Bool`: whether it is infinite.               |
| `isFinite` | `IsFinite` | floats   | `Bool`: whether it is neither.                |

## Operations with two operands

Those with an R also work with `reduce` and `update`. The operators of C++ work too: `+ - * /` and so
on. `gt` and `ge` are `lt` and `le` with exchanged operands.

| C++        | Operation  | R | Types    | Result                                         |
| ---------- | ---------- | - | -------- | ---------------------------------------------- |
| `add`      | `Add`      | R | all      | The sum.                                       |
| `mul`      | `Mul`      | R | all      | The product.                                   |
| `min`      | `Min`      | R | all      | The smaller one, or NaN if an operand is NaN.  |
| `max`      | `Max`      | R | all      | The larger one, or NaN if an operand is NaN.   |
| `bitAnd`   | `And`      | R | integers | The bits that both have.                       |
| `bitOr`    | `Or`       | R | integers | The bits that one of them has.                 |
| `bitXor`   | `Xor`      | R | integers | The bits that differ.                          |
| `sub`      | `Sub`      |   | all      | The difference.                                |
| `div`      | `Div`      |   | all      | Rounds to zero for integers.                   |
| `rem`      | `Rem`      |   | all      | Has the sign of the first operand.             |
| `shl`      | `Shl`      |   | integers | Shifted left. The distance is below the width. |
| `shr`      | `Shr`      |   | integers | Copies the sign bit of signed integers.        |
| `mulHi`    | `MulHi`    |   | integers | The upper half of the whole product.           |
| `pow`      | `Pow`      |   | floats   | A to the power of B.                           |
| `atan2`    | `Atan2`    |   | floats   | The angle of the point (B, A).                 |
| `copySign` | `CopySign` |   | floats   | The size of A with the sign of B.              |
| `eq`       | `Eq`       |   | all      | `Bool`: equal.                                 |
| `ne`       | `Ne`       |   | all      | `Bool`: not equal.                             |
| `lt`       | `Lt`       |   | all      | `Bool`: less.                                  |
| `le`       | `Le`       |   | all      | `Bool`: less or equal.                         |

`fma(A, B, C)` is `A * B + C`, rounded once. `select`, `cast`, `bitCast`, `bind`, `reduce`, `sum`,
`store` and `update` are in the [guide](guide.md).

## C

Names begin with `Yo`, as those of LLVM begin with `LLVM`. Objects are references, such as
`YoContextRef`, and lists are a pointer and a number. Functions that do something return a `YoBool`,
which is **0 on success**.

| C++                                    | C                                                             |
| -------------------------------------- | ------------------------------------------------------------- |
| `Context::create`, the end of a context | `YoContextCreate`, `YoContextDispose`                        |
| `Context::wait`, `getLastError`        | `YoContextWait`, `YoGetLastError`                             |
| `createBuffer`, `release`              | `YoCreateBuffer`, `YoDisposeBuffer`                           |
| `write`, `read`, `getSize`, `getData`  | `YoWriteBuffer`, `YoReadBuffer`, `YoGetBufferSize`, `YoGetBufferData` |
| `createFunction`, `createKernel`       | `YoCreateFunction`, `YoCreateKernel`                          |
| `addArgument`, `createVariable`        | `YoAddArgument`, `YoCreateVariable`                           |
| `createConstant`, `createAxis`         | `YoCreateConstant`, `YoCreateAxis`                            |
| `beginLoop`, `endLoop`, `setResult`    | `YoBeginLoop`, `YoEndLoop`, `YoSetResult`                     |
| `compile`, `launch`, `call`            | `YoCompileKernel`, `YoLaunchKernel`, `YoBuildCall`            |
| `getInt`, `getFloat`                   | `YoConstInt`, `YoConstReal`                                   |
| `getType`, `getRank`, `getDim`         | `YoTypeOf`, `YoGetRank`, `YoGetDim`                           |
| `A(I, J)`, `bind`, `reduce`            | `YoBuildAt`, `YoBuildBind`, `YoBuildReduce`                   |
| `store`, `update`                      | `YoBuildStore`, `YoBuildUpdate`                               |
| `add`, `exp` and the other operations  | `YoBuildAdd`, `YoBuildExp`, and so on; `YoBuildUnary`, `YoBuildBinary` |
