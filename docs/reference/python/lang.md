# yothon.lang

The language of kernels. By convention it is imported as `yl`:

```python
import yothon.lang as yl
```

Operators on values (`+`, `<`, `&`, `[i]` and so on) are described in
[Types and conversions](../../python/types.md) and [Memory access](../../python/memory.md).

## Kernels and parameters

| Name       | Signature                                         | Meaning                                                                                                                                                                                                         |
| ---------- | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `kernel`   | `kernel(func=None, *, math="strict", sized=True)` | Makes a kernel from a function. `math="fast"` lets floats be computed with the permissions in [Math](../../python/math.md). `sized=False` turns off kernels for certain [sizes](../../python/kernels.md#sizes). |
| `Kernel`   | class                                             | What `@yl.kernel` makes. `k[grid](...)` launches it, `k.compile(device, **named)` compiles a variant, `k.variants` lists the variants, `k.stats` counts, and `k.clear()` forgets them.                          |
| `ptr`      | `ptr(*dtypes, noalias=False, align=1)`            | An array parameter. With no types it takes any type, and `ptr(T)` that of a [type parameter](../../python/generics.md). `align` is a power of two up to 64.                                                     |
| `scalar`   | `scalar(dtype, min=None, max=None)`               | A number parameter, checked at each launch against `min` and `max`. Only integers have bounds.                                                                                                                  |
| `const`    | `const`                                           | Annotation of a constant parameter. Each value is a variant.                                                                                                                                                    |
| `Contract` | class                                             | The type of what `ptr`, `scalar` and `const` return.                                                                                                                                                            |
| `Compiled` | class                                             | A variant, with `yl`, `opt`, `asm`, `size`, `device`, `constants`, `dtypes`, `types`, `overlap`, `aligned`, `versioned`, `packed` and `sizes`.                                                                  |
| `Stats`    | class                                             | The counts of a kernel: `hits`, `misses`, `variants`, `sized` and `seconds`.                                                                                                                                    |
| `Launcher` | class                                             | What `k[grid]` returns. Calling it launches the kernel, and `compile` with the same arguments compiles it for their sizes.                                                                                      |

```python
@yl.kernel(math="fast")
def total(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32)):
    i = yl.range(64)
    y[yl.group_id()] = (x[i] * x[i] + 1.0).sum() ** 0.5
```

## Types

| Name                                        | Meaning                                                                                                                                                                                                                                                                    |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `u1`, `u2`, `u4`, `u8`, `u16`, `u32`, `u64` | unsigned integers; `u1` is a Boolean. `u2` and `u4` are packed in memory.                                                                                                                                                                                                  |
| `i8`, `i16`, `i32`, `i64`                   | signed integers                                                                                                                                                                                                                                                            |
| `f16`, `bf16`, `f32`, `f64`                 | floats; `bf16` has the range of `f32` and fewer digits                                                                                                                                                                                                                     |
| `Value`                                     | the class of the values of a kernel: a scalar, a vector or a tile. It has `dtype`, `shape`, `lanes`, `T`, and the methods `astype`, `reshape`, `permute`, `sum`, `prod`, `min`, `max`, `any` and `all`, with `axis` and `keepdims`. Its operators compute on each element. |
| `UInt`, `SInt`, `Int`, `Float`, `Num`       | groups of types, as tuples, for `yl.ptr` and [type parameters](../../python/generics.md)                                                                                                                                                                                   |
| `Vec`                                       | `Vec(dtype, lanes)`, the type of vectors, for parameters and memory. Calling it makes a vector.                                                                                                                                                                            |
| `DType`                                     | the class of the types, with `name`, `bits`, `signed`, `min`, `max`. `DType("f32")` finds one by name. Calling a type converts a value.                                                                                                                                    |

Converting by calling a type: `yl.f32(x)` converts `x` to `f32`. The rules are in
[Types and conversions](../../python/types.md).

## Grid and groups

| Name           | Signature                       | Meaning                                                                                                                                                                                     |
| -------------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `range`        | `range(n, axis=0)`              | The tile of the indices of this group along an axis: `group_id * n` up to `group_id * n + n`. Already includes the offset.                                                                  |
| `group_id`     | `group_id(axis=0)`              | The index of this group along an axis of the grid.                                                                                                                                          |
| `grid`         | `grid(axis=0)`                  | The extent of the grid along an axis.                                                                                                                                                       |
| `group`        | `group(threads, subgroup=None)` | Gives the group `threads` threads, which run the rest of the kernel side by side. `subgroup` is the number of threads that `sub_reduce` and `sub_scan` combine. Comes before anything else. |
| `thread_id`    | `thread_id()`                   | The number of this thread within its group.                                                                                                                                                 |
| `thread_range` | `thread_range(axis=0)`          | `group_id(axis) * threads + thread_id()`, the number of this thread among all of the grid.                                                                                                  |
| `sub_id`       | `sub_id()`                      | The number of this subgroup within its group.                                                                                                                                               |
| `sub_reduce`   | `sub_reduce(x, op="add")`       | Combines a scalar over the threads of the subgroup.                                                                                                                                         |
| `sub_scan`     | `sub_scan(x, op="add")`         | Combines a scalar over the threads of the subgroup up to this one.                                                                                                                          |
| `barrier`      | `barrier()`                     | Waits until all threads of the group are here, and makes their writes visible. Kernels on tiles need none.                                                                                  |

## Memory

| Name              | Signature                                                             | Meaning                                                                                                                                         |
| ----------------- | --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `Pointer`         | class                                                                 | An array in a kernel. Indexed with `p[i]` and `p[i] = v`, with `dtype`, `lanes` and `size`.                                                     |
| `load`            | `load(ptr, i, *, boundary=False, other=None, where=None, lanes=None)` | Reads elements. Those outside of the array with `boundary=True`, and those where `where` is false, are `other`, or 0. `lanes=k` reads a vector. |
| `store`           | `store(ptr, i, value, *, boundary=False, where=None)`                 | Writes elements, but none outside of the array with `boundary=True`, and none where `where` is false.                                           |
| `shared`          | `shared(dtype, count)`                                                | Memory of `count` elements that the threads of the group share. Its contents are undefined at first.                                            |
| `private`         | `private(dtype, count)`                                               | Memory of `count` elements for one thread.                                                                                                      |
| `atomic_add`      | `atomic_add(ptr, i, value)`                                           | Adds to elements at once, and returns the old ones.                                                                                             |
| `atomic_min`      | `atomic_min(ptr, i, value)`                                           | Keeps the lesser of the elements and `value`, and returns the old ones.                                                                         |
| `atomic_max`      | `atomic_max(ptr, i, value)`                                           | Keeps the greater of the elements and `value`, and returns the old ones.                                                                        |
| `atomic_and`      | `atomic_and(ptr, i, value)`                                           | Bitwise and with `value`, and returns the old ones.                                                                                             |
| `atomic_or`       | `atomic_or(ptr, i, value)`                                            | Bitwise or with `value`, and returns the old ones.                                                                                              |
| `atomic_xor`      | `atomic_xor(ptr, i, value)`                                           | Bitwise exclusive or with `value`, and returns the old ones.                                                                                    |
| `atomic_exchange` | `atomic_exchange(ptr, i, value)`                                      | Replaces the elements by `value`, and returns the old ones.                                                                                     |
| `atomic_cas`      | `atomic_cas(ptr, i, expected, new)`                                   | Replaces the elements that equal `expected` by `new`, and returns the old ones.                                                                 |

Atomics work on elements of 32 and 64 bits, and the bitwise ones on integers.

```python
@yl.kernel
def histogram(x: yl.ptr(yl.i32), h: yl.ptr(yl.i32), B: yl.const):
    yl.atomic_add(h, x[yl.range(B)], 1)
```

## Shapes

| Name           | Signature                                        | Meaning                                                                                                                                                      |
| -------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `iota`         | `iota(*shape, lanes=None)`                       | A tile of 1 to 4 dimensions with the number of each element in row-major order, or with `lanes=k` a vector with the number of each lane.                     |
| `broadcast_to` | `broadcast_to(x, *shape)`                        | Repeats a value so that it has the shape, under the rules of NumPy.                                                                                          |
| `vec`          | `vec(*lanes)`                                    | A vector of the given scalars, of which there are 2 to 64.                                                                                                   |
| `splat`        | `splat(x, lanes)`                                | A vector with a scalar in every lane.                                                                                                                        |
| `reduce`       | `reduce(x, op="add", axis=None, keepdims=False)` | Combines the elements of a tile along an axis, or the lanes of a vector. `op` is `add`, `mul`, `min`, `max`, `and`, `or` or `xor`. The order is unspecified. |
| `scan`         | `scan(x, op="add", axis=-1)`                     | Combines each element of a tile with all before it along an axis. The order is unspecified.                                                                  |

Tiles have methods for the usual reductions: `x.sum()`, `x.prod()`, `x.min()`,
`x.max()`, `x.any()` and `x.all()`, each with `axis` and `keepdims`. See
[Reductions and scans](../../python/reductions.md).

## Elements

| Name                              | Signature                           | Meaning                                                                                                                                    |
| --------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `cast`                            | `cast(x, dtype)`                    | Converts to another type, whatever that loses.                                                                                             |
| `bitcast`                         | `bitcast(x, dtype)`                 | Takes the bits of a value as another type of the same width.                                                                               |
| `select`                          | `select(cond, a, b)`                | `a` where `cond` is true, else `b`. Both are computed.                                                                                     |
| `assume`                          | `assume(cond)`                      | States that a condition holds. The compiler relies on it, and if it does not hold, anything can happen.                                    |
| `min`, `max`                      | `min(a, b)`, `max(a, b)`            | The lesser and the greater of two. Of a number and a NaN it is the number.                                                                 |
| `abs`                             | `abs(x)`                            | The magnitude.                                                                                                                             |
| `quot`, `rem`                     | `quot(a, b)`, `rem(a, b)`           | Integer quotient rounded toward zero, and the remainder with the sign of `a`. Division by zero is undefined.                               |
| `mulhi`                           | `mulhi(a, b)`                       | The upper half of the product of integers.                                                                                                 |
| `add_sat`, `sub_sat`              | `add_sat(a, b)`, `sub_sat(a, b)`    | Sum and difference of integers, which stop at the limits of the type.                                                                      |
| `popcnt`                          | `popcnt(x)`                         | The number of ones.                                                                                                                        |
| `clz`, `ctz`                      | `clz(x)`, `ctz(x)`                  | The number of zeros above the highest one, and below the lowest one. The width for zero.                                                   |
| `bitrev`, `bswap`                 | `bitrev(x)`, `bswap(x)`             | The bits, and the bytes, in the opposite order.                                                                                            |
| `fshl`                            | `fshl(a, b, c)`                     | The upper bits of `a:b`, shifted to the left by `c` modulo the width.                                                                      |
| `rotl`                            | `rotl(x, by)`                       | The bits rotated to the left, with `by` taken modulo the width.                                                                            |
| `pdep`, `pext`                    | `pdep(x, mask)`, `pext(x, mask)`    | Deposits the lowest bits of `x` where `mask` has ones, or gathers those bits to the lowest places.                                         |
| `fma`                             | `fma(a, b, c)`                      | `a * b + c`, rounded once.                                                                                                                 |
| `copysign`                        | `copysign(a, b)`                    | The magnitude of `a` with the sign of `b`.                                                                                                 |
| `sqrt`, `cbrt`, `rsqrt`           | `sqrt(x)`, `cbrt(x)`, `rsqrt(x)`    | The square root, the cube root, and `1 / sqrt(x)`.                                                                                         |
| `floor`, `ceil`, `round`, `trunc` | `floor(x)`, ...                     | Rounds down, up, to the nearest integer (to the even one of two), and toward zero.                                                         |
| `exp`, `exp2`, `expm1`            | `exp(x)`, ...                       | `e**x`, `2**x`, and `exp(x) - 1` without loss of digits for small `x`.                                                                     |
| `log`, `log2`, `log1p`            | `log(x)`, ...                       | The natural and binary logarithms, and `log(1 + x)`.                                                                                       |
| `sin`, `cos`, `tan`               | `sin(x)`, ...                       | The trigonometric functions, for angles of any size. See [Accuracy](../../python/math.md#accuracy).                                        |
| `sinpi`, `cospi`                  | `sinpi(x)`, `cospi(x)`              | `sin(pi * x)` and `cos(pi * x)`, exact for angles of any size.                                                                             |
| `asin`, `acos`, `atan`            | `asin(x)`, ...                      | The inverse functions.                                                                                                                     |
| `atan2`                           | `atan2(y, x)`                       | The angle of the point `x, y`, from -pi to pi.                                                                                             |
| `sinh`, `cosh`, `tanh`            | `sinh(x)`, ...                      | The hyperbolic functions.                                                                                                                  |
| `hypot`                           | `hypot(x, y)`                       | `sqrt(x * x + y * y)`, without overflow in between.                                                                                        |
| `erf`                             | `erf(x)`                            | The error function.                                                                                                                        |
| `pow`                             | `pow(a, b, positive=False)`         | `a ** b`. `positive=True` states that `a > 0`.                                                                                             |
| `sigmoid`, `softplus`, `gelu`     | `sigmoid(x)`, ...                   | `1 / (1 + exp(-x))`, `log(1 + exp(x))`, and `x * (1 + erf(x / sqrt(2))) / 2`.                                                              |
| `mix`                             | `mix(x)`                            | A hash of an integer of 32 or 64 bits. Different numbers have different ones.                                                              |
| `dot4`                            | `dot4(a, b, c)`                     | `c` and the sum of the products of the four bytes of the words `a` and `b`. Those of an `i32` have a sign, and those of a `u32` have none. |
| `dot2`                            | `dot2(a, b, c)`                     | `c` and the sum of the products of the two halves of the words `a` and `b`, which are `i32`.                                               |
| `avg_floor`, `avg_ceil`           | `avg_floor(a, b)`, `avg_ceil(a, b)` | Half of the sum, rounded down or up, without overflow.                                                                                     |
| `abs_diff`                        | `abs_diff(a, b)`                    | The distance of two integers, as a type without sign.                                                                                      |
| `round_shift`                     | `round_shift(x, by)`                | `x / 2**by` for a constant `by`, rounded to the nearest integer, and up in the middle of two.                                              |
| `mul_wide`                        | `mul_wide(a, b)`                    | The lower and the upper half of the product, as two values.                                                                                |
| `clmul`                           | `clmul(a, b)`                       | The lower and the upper half of the product without carries.                                                                               |
| `add_carry`                       | `add_carry(a, b, carry)`            | `a + b + carry` and the carry for the next word of a longer number. `carry` is a `u1`.                                                     |
| `sub_borrow`                      | `sub_borrow(a, b, borrow)`          | `a - b - borrow` and the borrow for the next word. `borrow` is a `u1`.                                                                     |
| `philox`                          | `philox(counter, key=None)`         | Four words of 32 random bits for each counter (four words) and key (two words, or zero), from Philox4x32-10.                               |
| `uniform`                         | `uniform(bits)`                     | A random number from 0 up to 1, exclusive, from 32 random bits for `f32` or 64 for `f64`.                                                  |
| `normal`                          | `normal(a, b)`                      | Two random numbers with mean 0 and variance 1, from two words of 32 random bits.                                                           |
| `sort`                            | `sort(*vals)`                       | Sorts several values at each place. The first result has the least. A NaN may end up at any place.                                         |
| `shuffle`                         | `shuffle(x, lanes, y=None)`         | A vector of the lanes of `x` with the given constant numbers, in this order. Numbers from the count of lanes on are those of `y`.          |
| `lookup`                          | `lookup(table, index)`              | The lane of a vector that each element of `index` names.                                                                                   |
| `compress`                        | `compress(x, mask)`                 | The lanes of a vector where `mask` is true, moved to the front, then zeros.                                                                |
| `expand`                          | `expand(x, mask)`                   | The first lanes of a vector, moved to the places where `mask` is true. Others are zero.                                                    |

## Control flow

Kernels have ordinary `for`, `while` and `if`; see
[Loops and conditions](../../python/flow.md).

| Name   | Signature                                           | Meaning                                                                                                                                                                         |
| ------ | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `loop` | `loop(start, stop=None, step=1, *, parallel=False)` | The numbers from `start` up to `stop`, exclusive, for a `for` that runs with the kernel. `step` is a positive constant. `parallel=True` states that no iteration needs another. |
| `func` | `func(function)`                                    | Lets the control flow of a helper work on values of the kernel.                                                                                                                 |
| `Loop` | class                                               | What `loop` returns.                                                                                                                                                            |
