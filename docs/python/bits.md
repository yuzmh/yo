# Bits, multiword arithmetic and random numbers

Integers in a kernel have a width, and the functions here work on their bits. They
apply to scalars, vectors and tiles alike.

## Counting and moving bits

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def bits(y: yl.ptr(yl.i64)):
    y[0] = yl.i64(yl.popcnt(yl.i32(255)))       # ones: 8
    y[1] = yl.i64(yl.clz(yl.u32(1)))            # zeros above the top one: 31
    y[2] = yl.i64(yl.ctz(yl.i32(8)))            # zeros below the lowest one: 3
    y[3] = yl.i64(yl.rotl(yl.u8(129), 1))       # rotated left in 8 bits: 3
    y[4] = yl.i64(yl.fshl(yl.u32(1), yl.u32(0), yl.u32(4)))  # shifted as one: 16
    y[5] = yl.i64(yl.bitrev(yl.u8(1)))          # the opposite order: 128


dev = yo.device("ref")
y = dev.zeros(6, yl.i64)
bits[1](y)
assert y.tolist() == [8, 31, 3, 3, 16, 128]
```

| Function        | Meaning                                                              |
| --------------- | -------------------------------------------------------------------- |
| `popcnt(x)`     | the number of ones                                                   |
| `clz(x)`        | the number of zeros above the highest one; the width for zero        |
| `ctz(x)`        | the number of zeros below the lowest one; the width for zero         |
| `bitrev(x)`     | the bits in the opposite order                                       |
| `bswap(x)`      | the bytes in the opposite order                                      |
| `rotl(x, by)`   | the bits rotated to the left; `by` is taken modulo the width         |
| `fshl(a, b, c)` | the upper bits of `a:b`, shifted to the left by `c` modulo the width |
| `pdep(x, mask)` | the lowest bits of `x`, in order, put where `mask` has ones          |
| `pext(x, mask)` | the bits of `x` where `mask` has ones, moved to the lowest places    |

`bswap` takes integers of 8 to 64 bits. `pext(pdep(x, m), m)` is `x` if `x` fits in the ones of `m`.

## Saturation, averages and halves of products

| Function             | Result                                                                         |
| -------------------- | ------------------------------------------------------------------------------ |
| `add_sat(a, b)`      | the sum that stops at the limits of the type                                   |
| `sub_sat(a, b)`      | the difference that stops at the limits                                        |
| `abs_diff(a, b)`     | the distance of two integers, as an unsigned type                              |
| `avg_floor(a, b)`    | half of the sum, rounded down, without overflow                                |
| `avg_ceil(a, b)`     | half of the sum, rounded up, without overflow                                  |
| `mulhi(a, b)`        | the upper half of the product                                                  |
| `mul_wide(a, b)`     | the lower and the upper half of the product, as two values                     |
| `round_shift(x, by)` | `x / 2**by` for a constant `by`, rounded to the nearest integer; a tie goes up |

```python
@yl.kernel
def sats(y: yl.ptr(yl.i64)):
    y[0] = yl.i64(yl.add_sat(yl.u8(250), yl.u8(10)))   # 255
    y[1] = yl.i64(yl.sub_sat(yl.u8(3), yl.u8(10)))     # 0
    y[2] = yl.i64(yl.abs_diff(yl.i32(-3), yl.i32(4)))  # 7
    y[3] = yl.i64(yl.mulhi(yl.u32(0x80000000), yl.u32(4)))  # 2


dev = yo.device("ref")
y = dev.zeros(4, yl.i64)
sats[1](y)
assert y.tolist() == [255, 0, 7, 2]
```

## Multiword arithmetic

A number wider than the type has to be split into words. `mul_wide` returns the lower and
upper word. `add_carry` and `sub_borrow` take a Boolean carry or borrow, and return a
word and the carry or borrow for the next one:

```python
@yl.kernel
def wide(y: yl.ptr(yl.i64)):
    lo, hi = yl.mul_wide(yl.u32(0xFFFFFFFF), yl.u32(2))
    y[0] = yl.i64(lo)     # 4294967294
    y[1] = yl.i64(hi)     # 1
    s, carry = yl.add_carry(yl.u32(0xFFFFFFFF), yl.u32(1), yl.u1(0))
    y[2] = yl.i64(s)      # 0
    y[3] = yl.i64(carry)  # 1


dev = yo.device("ref")
y = dev.zeros(4, yl.i64)
wide[1](y)
assert y.tolist() == [4294967294, 1, 0, 1]
```

`clmul(a, b)` gives the lower and the upper half of the carry-less product, in which partial
products are combined by exclusive or. It is the building block of some checksums and of Galois fields.

## Dot products of bytes

`dot4(a, b, c)` adds `c` to the four products of the bytes of the words `a` and `b`. The
bytes of an `i32` have a sign, those of a `u32` have none. The result is a `u32` if both words are, and
else an `i32`. `dot2` does the same with two products of the 16-bit halves of `i32` words. Neural
networks and some codecs use them.

## Hashing

`mix(x)` is a hash of an integer of 32 or 64 bits, with as many bits. Different numbers have
different hashes.

## Random numbers

`yl.philox(counter, key)` gives four words of 32 random bits for each counter and key
(Philox4x32-10). Results for different counters or keys are independent, and equal
ones give the same bits on every device. The counter has four words and the key two, all of 32
bits; without a key, it is zero. Put the element number in the first counter
word and a step number in the second:

```python
@yl.kernel
def noise(y: yl.ptr(yl.f32), seed: yl.u32, B: yl.const):
    i = yl.range(B)
    bits = yl.philox([yl.u32(i), yl.u32(0), yl.u32(0), yl.u32(0)], [seed, yl.u32(0)])[0]
    y[i] = yl.uniform(bits)
```

`yl.uniform(bits)` turns random bits into a float from 0 up to 1, exclusive: 32 of them into an
`f32`, and 64 into an `f64`.
`yl.normal(a, b)` turns two words of 32 random bits into two normal numbers with mean 0
and variance 1. For arrays of random numbers, use the methods of the device, which are
described in [Tensors](tensors.md).
