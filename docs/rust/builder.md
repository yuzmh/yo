# Building kernels

A kernel is a `Func` of Yolang. The `Builder` of `yo_yl` builds one, and appends instructions in
order:

```rust
use yo::{Arg, Level, open};
use yo_yl::{Access, Builder, Flags, Op, Param, Scalar, Ty};

let mut b = Builder::new("abs_row_sum");
let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
let y = b.param(Param::ptr("y", Scalar::I32, Access::Write));
let n = b.param(Param::scalar("n", Scalar::I32));

let g = b.group_id(0);
let zero = b.int(Ty::I32, 0);
let one = b.int(Ty::I32, 1);
let base = b.binary(Op::Mul, g, n);

// A loop that carries the sum of the row.
let sum = b.for_loop([zero, n, one], &[zero], Flags::NONE, |b, k, carried| {
    let at = b.binary(Op::Add, base, k);
    let v = b.load(Ty::I32, x, at);
    vec![b.binary(Op::Add, carried[0], v)]
});

// A condition: the magnitude of the sum.
let negative = b.binary(Op::Slt, sum[0], zero);
let magnitude = b.branch(
    negative,
    |b| vec![b.binary(Op::Sub, zero, sum[0])],
    |_| vec![sum[0]],
);
b.store(y, g, magnitude[0]);

let device = open("ref", Level::Balanced)?;
let func = b.finish();
assert!(yo_yl::verify(&func).is_ok());
let kernel = device.compile(&func)?;

let x = device.array(Scalar::I32, 6)?;
x.write(&[1i32, 2, -10, 4, 5, 6].map(i32::to_le_bytes).concat())?;
let y = device.array(Scalar::I32, 2)?;
kernel.launch([2, 1, 1], &[Arg::Array(&x), Arg::Array(&y), Arg::Bits(3)])?;

let mut out = [0u8; 8];
y.read(&mut out)?;
assert_eq!(out[..4], 7i32.to_le_bytes());
assert_eq!(out[4..], 15i32.to_le_bytes());
# Ok::<_, yo::Error>(())
```

## Values, types and operations

- `b.param(Param::ptr(name, elem, access))` declares an array parameter. `access` is `Read`,
  `Write` or `ReadWrite`. `Param::scalar(name, elem)` declares a number.
- `b.int(ty, v)` and `b.real(ty, v)` make constants, and `b.bits(ty, bits)` a constant from its
  bits. For vectors and tiles, `ty` is the shape, as `Ty::vector(elem, lanes)` or `b.tile(elem, dims)`.
- `b.binary(op, a, b)` and `b.unary(op, a)` append an operation. `b.elem(op, args, flags)` takes any
  number of operands and flags, such as `Flags::NSW` for a sum that does not wrap.
- `b.cast(op, v, to)` converts, with `Op::SToF`, `Op::FToS` and so on, and `b.resize` widens or
  narrows an integer.
- `b.select(cond, a, b)` chooses per element, without a branch.
- `b.group_id(dim)` and `b.grid(dim)` give the index of the group and the extent of the grid.
- `b.load(ty, ptr, idx)`, `b.store(ptr, idx, v)`, and the masked forms `load_mask` and `store_mask`.
- `b.alloc(space, elem, count)` allocates memory of the group or the thread.
- `b.reduce(op, v, axes)` combines the elements of a tile along the axes that the bit set names, or the
  lanes of a vector.
- `b.splat(v, ty)` repeats a scalar, `b.broadcast(v, ty)` a tile, and `b.iota(ty)` has the number of each
  element.
- `b.vector(lanes)` makes a vector of scalars, and `b.lane(v, k)` takes one out. `b.lookup(table, index)` and
  `b.compress(v, mask)` move lanes.
- `b.push(inst)` appends any other instruction. The modules `yo_yl::math` and `yo_yl::word` have functions
  that are made of several.

The operations are listed with their semantics in [Yolang operations](../yolang/ops.md).

## Loops

`for_loop(bounds, init, flags, body)` appends a counted loop. `bounds` is the first value, the
exclusive end and the step, all of type `i32` or `i64`. `init` gives the values that the loop
carries. The body gets the counter and the carried values, and returns the next values of the
carried ones. The loop returns the final values.

In the example, `sum` carries the running total: the body adds one element and hands the total
on. `Flags::PARALLEL`, which states that no iteration needs another, is the one flag of a loop;
use `Flags::NONE` when the iterations depend on each other.

When the body of the loop has to be built in several steps, use `open` and `close`. `open` gives
the counter and the carried values, and the instructions that follow are the body. `close` ends it
with the next values, and `end` does the same with flags.

`repeat(init, body)` runs a body while its first result is true. The body returns that condition
first, then the next values of the carried ones.

## Conditions

`branch(cond, then, other)` appends a condition. Each arm is a closure that appends its
instructions, and returns the values it gives. Both arms return values of the same types, and
the branch returns the values of the arm that ran. The example uses it to take the magnitude.

A value that exists only in one arm is not visible after the branch. Compute what the code after
the branch needs, and return it from both arms.

## Checking and printing

`yo_yl::verify(&func)` checks that the kernel is well formed: types, operands and structure. It
returns `Invalid` with the place of the problem. `println!("{func}")` prints the kernel in the
text form that [Yolang](../yolang/text.md) describes.
