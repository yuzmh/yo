# The typed language

The `Builder` of Yolang has no signs, no conversions on its own and no shapes that broadcast. The
crate `yo-lang` has them. It is the language that kernels in Python are written in, with the
same functions and the same rules. `yo::Program` compiles and launches kernels that use it:

```rust
use yo::{Level, Program, Tensor, open};
use yo_lang::{DType, Elem, Generic, Param};

// y[i] = a * x[i] + 1, for f32 and f64.
let axpy = Program::new(
    "axpy",
    vec![Generic::of("T", &[DType::F32, DType::F64])],
    vec![
        Param::ptr("x", Elem::var(0)),
        Param::ptr("y", Elem::var(0)),
        Param::scalar("a", Elem::var(0)),
        Param::constant("B"),
    ],
    |t, args| {
        let (x, y) = (args.ptr("x")?, args.ptr("y")?);
        let i = t.range(args.int("B")?, 0)?;
        let v = t.mul(t.load(x, i)?, args.value("a")?)?;

        t.store(y, i, t.add(v, 1)?)
    },
)?;

let device = open("ref", Level::Balanced)?;
let x = Tensor::new(&device, &[1.0f32, 2.0, 3.0, 4.0], &[4])?;
let y = Tensor::empty(&device, &[4], DType::F32)?;

// Two groups, each with B = 2 elements.
axpy.launch([2, 1, 1], &[(&x).into(), (&y).into(), 10.into(), 2.into()], &[])?;

assert_eq!(y.to_vec::<f32>()?, [11.0, 21.0, 31.0, 41.0]);
assert_eq!(axpy.spec().stats().misses, 1);
# Ok::<_, yo::Error>(())
```

The closure is the body of the kernel. It runs when a launch needs a variant that does not exist
yet: one for each combination of types, constants, device, alignment and overlap of the arrays.
Later launches find the variant in a cache. `Program::compile` makes a variant ahead of time.

If a kernel divides by the length of an array, or its code depends on a size in another way that
matters, sizes that come back get a kernel of their own in the background; see
[Sizes](../python/kernels.md#sizes). `Program::prepare` gives a `Launch`, whose `compile` does that
at once, `Variant::sized` lists these kernels, and `Program::sized(false)` turns them off.

## Parameters

| Parameter                         | A launch gives                                                     |
| --------------------------------- | ------------------------------------------------------------------ |
| `Param::ptr(name, elem)`          | a `Tensor`; the kernel gets a copy if its elements have gaps       |
| `Param::scalar(name, elem)`       | a number, or `Given::Nums` with a number for each lane of a vector |
| `Param::ranged(name, elem, a, b)` | an integer from `a` to `b`, which the launch checks                |
| `Param::constant(name)`           | a number that is known while the kernel is compiled                |

The elements `elem` are one of these:

- a type, such as `DType::F32`
- several types, such as `DType::FLOAT`, of which an array has one. `&[]` stands for all.
- `Elem::var(k)`, the type parameter at position `k` of the list
- vectors of these: `Elem::from(DType::F32).vec(Lanes::Is(4))`, or `Lanes::Var(k)` for a number of
  lanes that is a type parameter, `Generic::int("N")`. The last axis of the array has the lanes.

The types of the arrays tell what type parameters stand for. If they do not, the last argument of
`launch` names them: `&[("T", Given::Type(DType::F32))]`. The body asks with `args.dtype("T")` and
`args.int("N")`.

## Values and operators

The body gets a `Trace`, which is the kernel under construction. Its methods take values and
numbers, append instructions, and return a `Value`. They fail with a `Fault` if a rule of the
language forbids the operation, so most calls end with `?`:

```rust
use yo_lang::{DType, Fault, Trace};
use yo_yl::Flags;

let t = Trace::new("example", Flags::NONE);
let x = t.pointer("x", DType::I16, None)?;
let y = t.pointer("y", DType::F32, None)?;
let i = t.range(8, 0)?;

// An i16 becomes an f32 on its own, as an f32 has all of its values.
let v = t.add(t.load(x, i)?, t.load(y, i)?)?;
assert_eq!(v.dtype, DType::F32);

// An i32 does not. A cast converts to any type.
let error = t.add(i, v).unwrap_err();
assert!(matches!(error, Fault::Type(_)));

let v = t.add(t.cast(i, DType::F32)?, v)?;
t.store(y, i, t.sqrt(t.max(v, 0)?)?)?;
# Ok::<_, Fault>(())
```

The texts of errors name functions as Python has them, such as `yl.f32(x)` for `t.cast(x, F32)`.

Shapes follow NumPy. `t.range(8, 0)` is a tile with 8 elements, and scalars broadcast to it.
`t.iota`, `t.reshape`, `t.permute`, `t.broadcast_to`, `t.reduce` and `t.scan` work on tiles, and
`t.vec`, `t.splat`, `t.lane` and `t.shuffle` on vectors.

## Loops and conditions

A loop takes the variables that it changes, and its body returns their next values. A condition
returns the values of the side that runs:

```rust
use yo::{Level, Program, Tensor, open};
use yo_lang::{DType, Param};

// The number of steps until x reaches 1, by the rule of Collatz.
let steps = Program::new(
    "steps",
    vec![],
    vec![Param::ptr("x", DType::U32), Param::ptr("y", DType::U32)],
    |t, args| {
        let g = t.group_id(0)?;
        let x = t.load(args.ptr("x")?, g)?;

        let [_, n] = t.while_loop(
            [x.into(), t.cast(0, DType::U32)?.into()],
            |[x, _]| t.gt(x, 1),
            |[x, n]| {
                let odd = t.eq(t.and(x, 1)?, 1)?;
                let [x] = t.branch(
                    odd,
                    || Ok([t.add(t.mul(x, 3)?, 1)?.into()]),
                    || Ok([t.shr(x, 1)?.into()]),
                )?;

                Ok([x, t.add(n, 1)?.into()])
            },
        )?;

        t.store(args.ptr("y")?, g, n)
    },
)?;

let device = open("ref", Level::Balanced)?;
let x = Tensor::new(&device, &[1u32, 6, 27], &[3])?;
let y = Tensor::empty(&device, &[3], DType::U32)?;
steps.launch([3, 1, 1], &[(&x).into(), (&y).into()], &[])?;

assert_eq!(y.to_vec::<u32>()?, [0, 8, 111]);
# Ok::<_, yo::Error>(())
```

`t.for_loop(Loop::new(0, n).step(2), [..], |k, [..]| ..)` counts, and gives the counter `k` to its body.
A number of Rust has no type yet, and a variable that starts as one is an i32 or f32, or what the body
makes of it. The cast above starts with a u32.

A value from inside of a block is gone after it, unless the block returns it. A body may run several
times, as the first run finds the types of the variables. So it should have no other effects.

## Memory

`t.load(p, i)` and `t.store(p, i, v)` access elements, or vectors if the pointer has lanes. An index
out of bounds is an error of the kernel. `t.load_with` and `t.store_with` take a `Guard`, which leaves
elements out: `Guard::INSIDE` those out of bounds, and `Guard::mask(m)` those where `m` is false.
`t.shared` and `t.private` give memory of a group or thread, and `t.atomic` updates an element that
several groups change.

## Without `Program`

`Trace::finish` returns a `Traced`. Its `func` is the kernel in Yolang, which `Device::compile` takes
like one from the [`Builder`](builder.md). `yo::Spec` is the part of `Program` that knows neither closures nor
numbers. It is for hosts that have constants of their own, as the Python package has.
