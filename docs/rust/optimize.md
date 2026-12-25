# Optimizing and inspecting

`Device::compile` runs the optimizer of the device, and the backend, on a kernel. The
optimizer is `yo_opt::optimize`, which you can call yourself to see each step:

```rust
use yo_device::{Caps, Level};
use yo_opt::optimize;
use yo_yl::{Access, Builder, Op, Param, Scalar, Ty};

let mut b = Builder::new("double");
let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
let i = b.group_id(0);
let v = b.load(Ty::I32, x, i);
let v = b.binary(Op::Add, v, v);
b.store(x, i, v);
let func = b.finish();

let device = yo::open("cpu", Level::None)?;
let caps: Caps = device.caps().clone();
let (optimized, report) = optimize(&func, &caps, Level::Balanced)?;
assert!(!report.versioned);
println!("{optimized}");
# Ok::<_, Box<dyn std::error::Error>>(())
```

`optimize(f, caps, level)` returns the lowered kernel and a `Report`. The report has the
statistics of the simplifier (`stats`), and two flags: `versioned`, if a copy without bounds
checks was made, and `packed`, if narrow elements are computed in words.

A compiled kernel keeps what the optimizer did:

| Method            | Gives                                                 |
| ----------------- | ----------------------------------------------------- |
| `kernel.source()` | the kernel as it was given                            |
| `kernel.func()`   | the kernel after optimization                         |
| `kernel.report()` | the `Report` of `optimize`                            |
| `kernel.text()`   | the machine code, or what the device has in its place |
| `kernel.bytes()`  | the size of the code in bytes                         |

## Levels

`Level` has three values, which the devices take at `open`:

| Level             | Meaning                                                                                                                           |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `Level::None`     | Yo does only what the backend needs. It helps to find out whether the optimizer breaks a kernel                                   |
| `Level::Balanced` | everything that pays for most kernels; LLVM runs O2. This is the default                                                          |
| `Level::Max`      | as `Balanced`, but LLVM runs O3 and tries harder to choose instructions. Compiling takes longer, and only some kernels are faster |

The levels are the same in Python, where they are the strings `"none"`, `"balanced"` and `"max"`.
Compare them on your kernel by launching it on each, as described in [Devices and levels](../python/devices.md).

## Inspecting a kernel

`println!("{func}")` prints a `Func` in the text form of [Yolang](../yolang/text.md). A kernel from
`compile` is printed the same way with `kernel.func()`. Use the source and the optimized kernel side by
side to see what each pass did.
