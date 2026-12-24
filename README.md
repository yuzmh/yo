# Yo

[![CI](https://github.com/yuzmh/yo/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/ci.yml)
[![Docs](https://github.com/yuzmh/yo/actions/workflows/docs.yml/badge.svg)](https://yuzmh.github.io/yo/)
[![Wheels](https://github.com/yuzmh/yo/actions/workflows/wheels.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/wheels.yml)

Fast kernels, written in Python. Yo compiles a Python function to vector code for your
processor and runs it on all cores. It also has lazy tensors, which become kernels, and
an interface for Rust.

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = a[i] + b[i]


dev = yo.device("cpu")
a = dev.ones(1024)
b = dev.full(1024, 2.0)
y = dev.empty(1024)

add[4](a, b, y, B=256)
assert y.tolist() == [3.0] * 1024
```

`add[4]` launches four groups. Each of them computes a tile of `B` elements, whose
indices are `yl.range(B)`. `B` is a constant: every value of it gives a kernel of its
own, which is compiled at the first launch and then kept.

## Installation

Each [release](https://github.com/yuzmh/yo/releases) has wheels for Python 3.11 and
newer on Linux, macOS and Windows, which need nothing else:

```sh
pip install yothon-0.1.0-<platform>.whl
```

[Install](https://yuzmh.github.io/yo/install/) tells how to build Yo from its source, with Rust and LLVM 23.

## Kernels

| In a kernel                                     | What it does                                 |
|-------------------------------------------------|----------------------------------------------|
| `yl.ptr(yl.f32)`, `yl.const`, `yl.scalar(...)`   | parameters: arrays, constants, numbers       |
| `yl.range(B)`, `yl.group_id()`                   | the elements of a tile, the number of a group |
| `x[i]`, `yl.load`, `yl.store`                    | memory, with masks and checks of bounds      |
| `.sum()`, `.max()`, `yl.scan`                    | reductions and scans                         |
| `for`, `while`, `if`                             | control flow that depends on values          |
| `yl.exp`, `yl.sin`, `yl.popcount`, ...           | functions of floats, integers and bits       |
| `yl.u1` to `yl.i64`, `yl.f16`, `yl.f32`, `yl.f64` | types, also narrower than a byte             |

`yo.device("cpu")` compiles for the processor, with `level="max"` for more work of the
compiler. `yo.device("ref")` interprets a kernel and finds mistakes. `yo.tune` finds
the fastest constants.

## Tensors

Arrays also compute on their own, as those of NumPy do. An expression waits until
somebody needs it, and then becomes one kernel:

```python
x = dev.normal((4, 8), seed=1)
variance = ((x - x.mean(1, keepdims=True)) ** 2).mean(1)
assert variance.shape == (4,)
```

## Mistakes

An index out of bounds, two groups that write the same element, or a division of
integers by zero damage memory or end the process. Run a new kernel on the device `ref`
first, an interpreter that finds most of them, or give accesses `boundary=True`.

## Rust

```toml
[dependencies]
yo = { git = "https://github.com/yuzmh/yo" }
yo-yl = { git = "https://github.com/yuzmh/yo" }
```

```rust
use yo::{Arg, Level, open};
use yo_yl::{Access, Builder, Op, Param, Scalar, Ty};

fn main() -> yo::Result<()> {
    let mut b = Builder::new("double");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let v = b.binary(Op::Add, v, v);
    b.store(x, i, v);

    let device = open("cpu", Level::Balanced)?;
    let x = device.array(Scalar::I32, 4)?;
    x.fill(21)?;

    let double = device.compile(&b.finish())?;
    double.launch([4, 1, 1], &[Arg::Array(&x)])?;

    let mut out = [0; 16];
    x.read(&mut out)?;
    assert_eq!(out[..4], 42i32.to_le_bytes());

    Ok(())
}
```

## Documentation

[yuzmh.github.io/yo](https://yuzmh.github.io/yo/) has the guide and the reference for
Python and Rust.

## License

[MIT](LICENSE). The wheels contain LLVM, under the
[Apache License 2.0 with LLVM exceptions](ci/LLVM.txt).
