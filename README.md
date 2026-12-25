# Yo

[![CI](https://github.com/yuzmh/yo/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/ci.yml)
[![Docs](https://github.com/yuzmh/yo/actions/workflows/docs.yml/badge.svg)](https://yuzmh.github.io/yo/)
[![Wheels](https://github.com/yuzmh/yo/actions/workflows/wheels.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/wheels.yml)

Yo is a kernel compiler for Python and Rust. It turns Python functions into vectorized,
multithreaded machine code for the host CPU, and evaluates lazy tensor expressions with the
same compiler. Code generation relies on LLVM.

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

`add[4]` launches the kernel over four groups, and `yl.range(B)` gives the indices of the
`B` elements that each group computes. Constants such as `B` are compiled into the kernel:
Yo builds one variant for each value and caches it.

## Installation

There is no release yet. Building the Python package takes Rust 1.95, LLVM 23 and
Python 3.11, or newer versions of Rust and Python:

```sh
git clone https://github.com/yuzmh/yo
cd yo
python -m venv .venv && . .venv/bin/activate
pip install "maturin[patchelf]" numpy
maturin develop --profile python
```

The [installation guide](https://yuzmh.github.io/yo/install/) covers other setups.

## Kernels

| API                                               | Purpose                                      |
| ------------------------------------------------- | -------------------------------------------- |
| `yl.ptr`, `yl.const`, `yl.scalar`                 | array, constant and scalar parameters        |
| `def f[T](x: yl.ptr(T))`                          | kernels that are generic over types          |
| `yl.range`, `yl.group_id`                         | indices within a tile, and of the group      |
| `x[i]`, `yl.load`, `yl.store`                     | memory access, optionally masked or bounded  |
| `.sum()`, `.max()`, `yl.scan`                     | reductions and scans                         |
| `for`, `while`, `if`                              | control flow on values known only at runtime |
| `yl.exp`, `yl.sin`, `yl.popcnt`, ...              | math and bit manipulation                    |
| `yl.u1` to `yl.i64`, `yl.f16`, `yl.f32`, `yl.f64` | integer and floating-point types             |

Kernels run on one of two devices:

- `yo.device("cpu")` compiles them for the host processor. `level` selects how much time
  goes into optimization.
- `yo.device("ref")` interprets them, and reports errors such as accesses out of bounds and
  conflicting writes.

Compiled kernels do not check their accesses by default, so run new code on `ref` first.
`yo.tune` searches for the fastest values of a kernel's constants.

## Tensors

Arrays support NumPy-style expressions. They are evaluated on demand, and fused into kernels:

```python
x = dev.normal((4, 8), seed=1)
variance = ((x - x.mean(1, keepdims=True)) ** 2).mean(1)
assert variance.shape == (4,)
```

## Rust

The compiler and the runtime are Rust crates that work without Python:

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

Guides and API references for Python and Rust are at
[yuzmh.github.io/yo](https://yuzmh.github.io/yo/).

## License

[MIT](LICENSE). Wheels include LLVM, which is under the
[Apache License 2.0 with LLVM exceptions](ci/LLVM.txt).
