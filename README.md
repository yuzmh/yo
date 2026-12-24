# Yo

[![CI](https://github.com/yuzmh/yo/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/ci.yml)
[![Wheels](https://github.com/yuzmh/yo/actions/workflows/wheels.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/wheels.yml)

Fast kernels, written in Python. Yo traces a kernel once for each specialization,
optimizes it with rewrite rules, and compiles it with LLVM. The compiler and the
runtime are in Rust, and work without Python too.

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

[Install](docs/install.md) tells how to build Yo from its source, with Rust and LLVM 23.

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

## More

- [Documentation](docs/index.md) of the language, the tensors, and the crates. `mkdocs
  serve` shows it as a site.
- [AGENTS.md](AGENTS.md) has the conventions, and the checks before a commit.

## License

[MIT](LICENSE). The wheels contain LLVM, under the
[Apache License 2.0 with LLVM exceptions](ci/LLVM.txt).
