# Yo

[![CI](https://github.com/yuzmh/yo/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/ci.yml)
[![Wheels](https://github.com/yuzmh/yo/actions/workflows/wheels.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/wheels.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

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

The Python package is named `yothon`. Each [release](https://github.com/yuzmh/yo/releases)
has wheels for Python 3.11 and newer, which contain LLVM and need nothing else:

| System  | Processors                                                        |
|---------|-------------------------------------------------------------------|
| Linux   | x86-64, ARM64, RISC-V 64, POWER (little-endian)                   |
| Alpine  | x86-64, ARM64                                                     |
| macOS   | ARM64                                                             |
| Windows | x86-64, ARM64                                                     |

```sh
pip install yothon-0.1.0-<platform>.whl
```

### From source

This needs Rust 1.95, and LLVM 23 with its headers and `llvm-config`. Cargo fetches
[LLVR](https://github.com/yuzmh/llvr), the interface to LLVM, by itself.

```sh
git clone https://github.com/yuzmh/yo && cd yo
python -m venv .venv
. .venv/bin/activate
pip install "maturin[patchelf]" numpy
maturin develop --profile python
```

If the first `llvm-config` in `PATH` belongs to another version, set
`LLVM_SYS_231_PREFIX` to the prefix of LLVM 23. In this repository,
`.cargo/config.toml` sets it to `/usr`.

For Rust, depend on the crate `yo`:

```toml
[dependencies]
yo = { git = "https://github.com/yuzmh/yo" }
yo-yl = { git = "https://github.com/yuzmh/yo" }
```

## Devices and levels

| Name  | Runs kernels                                  |
|-------|-----------------------------------------------|
| `ref` | in an interpreter, which reports most mistakes |
| `cpu` | on all cores, compiled by LLVM                 |

A level says how much work goes into fast code:

```python
quick = yo.device("cpu")
slow = yo.device("cpu", level="max")
```

| Level       | Optimizer of Yo | LLVM | For                                       |
|-------------|:---------------:|:----:|-------------------------------------------|
| `none`      | no              | O2   | finding out whether Yo breaks a kernel    |
| `balanced`  | yes             | O2   | almost everything; the default            |
| `max`       | yes             | O3   | kernels that were measured to gain by it  |

O3 takes up to twice as long, and none of the kernels in our benchmark runs faster
with it.

## Kernels

One language covers three styles, from tiles down to threads:

```python
# Tiles broadcast as arrays of NumPy do.
@yl.kernel(math="fast")
def softmax(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), N: yl.const):
    i = yl.range(N)
    e = yl.exp(x[i] - x[i].max())
    y[i] = e / e.sum()


# Loops and conditions of Python run with the kernel, if they depend on its values.
@yl.kernel
def collatz(steps: yl.ptr(yl.i32)):
    n = yl.group_id() + 1
    count = yl.i32(0)
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        count += 1

    steps[yl.group_id()] = count


# Threads of a group share memory.
@yl.kernel
def reverse(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
    yl.group(threads=64)
    t = yl.thread_id()
    local = yl.shared(yl.i32, 64)
    base = yl.group_id() * 64

    local[t] = x[base + t]
    yl.barrier()
    y[base + t] = local[63 - t]


y = dev.empty(4)
softmax[1](dev.zeros(4), y, N=4)
assert y.tolist() == [0.25] * 4

steps = dev.empty(8, yl.i32)
collatz[8](steps)
assert steps.tolist() == [0, 1, 7, 2, 5, 8, 16, 3]
```

Integers down to one bit are packed in memory, and tiles of them are computed in whole
words. There are functions of `f32` and `f64`, products of bytes, sorting, hashes and
random numbers; `help(yl)` lists them.

Arrays are tensors too. Expressions wait until somebody needs them, and then become one
kernel:

```python
x = dev.normal((4, 8), seed=1)
variance = ((x - x.mean(1, keepdims=True)) ** 2).mean(1)
assert variance.shape == (4,)
```

A kernel can show what it became:

```python
kernel = add.compile(dev, B=256)
print(kernel.opt)
```

## Mistakes

Some things cost too much to check on `cpu`: an index out of bounds, two groups that
write the same element, or a division of integers by zero. They damage memory or end
the process. Run a new kernel on `ref` first, or give accesses `boundary=True`.

## Documentation

The guide and the reference for Python and Rust are in [docs/](docs/index.md). MkDocs
with Material shows them as a site:

```sh
mkdocs serve
```

## Rust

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

## Rules

Most optimizations are equations, which are tested on all small numbers and handed to
an SMT solver where it can prove them:

```rust,ignore
rules! {
    use crate::lang;
    /// Boolean algebra on words.
    pub static BIT;

    x & ~x => 0;
    (x | C) & D => x & D | C & D;
    x + C if x & C == 0 => x |disjoint C;

    for (a, o) in [(&, |), (|, &)] {
        x a (x o y) => x;
    }
}
```

## Workspace

| Crate          | Contents                                                       |
|----------------|----------------------------------------------------------------|
| `crates/yl`    | Yolang, the representation, with a verifier and an interpreter |
| `crates/rule`  | the matcher of rewrite rules; `crates/mac` has their notation  |
| `crates/ana`   | facts about values, aliasing, strides                          |
| `crates/opt`   | the rules, the passes, and the split of tiles                  |
| `crates/device`| the contract between Yo and a device                           |
| `crates/llvm`  | the translation to LLVM                                        |
| `crates/cpu`   | the CPU: compilation, cache, threads                           |
| `crates/yo`    | devices, arrays and kernels for users of Rust                  |
| `crates/py`    | the Python module                                              |

```sh
cargo test --workspace
YO_DEVICE=cpu python python/tests/run.py
cargo bench -p yo-cpu --bench speed
cargo doc --workspace --no-deps --open
```

## License

Yo is under the [MIT license](LICENSE). Its wheels contain LLVM, which is under the
[Apache License 2.0 with LLVM exceptions](ci/LLVM.txt).
