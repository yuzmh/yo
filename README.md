<div align="center">

<img src="https://raw.githubusercontent.com/yuzmh/yo/main/docs/assets/logo.svg" alt="The logo of Yo" width="112">

# Yo

[![CI](https://github.com/yuzmh/yo/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/ci.yml)
[![Docs](https://github.com/yuzmh/yo/actions/workflows/docs.yml/badge.svg)](https://yuzmh.github.io/yo/)
[![Wheels](https://github.com/yuzmh/yo/actions/workflows/wheels.yml/badge.svg)](https://github.com/yuzmh/yo/actions/workflows/wheels.yml)

</div>

Yo compiles kernels written in Python to vectorized, multithreaded machine code for CPUs,
and to code for GPUs of AMD. It also has arrays with the operators of NumPy, whose
expressions become kernels. LLVM generates the code.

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

`add[4]` runs four groups, which are spread over the cores. Each one computes `B` elements,
and `yl.range(B)` is their indices. `B` is a constant: every value of it gives a kernel of
its own, which is compiled once.

Yo is young, and its interface still changes.

[Installation](#installation) | [Quick start](https://yuzmh.github.io/yo/start/) | [Documentation](https://yuzmh.github.io/yo/)

## Kernels

Loops and conditions may depend on values that are known only when the kernel runs:

```python
@yl.kernel
def collatz(steps: yl.ptr(yl.i32)):
    n = yl.group_id() + 1
    count = 0

    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        count += 1

    steps[yl.group_id()] = count


steps = dev.empty(8, yl.i32)
collatz[8](steps)
assert steps.tolist() == [0, 1, 7, 2, 5, 8, 16, 3]
```

There are also reductions and scans, masked and bounds-checked accesses, atomics, vectors,
and functions for math, bits and random numbers.

## Type parameters

A kernel can leave its types open. `yl.Float` permits every floating-point type, and
`yl.Vec(T, N)` is a vector of `N` numbers, such as a point or a color:

```python
@yl.kernel
def move[T: yl.Float, N: int](points: yl.ptr(yl.Vec(T, N)), by: yl.Vec(T, N)):
    i = yl.group_id()
    points[i] = points[i] + by


points = dev.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], yl.f64)
move[2](points, (10, 20, 30))
assert points.tolist() == [[10.0, 20.0, 30.0], [11.0, 22.0, 33.0]]
```

The brackets need Python 3.12. In Python 3.11, `typing.TypeVar` does the same.

## Tensors

Arrays compute without a kernel too. An expression runs when its result is needed, and Yo
fuses its operations:

```python
x = dev.normal((1000, 3), mean=5.0, seed=1)
z = (x - x.mean(axis=0)) / x.std(axis=0)

assert z.shape == (1000, 3)
assert abs(z.mean().item()) < 1e-3
```

`dev.array` takes NumPy arrays, and `z.numpy()` returns one.

## Tuning

`yo.tune` launches a kernel with different constants, and returns the fastest:

```python
best = yo.tune(add, lambda B: 1024 // B, (a, b, y), B=[64, 256, 1024])
print(best.constants, best.seconds)
```

## Generated code

`asm` is the machine code of a compiled kernel, and `yl` and `opt` show it before and after
the optimizer of Yo:

```python
print(add.compile(dev, B=256).asm)
```

On a processor with AVX2, the loop of `add` consists of instructions such as these:

```asm
vmovaps	-192(%rdi,%r8,4), %ymm0
vaddps	-192(%rsi,%r8,4), %ymm0, %ymm0
vmovaps	%ymm0, -192(%rdx,%r8,4)
```

## Platforms and types

|              |                                                                                  |
| ------------ | -------------------------------------------------------------------------------- |
| Devices      | `cpu`, `rocm` for GPUs of AMD on Linux, and `ref`, an interpreter for mistakes   |
| Linux, glibc | x86-64, ARM64                                                                    |
| Linux, musl  | x86-64, ARM64                                                                    |
| Windows      | x86-64, ARM64                                                                    |
| Python       | 3.11 or newer                                                                    |
| Integers     | `u1` (Boolean), `u2`, `u4`, `u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, `i64` |
| Floats       | `f16`, `bf16`, `f32`, `f64`                                                      |

These are the platforms for which wheels are built. There are none for macOS.

Kernels on `cpu` do not check their accesses unless they ask for it. Run a new kernel on
`yo.device("ref")` first, which stops at the first access out of bounds.

## Installation

There is no release yet, neither on PyPI nor on GitHub. Building Yo takes Rust 1.95, LLVM 23
and Python 3.11, or newer versions of Rust and Python:

```sh
git clone https://github.com/yuzmh/yo
cd yo
python -m venv .venv && . .venv/bin/activate
pip install "maturin[patchelf]" numpy
maturin develop --profile python
```

See [Install](https://yuzmh.github.io/yo/install/) if LLVM is not in `/usr`. Programs in Rust
use the compiler without Python: see the [Rust guide](https://yuzmh.github.io/yo/rust/).

## License

[MIT](LICENSE). Wheels include LLVM, which is under the
[Apache License 2.0 with LLVM exceptions](ci/LLVM.txt).
