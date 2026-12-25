# Rust guide

The Rust side of Yo is a set of crates, one for each part of the compiler, with the crate
`yo` on top. Use `yo` to open a device, make arrays and launch kernels. Use `yo-yl` to build
kernels in Yolang yourself, and `yo-lang` to write them with the types and rules of
Python kernels. Everything the Python package does is in these crates, so a
Rust program can do it without Python.

The crates, from the bottom up:

| Crate               | Folder                      | What it holds                                                                    |
| ------------------- | --------------------------- | -------------------------------------------------------------------------------- |
| `yo-yl`             | `crates/yl`                 | the Yolang representation: types, operations, `Func`, `Builder`, the interpreter |
| `yo-lang`           | `crates/lang`               | the typed language of kernels: `Trace`, `DType`, parameters and type parameters  |
| `yo-rule`, `yo-mac` | `crates/rule`, `crates/mac` | the `rules!` macro and the matcher of rewrite rules                              |
| `yo-ana`            | `crates/ana`                | facts about values: bits, ranges, aliasing, strides, liveness                    |
| `yo-opt`            | `crates/opt`                | rule catalogs, the simplifier, tile distribution, lowering and `optimize`        |
| `yo-device`         | `crates/device`             | the contract between Yo and devices: `Device`, `Caps`, `Level`                   |
| `yo-llvm`           | `crates/llvm`               | Yolang to LLVM IR                                                                |
| `yo-cpu`            | `crates/cpu`                | the CPU device: JIT, the cache on disk, the thread pool                          |
| `yo-rocm`           | `crates/rocm`               | the device for GPUs of AMD: HIP, memory, copies                                  |
| `yo`                | `crates/yo`                 | devices by name, arrays, kernels and launches, tensors and tuning                |
| `yo-py`             | `crates/py`                 | the Python bindings, the module `yothon._yo`                                     |

The first kernel in Rust doubles the elements of an array:

```rust
use yo::{Arg, Level, open};
use yo_yl::{Access, Builder, Op, Param, Scalar, Ty};

let mut b = Builder::new("double");
let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
let i = b.group_id(0);
let v = b.load(Ty::I32, x, i);
let v = b.binary(Op::Add, v, v);
b.store(x, i, v);

let device = open("ref", Level::Balanced)?;
let x = device.array(Scalar::I32, 4)?;
x.fill(21)?;

let double = device.compile(&b.finish())?;
double.launch([4, 1, 1], &[Arg::Array(&x)])?;

let mut out = [0; 16];
x.read(&mut out)?;
assert_eq!(out[..4], 42i32.to_le_bytes());
# Ok::<_, yo::Error>(())
```

Read the steps in order:

1. `Builder::new` starts a kernel named `double`. `b.param` declares a parameter: a pointer to
   `i32` elements that the kernel reads and writes.
2. `b.group_id(0)` is the index of this group along the first axis of the grid. Each group
   handles one element.
3. `b.load`, `b.binary` and `b.store` read the element, add it to itself, and write it back.
4. `open("ref", Level::Balanced)` gives the device `ref`. `device.array` makes an array of four
   `i32` elements, and `fill` sets them all to 21.
5. `device.compile` optimizes and compiles the kernel. `launch` runs it with a grid of four
   groups and the argument `x`.
6. `read` copies the elements back. Reading waits for the launches.

## Guide

- [Devices and arrays](devices.md): opening devices, arrays, launches, and errors.
- [The typed language](lang.md): kernels with types, broadcasting and type parameters.
- [Building kernels](builder.md): the `Builder`, parameters, loops and conditions.
- [Optimizing and inspecting](optimize.md): levels, the report, and the text of a kernel.
- [Writing a backend](backend.md): the `Device` trait, to run kernels on a new target.
- [Writing rules](rules.md): the `rules!` macro, to add rewrites.

For the crates and their main types, see the [Rust reference](../reference/rust/index.md).
