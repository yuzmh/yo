# Yo

Yo runs compute kernels on CPUs and on Vulkan devices. You write a kernel in Python.
Yo traces it once for each combination of types and constants it is called with,
optimizes the result with rewrite rules, and compiles it to machine code with LLVM
or to SPIR-V for a GPU. The compiler and the runtime are written in Rust. Rust can
use them without Python.

A kernel is an ordinary Python function with annotated parameters:

```python
import yo
import yo.lang as yl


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

Read it like this:

- `@yl.kernel` turns the function into a kernel. Nothing runs yet.
- `yl.ptr(yl.f32)` says that `a` is an array of 32-bit floats on the device.
- `B: yl.const` is a constant. Each value of `B` gets a kernel of its own.
- `add[4]` launches the kernel for a grid of four groups. Each group computes a
  tile of `B` elements, whose indices `yl.range(B)` give.
- `yo.device("cpu")` opens the processor as a device. `dev.ones`, `dev.full` and
  `dev.empty` make arrays on it.

[The first kernel](python/kernels.md) explains the grid, launches and the variants
in detail.

## Where to go next

| You want to                                | Read                                              |
|--------------------------------------------|---------------------------------------------------|
| install Yo                                 | [Install](install.md)                              |
| write kernels in Python                    | [Python guide](python/index.md)                    |
| look up a Python name                      | [Python reference](reference/python/index.md)      |
| write kernels or use the crates from Rust  | [Rust guide](rust/index.md)                        |
| look up a Rust crate                       | [Rust reference](reference/rust/index.md)          |
| know the language that kernels become      | [Yolang](yolang/index.md)                          |
| know what happens to a kernel              | [How it works](how/pipeline.md)                    |
| know what Yo cannot do                     | [Limits and FAQ](faq.md)                           |

## Status

Yo is young. It has one CPU backend, which compiles with LLVM 23, and one GPU backend
for Vulkan 1.3. Its tests run kernels on the reference interpreter and the CPU, and
on Vulkan where a driver is present. GPUs other than a Radeon RX 6600 and the software
driver lavapipe have not been tested.
