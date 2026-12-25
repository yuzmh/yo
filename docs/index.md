# Yo

Yo compiles kernels written in Python to vectorized, multithreaded machine code for CPUs,
and to code for GPUs of AMD. It also has arrays with the operators of NumPy, whose
expressions become kernels. The compiler is written in Rust, uses LLVM, and works from Rust
without Python.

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

The [quick start](start.md) explains this kernel line by line.

Yo is young: there is no release yet, and its interface still changes.

## Where to go next

| You want to                          | Read                                                                                      |
| ------------------------------------ | ----------------------------------------------------------------------------------------- |
| build Yo                             | [Install](install.md)                                                                     |
| see the main features in ten minutes | [Quick start](start.md)                                                                   |
| write kernels in Python              | [Python guide](python/index.md)                                                           |
| look up a Python name                | [Python reference](reference/python/index.md)                                             |
| use Yo from Rust                     | [Rust guide](rust/index.md), [Rust reference](reference/rust/index.md)                    |
| know what happens to a kernel        | [How it works](how/pipeline.md), and [Yolang](yolang/index.md), its intermediate language |
| know what Yo cannot do               | [Limits and FAQ](faq.md)                                                                  |
