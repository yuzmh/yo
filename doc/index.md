# Yo

Yo compiles kernels written in Python to vectorized, multithreaded machine code for CPUs, and to
code for GPUs of AMD and NVIDIA. It also has arrays with the operators of NumPy, whose expressions become
kernels. The library has an interface in C, uses MLIR and LLVM, and works from C without Python.

```python
import yothon as yo


@yo.jit
def matmul(a, b, y):
    i, j, k = yo.axes(y, b.shape[0])
    y[i, j] = yo.sum(a[i, k] * b[k, j], k)


dev = yo.device("cpu")
a = dev.ones((256, 512))
b = dev.full((512, 128), 2.0)
y = dev.empty((256, 128))

matmul(a, b, y)
assert y[0, 0].item() == 1024.0
```

The [quick start](start.md) explains this step by step.

This is version 0.5. The interface is not stable yet and may still change, but large changes before
the stable version are not expected. The
[changes](https://github.com/yuzmh/yo/blob/main/CHANGELOG.md) of each version are listed.

## Where to go next

| You want to                          | Read                                                 |
| ------------------------------------ | ---------------------------------------------------- |
| install Yo                           | [Install](install.md)                                |
| see the main features in ten minutes | [Quick start](start.md)                              |
| write kernels in Python              | [Python guide](python/index.md)                      |
| copy a complete kernel               | [Cookbook](python/cookbook.md)                       |
| look up a Python name                | [Python reference](python/reference.md)              |
| use Yo from C or C++                 | [C guide](c/index.md), [C reference](c/reference.md) |
| know what happens to a kernel        | [How it works](how/pipeline.md)                      |
| know what Yo cannot do               | [Limits and FAQ](faq.md)                             |
