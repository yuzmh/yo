# Devices

A device holds arrays and runs kernels. There are three kinds:

| Name     | What it is                                         |
| -------- | -------------------------------------------------- |
| `"cpu"`  | the processor, with one thread for each core       |
| `"rocm"` | the first GPU of AMD. `"rocm:1"` is the second one |
| `"cuda"` | the first GPU of NVIDIA, and `"cuda:1"` the second |

```python
import yothon as yo

dev = yo.device("cpu")
x = dev.ones(4)
assert x.device is dev
```

The same name gives the same device. It stays open as long as it, one of its arrays or one of its
kernels exists. Other values of `threads` or `cache` give another one, whose arrays do not mix with
the first. A device that is not there raises `yo.Error`, which says what is missing.
`yo.device_count("rocm")` and `yo.device_count("cuda")` are the numbers of GPUs.

`yo.device("cpu", threads=2)` uses at most two threads, and `cache=False` does not keep compiled
kernels on disk.

Several threads of Python can use one device. They take turns: while a kernel compiles, or runs on
`cpu`, the other threads of Python wait. The kernel itself uses all threads of the processor.

## What a device can do

`dev.info` tells about the hardware:

```python
info = dev.info
print(info["name"], info["cores"], info["vector_bits"], info["memory_bytes"])
```

| Entry                              | Meaning                                                   |
| ---------------------------------- | --------------------------------------------------------- |
| `name`, `chip`                     | what the hardware is called, and its architecture         |
| `is_gpu`                           | whether it is a GPU                                       |
| `cores`                            | cores of a processor, or units of a GPU as it counts them |
| `vector_bits`                      | the width of a vector                                     |
| `l1_bytes`, `l2_bytes`, `l3_bytes` | the caches. A size that is not known is 0.                |
| `memory_bytes`                     | the memory of the device                                  |

`dev.supports(dtype)` tells whether kernels can compute with a type. If not, such a kernel raises
`yo.Error` when it is compiled. Yo does not replace a type by another one that is slower, with one
exception: `bf16` on a processor without instructions for it. `cuda` has the types of `rocm`, apart
from the conversions of floats with 8 bits.

| Type                                             | `cpu`                        | `rocm`                                                         |
| ------------------------------------------------ | ---------------------------- | -------------------------------------------------------------- |
| integers up to 128 bits                          | yes                          | yes                                                            |
| `f16`, `bf16`, `f32`                             | yes                          | yes                                                            |
| `f64`                                            | yes                          | without [functions](math.md#functions-of-floats) such as `exp` |
| `f80`                                            | x86-64 only                  | no, also not in memory                                         |
| `f128`                                           | no, but arrays can hold it   | no, but arrays can hold it                                     |
| `f8e5m2`, `f8e4m3fn`, `f8e5m2fnuz`, `f8e4m3fnuz` | no                           | conversions, on accelerators with instructions for them        |
| other small floats                               | no, but arrays can hold them | no, but arrays can hold them                                   |

Elements of a type that a device does not compute with can still be stored, copied and chosen, and
`bitcast` gives their bits.


```python
if not dev.supports("f128"):
    try:
        (dev.ones(4, "f128") + 1).eval()
    except yo.Error as error:
        print(error)
```

## Work that is not done yet

A kernel on a GPU runs while Python goes on. Kernels start in the order of their launches, and
reading an array waits for it. So this is only needed for measurements, and for memory that
something else reads:

- `dev.sync()` waits until all work is done;
- `dev.is_idle` tells whether it is, without waiting.

On `cpu`, a kernel is done when the call returns.

## Memory

`dev.memused` is how many bytes arrays, kernels and the memory kept for later take. Memory of arrays
that are gone is used again for the next ones. `dev.trim()` gives it back to the system, and forgets
the kernels of [lazy expressions](tensors.md#lazy-expressions):

```python
x = dev.zeros(1 << 22)
x.fill(0)
used = dev.memused
del x
dev.trim()
assert dev.memused < used
```

## Other libraries on the GPU

`dev.queue` is the address of the `hipStream_t` or `CUstream` that all work of a GPU goes through,
and 0 for `cpu`. Work that another library puts there runs in order with the kernels of Yo. `x.ptr` is the
address of an array, and [`dev.wrap`](arrays.md#without-a-copy) uses memory of the other library.
