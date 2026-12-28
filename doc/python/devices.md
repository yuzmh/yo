# Devices

A device holds arrays and runs kernels. There are two kinds:

| Name     | What it is                                         |
| -------- | -------------------------------------------------- |
| `"cpu"`  | the processor, with one thread for each core       |
| `"rocm"` | the first GPU of AMD. `"rocm:1"` is the second one |

```python
import yothon as yo

dev = yo.device("cpu")
x = dev.ones(4)
assert x.device is dev
```

The same name gives the same device. It stays open as long as it, one of its arrays or one of its
kernels exists. A device that is not there raises `yo.Error`, which says what is missing.
`yo.device_count("rocm")` is the number of GPUs.

`yo.device("cpu", threads=2)` uses at most two threads, and `cache=False` does not keep compiled
kernels on disk.

## What a device can do

`dev.info` tells about the hardware:

```python
info = dev.info
print(info["name"], info["cores"], info["vector_bits"], info["memory_bytes"])
```

It has `name`, `chip`, `is_gpu`, `cores`, `vector_bits`, `l1_bytes`, `l2_bytes`, `l3_bytes` and
`memory_bytes`. A size that is not known is 0.

`dev.supports(dtype)` tells whether kernels can compute with a type. If not, such a kernel raises
`yo.Error` when it is compiled. Yo does not replace a type by another one that is slower, with one
exception: `bf16` on a processor without instructions for it.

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

`dev.queue` is the address of the `hipStream_t` that all work of a GPU goes through, and 0 for
`cpu`. Work that another library puts there runs in order with the kernels of Yo. `x.ptr` is the
address of an array, and [`dev.wrap`](arrays.md#without-a-copy) uses memory of the other library.
