# Devices and levels

A _device_ is where arrays live and where kernels run. You open one with `yo.device`:

```python
import yothon as yo

ref = yo.device("ref")
cpu = yo.device("cpu")
```

| Name   | Runs kernels                                                                                                            |
| ------ | ----------------------------------------------------------------------------------------------------------------------- |
| `ref`  | in an interpreter, one group after another. It is slow, and it stops at accesses out of bounds and undefined operations |
| `cpu`  | on the processor, compiled by LLVM, with the groups spread over its cores                                               |
| `rocm` | on a GPU of AMD, compiled by LLVM and run by ROCm. `rocm:1` is the second card, and `rocm` the same as `rocm:0`         |

The same name and level always give the same device, so `yo.device("cpu") ==
yo.device("cpu")` is true. Devices have these properties:

| Property      | Meaning                                                             |
| ------------- | ------------------------------------------------------------------- |
| `name`        | the name that opened the device                                     |
| `description` | what the device is, such as its processor                           |
| `kind`        | `"cpu"` for a processor, `"gpu"` for a GPU                          |
| `max_threads` | the most threads that one group may have; see [Threads](threads.md) |

```python
dev = yo.device("cpu")
print(dev.name, dev.kind, dev.max_threads)
```

`dev.sync()` waits for all the work that the device has started. Reading an array
waits for it too, so you need `sync` only to time a launch, or to read memory that NumPy
[shares](arrays.md#numpy).

## GPUs

`rocm` needs a card of AMD and ROCm; see [Install](../install.md#gpus). It was tested on a Radeon
RX 6600 (`gfx1032`). Kernels compile for `gfx9` to `gfx12`, but other chips have not run any.

Some things differ from `cpu`:

- A launch returns before the kernel has ended. Reading an array waits for it.
- The memory of the card is not that of the host, so `numpy()` copies, and `numpy(copy=False)` raises
  an error.
- Memory of arrays that are gone stays reserved for new ones until the device is closed or the card is
  full.
- An error of the card, such as an access outside of its memory, shows up in a later call. After it,
  the device cannot be used any more.

## Levels

The level says how much work goes into the code of a device. It is a keyword argument:

```python
quick = yo.device("cpu")                    # level="balanced", the default
slow = yo.device("cpu", level="max")
bare = yo.device("cpu", level="none")
```

| Level      | Yo's optimizer | LLVM | Use it for                                              |
| ---------- | -------------- | ---- | ------------------------------------------------------- |
| `none`     | off            | O2   | finding out whether the optimizer of Yo breaks a kernel |
| `balanced` | on             | O2   | almost everything; the default                          |
| `max`      | on             | O3   | kernels that were measured to be faster with it         |

O3 takes longer to compile, and makes only some kernels faster. So measure before you choose
`max`, with the same arrays and launches, and compare the times of several runs.

The level is part of the device, so a kernel compiled for `cpu` and `level="max"` is a
different variant from the same kernel with the default level.
