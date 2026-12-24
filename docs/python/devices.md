# Devices and levels

A _device_ is where arrays live and where kernels run. You open one with `yo.device`:

```python
import yothon as yo

ref = yo.device("ref")
cpu = yo.device("cpu")
```

| Name  | Runs kernels                                                                                                                                          |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ref` | in an interpreter, one group after another. It is slow, and it reports most mistakes: accesses out of bounds, undefined results and divisions by zero |
| `cpu` | on the processor, compiled by LLVM, with the groups spread over its cores                                                                             |

An unknown name raises `yo.Error`, which lists the names that exist.

The same name and level always give the same device, so `yo.device("cpu") ==
yo.device("cpu")` is true. Devices have these properties:

| Property      | Meaning                                                             |
| ------------- | ------------------------------------------------------------------- |
| `name`        | the name that opened the device                                     |
| `description` | what the device is, as its maker names it                           |
| `kind`        | `"cpu"` for a processor                                             |
| `max_threads` | the most threads that one group may have; see [Threads](threads.md) |

```python
dev = yo.device("cpu")
print(dev.name, dev.kind, dev.max_threads)
```

`dev.sync()` waits for all the work that the device has started. Reading an array
waits for the work on it, so you need `sync` only to time a launch.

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

With `max`, LLVM runs O3. O3 takes up to twice as long to compile, and in the benchmark
of the repository none of the kernels ran faster with it. So measure before you choose
`max`, with the same arrays and launches, and compare the times of several runs.

The level is part of the device, so a kernel compiled for `cpu` and `level="max"` is a
different variant from the same kernel with the default level. A device with
`level="none"` is useful in tests, to check that a kernel gives the same results
with and without the optimizer.
