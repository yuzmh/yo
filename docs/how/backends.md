# Backends

A backend turns a lowered kernel into code that a device runs. Yo has three kinds of devices today:

| Device | Backend                                           | How the code runs                                                                    |
| ------ | ------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `ref`  | the interpreter in `yo::sim` and `yo_yl::Machine` | one group after another, on one thread; it checks each access and stops at an error  |
| `cpu`  | `yo-cpu`, with `yo-llvm` and LLVR                 | machine code from LLVM, JIT-compiled in memory, the groups spread over a thread pool |
| `rocm` | `yo-rocm`, with `yo-llvm`, LLVR and HIP           | machine code from LLVM, run by a GPU of AMD, one launch after another                |

## The CPU backend

`yo_cpu::Cpu` implements the `Device` trait of `yo-device`. It makes kernels with
`yo_llvm::translate`, and compiles them with LLVM at the level that was chosen for the device.
Memory of the device is memory of the process, aligned to 64 bytes. A launch runs the groups of the
grid on a pool of threads.

The level of a device is passed to the backend when it opens, so a device of `level="max"` runs
O3 and one of `level="none"` runs O2 on code that Yo did not optimize; see
[Devices and levels](../python/devices.md).

Compiled code is kept on disk; see [Caches](pipeline.md#caches).

## The backend for GPUs of AMD

`yo_rocm::Rocm` runs kernels through HIP, the runtime of ROCm. It opens `libamdhip64` when the
device is opened, so the same program or wheel runs on computers without ROCm.

- **Code.** LLVM writes an object file for the chip of the card, such as `gfx1032`. The library
  `amd_comgr`, which comes with HIP, links it, and HIP loads the result. The disk cache keeps the
  linked file. `amd_comgr` brings an LLVM of its own, whose symbols have another version than those
  of the LLVM that Yo uses.
- **Registers.** LLVM 23 may write over registers when it moves some of them to memory. Code for a
  GPU that does so is made again, in the end by a simpler allocator, which is slower but correct.
- **Order.** All copies and launches go into one stream of HIP, which runs them in order. A launch
  returns before the kernel ends. An array that is freed can be given out again at once, since
  what uses it next comes later in the stream.
- **Memory.** The device reserves large blocks and divides them. Freed memory stays reserved for the
  next arrays. If the card is full, the device waits for it, gives back all blocks without arrays,
  and tries once more.
- **Copies.** They go through memory of the host that the card can read by itself, 8 MB for each
  direction. A write returns as soon as its bytes are there. Large copies are split, so that the
  host and the card work at the same time.
- **Checks.** Before a launch, each pointer has to lead into an array of the device. What the kernel
  does from there is not checked, as on `cpu`. If the card fails, the next call returns the
  error, and the device cannot be used any more.

## Writing a new backend

A new backend implements `yo_device::Device`. See [Writing a backend](../rust/backend.md).
