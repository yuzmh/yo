# Backends

A backend turns a lowered kernel into code that a device runs. Yo has two devices today:

| Device | Backend                                           | How the code runs                                                                    |
| ------ | ------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `ref`  | the interpreter in `yo::sim` and `yo_yl::Machine` | one group after another, on one thread; it checks each access and stops at an error  |
| `cpu`  | `yo-cpu`, with `yo-llvm` and LLVR                 | machine code from LLVM, JIT-compiled in memory, the groups spread over a thread pool |

## The CPU backend

`yo_cpu::Cpu` implements the `Device` trait of `yo-device`. It makes kernels with
`yo_llvm::translate`, and compiles them with LLVM at the level that was chosen for the device.
Memory of the device is memory of the process, aligned to 64 bytes. A launch runs the groups of the
grid on a pool of threads.

The level of a device is passed to the backend when it opens, so a device of `level="max"` runs
O3 and one of `level="none"` runs O2 on code that Yo did not optimize; see
[Devices and levels](../python/devices.md).

Compiled code is kept on disk; see [Caches](pipeline.md#caches).

## Writing a new backend

A new backend implements `yo_device::Device`. See [Writing a backend](../rust/backend.md).
