# yo-cpu

The CPU device.

- `Cpu` implements `Device`. `Cpu::new(level)` opens it with the cache of the user, and
  `Cpu::with_cache(dir, level)` takes the cache folder, or no cache with `None`.
- The JIT compiles the module of `yo-llvm` in memory, at the level of the device.
- The cache keeps compiled kernels as `.o` files, named by a key, in `yo/cpu` under the cache folder.
- The pool runs the groups of a launch on the threads of the processor.

See [Backends](../../how/backends.md).
