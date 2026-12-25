# Writing a backend

A backend is a type that implements the trait `yo_device::Device`. It owns memory, compiles lowered
kernels, and runs them. The contract is in the documentation of `yo-device`, and these are the
methods:

```rust
pub trait Device: Send + Sync {
    fn caps(&self) -> &Caps;
    fn alloc(&self, bytes: usize) -> Result<Mem>;
    fn free(&self, mem: Mem);
    fn write(&self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()>;
    fn read(&self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()>;
    fn compile(&self, func: &Func) -> Result<Box<dyn Code>>;
    fn launch(&self, code: &dyn Code, grid: [u32; 3], args: &[u64]) -> Result<()>;
    fn sync(&self) -> Result<()>;
}
```

What each method has to do:

- `caps` describes the device: its kind (`Kind::Cpu` for a device where a group is one thread,
  `Kind::Gpu` for one with many threads in each group), its vector width, its thread limits, its
  shared memory, and which types it has. The optimizer asks `Caps` what to lower.
- `alloc` reserves memory aligned to 64 bytes, with undefined contents. `free` gives it back once the
  kernels that use it have ended.
- `write` and `read` copy bytes. `read` waits for the launches so far. Launches may return before the
  kernel has ended, and take effect in order.
- `compile` takes a lowered `Func`, which uses only what `caps` allows, and returns code. `Code` has a
  text (assembly or an intermediate form) and a size in bytes.
- `launch` runs the code for each point of the grid. `args` has one word for each parameter: the
  address of a buffer, or the bits of a number widened with zeros. The code touches memory only inside
  the buffers of its arguments.
- `sync` waits for all launches.

Yo checks the arguments of a launch before it reaches the backend. A backend can rely on the number,
the types and the alignment of the arguments, and on the access that each parameter declares.

Use `yo_cpu::Cpu` as a model. It compiles through LLVM and runs the groups on a thread pool. A backend
that is not compiled by LLVM still gets the lowered kernel from `yo_opt::optimize`, and only the
translation to its own code is new.

`yo::Device::new(name, level, Arc::new(backend))` makes a device of it, which has arrays, tensors and
kernels like any other. If the kind is `Kind::Cpu`, the host has to see the memory at the addresses
that `alloc` returns. Tensors choose their tiles by the kind, too.

To open the device by name, add it to `connect` in `crates/yo/src/dev.rs`, which is the only place
that knows the backends.
