//! The Vulkan backend of Yo.
//!
//! [`devices`] finds the devices of this machine. Each [`Vulkan`] compiles kernels
//! that were lowered for its capabilities to SPIR-V, without a compiler in between,
//! and runs them on a queue of its own.
//!
//! - `check` rejects what a device lacks. `emit` translates kernels to modules of
//!   `spv`: `num` has the operations on numbers, `f64` two of them that need more
//!   care, and `mem` those on memory.
//! - `gpu` finds and opens devices, `heap` divides their memory, `code` compiles,
//!   and `queue` records and submits work.
//! - `load` turns shaders that somebody wrote by hand into modules, and checks them.
//! - `dev` joins them behind the contract of [`yo_device`].
//!
//! # Why not LLVM
//!
//! LLVM has a backend for SPIR-V, but in version 23.1.7 it cannot compile these kernels:
//!
//! - Yo passes buffers by address, and LLVM lacks the capability and the memory model
//!   for that: `inttoptr` gives a module that `spirv-val` rejects. The change that adds
//!   them, llvm/llvm-project#216919, is not merged.
//! - Even with descriptors, a comparison and exchange, a vector read from an array of
//!   numbers, and an integer read from an array of floats end the process, as do
//!   saturating sums and counts of leading zeros.
//! - Relaxed atomics are rejected by `spirv-val`. Those that acquire and release are fine,
//!   if they name the scope `device` or `workgroup`.
//!
//! # Shaders by hand
//!
//! [`Device::load`](yo_device::Device::load) makes a kernel from a module of SPIR-V, or
//! from HLSL or GLSL if `dxc` or `glslc` is installed. It is launched like any other: the
//! queue orders launches by the access of the parameters, which the caller states.
//!
//! The entry point is a compute shader. It is named `main`, unless it is the only one. A
//! point of the grid is one workgroup, whose size the shader chooses. Push constants have:
//!
//! | Offset     | Bytes | Contents                                             |
//! | ---------- | ----- | ---------------------------------------------------- |
//! | 0          | 12    | the extents of the grid                              |
//! | 12         | 4     | nothing                                              |
//! | 16 + 8 * k | 8     | argument `k`: an address, or a number with zeros     |
//!
//! Compilers put numbers of 4 bytes side by side, so each one after the first needs its
//! offset, as in `[[vk::offset(40)]] uint n`.
//!
//! Devices have at least 128 bytes, which are 14 arguments, and Yo uses up to 256. If the
//! arguments do not fit, offset 16 has the address of a buffer with all of them, 8 bytes
//! apart.
//!
//! ```no_run
//! use yo_device::{Device, Lang, Source};
//! use yo_vulkan::Vulkan;
//! use yo_yl::{Access, Param, Scalar};
//!
//! const TWICE: &str = r"
//! struct Args { uint3 grid; uint none; uint64_t from, to; uint n; };
//! [[vk::push_constant]] Args args;
//!
//! [numthreads(64, 1, 1)]
//! void main(uint3 id : SV_DispatchThreadID) {
//!     if (id.x >= args.n) return;
//!     float x = vk::RawBufferLoad<float>(args.from + 4 * uint64_t(id.x));
//!     vk::RawBufferStore<float>(args.to + 4 * uint64_t(id.x), 2 * x);
//! }";
//!
//! # fn main() -> yo_device::Result<()> {
//! let device = Vulkan::open(0)?;
//! let twice = device.load(&Source {
//!     name: "twice",
//!     lang: Lang::Hlsl,
//!     code: TWICE.as_bytes(),
//!     params: &[
//!         Param::ptr("from", Scalar::F32, Access::Read),
//!         Param::ptr("to", Scalar::F32, Access::Write),
//!         Param::scalar("n", Scalar::I32),
//!     ],
//!     subgroup: 0,
//! })?;
//!
//! let (from, to) = (device.alloc(4000)?, device.alloc(4000)?);
//! device.launch(&*twice, [1000_u32.div_ceil(64), 1, 1], &[from.addr, to.addr, 1000])?;
//! # Ok(())
//! # }
//! ```
//!
//! Loading fails if the module is no SPIR-V for Vulkan 1.3, names a capability that the
//! device lacks or Yo leaves off, has a workgroup beyond the limits, or uses bindings. If
//! `spirv-val` is installed, it checks everything else that can be seen without running
//! the code. The author has to guarantee what nobody can check:
//!
//! - The shader touches memory only within the buffers of its arguments, and only as the
//!   parameters state.
//! - It ends. Loops without an end stop the device, and the desktop with it.
//! - Workgroups of one launch do not depend on each other.

mod check;
mod code;
mod dev;
mod emit;
mod f64;
mod gpu;
mod heap;
mod load;
mod mem;
mod num;
mod queue;
mod spv;

pub use code::Kernel;
pub use dev::{Vulkan, devices};
