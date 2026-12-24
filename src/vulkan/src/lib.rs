//! The Vulkan backend of Yo.
//!
//! [`devices`] finds the devices of this machine. Each [`Vulkan`] compiles kernels
//! that were lowered for its capabilities to SPIR-V, without a compiler in between,
//! and runs them on a queue of its own.
//!
//! - `spirv` writes modules, `emit` translates kernels, `arith` the operations on
//!   numbers, `double` two that need more care, and `access` those on memory.
//! - `gpu` finds and opens devices, `memory` divides their memory, `kernel` compiles,
//!   and `queue` records and submits work.
//! - `device` joins them behind the contract of [`yo_device`].

mod access;
mod arith;
mod device;
mod double;
mod emit;
mod gpu;
mod kernel;
mod memory;
mod queue;
mod spirv;

pub use device::{Vulkan, devices};
pub use kernel::Kernel;
