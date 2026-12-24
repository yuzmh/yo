//! The Vulkan backend of Yo.
//!
//! [`devices`] finds the devices of this machine. Each [`Vulkan`] compiles kernels
//! that were lowered for its capabilities to SPIR-V, without a compiler in between,
//! and runs them on a queue of its own.
//!
//! - `spv` writes modules, `emit` translates kernels, `num` the operations on
//!   numbers, `f64` two that need more care, and `mem` those on memory.
//! - `gpu` finds and opens devices, `heap` divides their memory, `code` compiles,
//!   and `queue` records and submits work.
//! - `dev` joins them behind the contract of [`yo_device`].

mod code;
mod dev;
mod emit;
mod f64;
mod gpu;
mod heap;
mod mem;
mod num;
mod queue;
mod spv;

pub use code::Kernel;
pub use dev::{Vulkan, devices};
