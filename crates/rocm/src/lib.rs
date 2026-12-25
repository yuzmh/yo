//! The backend of Yo for GPUs of AMD.
//!
//! [`Rocm`] compiles kernels with LLVM, and runs them through HIP, the runtime of ROCm.
//! The libraries of ROCm are opened when a device is, so that programs start without
//! them. There is only ROCm for Linux.

mod card;
mod chip;
mod code;
mod grid;
mod heap;
mod hip;
mod link;
mod load;
mod ring;
mod rocm;
mod unit;

pub use rocm::Rocm;
