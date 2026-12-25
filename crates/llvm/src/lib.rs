//! LLVM generation from Yolang through LLVR.
//!
//! [`translate`] turns a kernel that `yo-opt` lowered into an LLVM module with one
//! public function, [`ENTRY`]. It runs the grid points of a part of one row.
//!
//! ```
//! use llvr::{Context, Verify};
//! use yo_yl::{Access, Builder, Op, Param, Scalar, Ty};
//!
//! let mut b = Builder::new("double");
//! let x = b.param(Param::ptr("x", Scalar::F32, Access::ReadWrite));
//! let i = b.group_id(0);
//! let v = b.load(Ty::F32, x, i);
//! let w = b.binary(Op::FAdd, v, v);
//! b.store(x, i, w);
//!
//! let ctx = Context::new();
//! let module = yo_llvm::translate(&ctx, &b.finish(), "")?;
//! module.verify().expect("the module is valid");
//! # Ok::<_, yo_device::Error>(())
//! ```

mod body;
mod cache;
mod emit;
mod gpu;
mod mem;
mod unit;
mod word;

pub use cache::{Cache, Key, key};
pub use emit::{emit, failed, pipeline, version};
pub use gpu::{divide, gpu, tail};
pub use mem::scratch;
pub use unit::{ENTRY, Entry, translate};
