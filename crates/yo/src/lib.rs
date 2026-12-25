//! Compilation and execution of Yo kernels.
//!
//! [`open`] gives a [`Device`] by its name. A device holds [`Array`]s, and compiles
//! kernels of Yolang into [`Kernel`]s, each of them once. A launch checks its
//! arguments against what the kernel promises about its parameters.
//!
//! A [`Program`] is a kernel in the typed language of [`yo_lang`]. It is compiled for each
//! combination of types and constants that it is launched with.
//!
//! ```
//! use yo::{Arg, Level, open};
//! use yo_yl::{Access, Builder, Op, Param, Scalar, Ty};
//!
//! let mut b = Builder::new("double");
//! let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
//! let i = b.group_id(0);
//! let v = b.load(Ty::I32, x, i);
//! let v = b.binary(Op::Add, v, v);
//! b.store(x, i, v);
//!
//! let device = open("ref", Level::Balanced)?;
//! let x = device.array(Scalar::I32, 4)?;
//! x.fill(21)?;
//!
//! let double = device.compile(&b.finish())?;
//! double.launch([4, 1, 1], &[Arg::Array(&x)])?;
//!
//! let mut out = [0; 16];
//! x.read(&mut out)?;
//! assert_eq!(out[..4], 42i32.to_le_bytes());
//! # Ok::<_, yo::Error>(())
//! ```

mod array;
mod code;
mod dev;
mod dot;
mod fun;
mod fuse;
mod kernel;
mod npy;
mod ops;
mod plan;
mod show;
mod sim;
mod spec;
mod tensor;
mod tune;

pub use array::Array;
pub use dev::{Device, open};
pub use fun::Fun;
pub use kernel::{Arg, Kernel, access, overlaps};
pub use ops::{Operand, max, min};
pub use spec::{Args, Asked, Draft, Given, Key, Program, Reader, Spec, Stats, Variant};
pub use tensor::{At, Tensor, pack, unpack};
pub use tune::{Pick, Trial, Tuned, Tuner};
pub use yo_device::{Caps, Error, Kind, Result};
pub use yo_lang::{DType, Element, Num};
pub use yo_opt::{Level, Report};

/// Tests the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
mod readme {}

/// Tests the examples of the Rust guide, `docs/rust/index.md`.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/rust/index.md")]
mod guide {}

/// Tests the examples of the Rust guide, `docs/rust/devices.md`.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/rust/devices.md")]
mod devices {}

/// Tests the examples of the Rust guide, `docs/rust/builder.md`.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/rust/builder.md")]
mod builder {}

/// Tests the examples of the Rust guide, `docs/rust/lang.md`.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/rust/lang.md")]
mod lang {}

/// Tests the examples of the Rust guide, `docs/rust/optimize.md`.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/rust/optimize.md")]
mod optimize {}

/// Tests the examples of the Rust guide, `docs/rust/rules.md`.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/rust/rules.md")]
mod rules {}
