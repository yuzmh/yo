//! Yolang (YL), the intermediate language of Yo.
//!
//! A [`Func`] is one kernel in SSA form with structured control flow: loops and
//! conditions are instructions that own blocks, so dominance is nesting and there
//! is no control flow graph. Values are scalars, SIMD vectors or tiles, which are
//! arrays that a whole group computes together.
//!
//! ```
//! use yo_yl::{Access, Builder, Op, Param, Scalar, Ty};
//!
//! let mut b = Builder::new("double");
//! let x = b.param(Param::ptr("x", Scalar::F32, Access::ReadWrite));
//! let i = b.group_id(0);
//! let v = b.load(Ty::F32, x, i);
//! let w = b.binary(Op::FAdd, v, v);
//! b.store(x, i, w);
//!
//! let f = b.finish();
//! yo_yl::verify(&f)?;
//! println!("{f}");
//! # Ok::<_, yo_yl::Invalid>(())
//! ```
//!
//! # Semantics
//!
//! - Integers have no sign; operations do. Arithmetic wraps, unless a flag says
//!   that it does not, in which case wrapping gives poison.
//! - Shifts by at least the width give poison. Division by zero is undefined, as
//!   is `sdiv` of the least value by -1.
//! - Conversions from floating point saturate, and turn NaN into zero.
//! - Floating point follows IEEE 754 with rounding to nearest, unless a flag
//!   permits more. The sign and payload of a NaN are unspecified.
//! - Grid points run in any order and in parallel. Two that touch the same
//!   element without atomics, one of them writing, are a race, which is undefined.
//! - Memory is addressed by element. Elements narrower than a byte are packed
//!   from the least significant bit on.
//! - A masked load gives zero where the mask is false.

mod build;
mod check;
mod coef;
mod fold;
mod func;
mod half;
pub mod math;
mod op;
mod print;
mod ty;
mod vm;
pub mod word;

pub use build::{Builder, Open};
pub use check::{Invalid, verify};
pub use fold::eval;
pub use func::{Access, Blk, Block, Func, Inst, Param, ParamKind, Val};
pub use half::{f16_to_f32, f32_to_bf16, f32_to_f16, f64_to_f16};
pub use op::{Class, Flags, Op};
pub use ty::{MAX_RANK, Scalar, Shape, Space, Ty};
pub use vm::{Arg, Machine, Trap};
