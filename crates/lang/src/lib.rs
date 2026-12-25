//! The typed language of Yo kernels.
//!
//! Yolang has no signs, no conversions on its own and no shapes that broadcast. This crate
//! has them: it is the language that kernels in Python are written in, without Python. A
//! [`Trace`] is a kernel under construction. Its methods take [`Value`]s and numbers, check
//! the rules of the language, and append Yolang.
//!
//! ```
//! use yo_lang::{DType, Loop, Range, Trace};
//! use yo_yl::Flags;
//!
//! // y[i] = x[i]**n + 1, for 8 elements in each group.
//! let t = Trace::new("power", Flags::NONE);
//! let x = t.pointer("x", DType::F32, None)?;
//! let y = t.pointer("y", DType::F32, None)?;
//! let n = t.scalar("n", DType::I32, Range::new(0, 100))?;
//!
//! let i = t.range(8, 0)?;
//! let v = t.load(x, i)?;
//! let [out] = t.for_loop(Loop::new(0, n), [1.0.into()], |_, [out]| {
//!     Ok([t.mul(out, v)?.into()])
//! })?;
//! t.store(y, i, t.add(out, 1)?)?;
//!
//! let func = t.finish().func;
//! assert!(yo_yl::verify(&func).is_ok());
//! # Ok::<_, yo_lang::Fault>(())
//! ```
//!
//! # Rules
//!
//! - Integers and floats convert on their own only to a type that has all their values:
//!   i16 to i32 or f32, but not i32 to f32, and u32 and i32 do not mix. [`Trace::cast`]
//!   converts to any type. Numbers of the host take the type of the other operand.
//! - Integer arithmetic wraps. Comparisons give Booleans, which `and`, `or`, `xor` and
//!   `not` combine.
//! - Values are scalars, vectors or tiles. Scalars broadcast to all, and tiles as in NumPy.
//! - A value from inside of a loop or condition is gone after it, unless the block returns
//!   it.
//! - What breaks a rule is a [`Fault`]. Its text names functions as Python has them, such
//!   as `yl.f32(x)` for a [`Trace::cast`].
//!
//! # Parameters
//!
//! [`Param`] says what a launch gives: an array, a number with a [`Range`], or a constant.
//! Types and lanes may be type parameters, [`Generic`]. [`Trace::params`] adds them to a
//! kernel for given types. The crate `yo` compiles and launches kernels for each
//! combination of types that a launch has.

mod arith;
mod dtype;
pub mod emit;
mod flow;
mod fun;
mod generic;
mod grid;
mod mem;
mod param;
mod shape;
mod trace;

pub use arith::Arith;
pub use dtype::{DType, Element, Num};
pub use flow::{Content, Loop, Unset, Var, check_step};
pub use generic::{Generic, Generics, Pick};
pub use mem::{Guard, Pointer};
pub use param::{ALIGN, Argument, Elem, Kind, Lanes, Param, Range};
pub use trace::{FAST, Fault, Operand, Res, Trace, Traced, Value, check_lanes, literal};
