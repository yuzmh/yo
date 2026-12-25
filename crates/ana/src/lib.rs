//! Analyses of Yolang.
//!
//! - [`Fact`] is what is known about each element of a value: bits, ranges and
//!   classes of floating-point numbers. [`Facts`] holds one for each value, and
//!   [`refine`] adds what a condition tells.
//! - [`uses`] counts users, [`live`] finds what a kernel needs.
//! - [`strides`] describes tiles of indices that are affine in the position.
//! - [`alias`] relates pointers.
//! - [`counter`] bounds the counter of a loop, and [`trips`] counts its iterations.
//!
//! Facts are proven, never guessed: rewriting relies on them for correctness.
//! Every analysis keeps one entry for each value in an array, since values are
//! dense numbers and passes ask about most of them.

mod alias;
mod fact;
mod facts;
mod live;
mod real;
mod stride;
mod xfer;

pub use alias::{Alias, alias};
pub use fact::Fact;
pub use facts::{Facts, counter, refine, trips};
pub use live::{live, uses};
pub use real::Real;
pub use stride::{Strides, strides};
