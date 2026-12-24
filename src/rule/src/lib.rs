//! A declarative rewrite engine that knows no representation.
//!
//! [`rules!`] turns a catalog into plain data. [`Matcher`] compiles any number of
//! catalogs into one decision trie, and finds the first rule that applies to a
//! value of any program that implements [`Host`].
//!
//! ```text
//! rules! {
//!     use crate::lang;
//!     pub static INT;
//!
//!     add_zero  { add(x, 0) => x }
//!     mul_pow2  { mul(x, #c) if [eq(popcnt(#c), 1)] => shl(x, ctz(#c)) }
//!     zext_zext { zext(zext(x)) => zext@root(x) }
//!     fold_mul  { fadd.reassoc(fmul.reassoc(x, #c), x) => fmul(x, fadd(#c, 1.0)) }
//! }
//! ```
//!
//! # Patterns
//!
//! - `x` is any value. The same name again is the same value.
//! - `#c` is any constant.
//! - `0`, `-1` and `1.0` are constants of the type that their place needs.
//! - `op(..)` is an operation. `op.flag(..)` also needs the flag. Commutative
//!   operations match in both orders.
//!
//! # Guards
//!
//! A guard is an expression of the same language. The rule applies if the host can
//! prove that the expression is true, from constants or from what it knows about
//! values. Guards compare widths with `bits(x) < bits(root)`, where `root` is the
//! value that the pattern matches, and `bits(x)` alone is the width as a number.
//!
//! As guards and results are data and not code, a test can check every rule
//! against the semantics of the language, and a solver can prove it.
//!
//! # Results
//!
//! A result may use what the pattern names. `op@x(..)` has the type of `x`.
//! Expressions of constants fold in the host, so `ctz(#c)` is a number.

mod expr;
mod matcher;
mod rule;
mod syntax;

pub use expr::{Expr, Src, Step};
pub use matcher::{Host, Match, Matcher};
pub use rule::{Guard, Lit, Number, Pat, Rel, Rule};
