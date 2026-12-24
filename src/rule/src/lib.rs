//! Rewrite rules as data, and a matcher that finds them all at once.
//!
//! [`rules!`] turns a list of equations into a `static` [`Rule`] slice. The same data
//! serves the optimizer, exhaustive tests and proofs, so a rule is written once.
//! This crate knows no language: a [`Host`] tells what the operations are.
//!
//! # Rules
//!
//! ```text
//! rules! {
//!     use crate::lang;
//!     /// Sums and products.
//!     pub static INT;
//!
//!     let pow2(c) = popcnt(c) == 1;
//!
//!     x + 0 => x;
//!     x * C if pow2(C), 0 <s C => x <<us ctz(C);
//!     zext(t @ trunc(x)) if |x| == |root| => x & -1 >> |x| - |t|;
//!     x * x + y * y + (x * y << 1) => let t = x +us y, t *us t;
//!
//!     for (a, o) in [(&, |), (|, &)] {
//!         x a (x o y) => x;
//!     }
//! }
//! ```
//!
//! A rule is `pattern => result;` or `pattern if conditions => result;`. Its text is
//! its name. The module after `use` has the operations in `op` and the flags in `flag`,
//! as lowercase constants.
//!
//! - `x` matches any value, and `C` with an uppercase letter only a constant. A name
//!   that comes again must be the same value.
//! - `t @ trunc(x)` names a part of the pattern, `root` is the matched value, and `|x|`
//!   is the width of `x` in bits.
//! - Operands of commutative operations match in both orders.
//! - `let t = x + y, t * t` names a part of a result. Equal parts are computed once
//!   anyway.
//!
//! # Operators
//!
//! They have the precedence of Rust. From loose to tight: `c ? x : y`, `||`, `&&`,
//! comparisons, `|`, `^`, `&`, shifts, `+ -`, `* / %`, and the unary `-`, `~` and `!`.
//! Every other operation is a function, such as `clz(x)`.
//!
//! What follows an operator, or a dot after a function, selects the kind:
//!
//! - `u` or nothing for numbers without sign, `s` with sign, `f` for floating point:
//!   `x <s y`, `x >>s y`, `min.s(x, y)`. A catalog `static REAL: f;` has `f` as default.
//! - Flags, which a pattern needs and a result gets: `x +nsw y`, `x *nnan.nsz y`.
//! - In a result, `u`, `s` or `us` after `+ - * <<` keep `nuw`, `nsw` or both. The new
//!   operation has the flag if all sums, differences, products and shifts to the left
//!   of the pattern have it.
//!
//! # Conditions
//!
//! Conditions are separated by commas. One about constants is evaluated. For others
//! the host may use what it knows about the values, so that `x if x < y` holds if the
//! ranges of both say so. If the host cannot tell, the rule does not apply.
//!
//! # Less to write
//!
//! - `for (a, b) in [(+, 0), (*, 1)] { ... }` repeats rules with other tokens, which
//!   may be operators, kinds, functions or expressions. A kind follows after a dot if
//!   the operator is such a name: `x o.s y`.
//! - `let name(x) = ...;` defines an abbreviation.
//! - `under reassoc.nsz { ... }` gives the flags to every operation of the patterns
//!   that can have them.
//!
//! # Matching
//!
//! A [`Matcher`] compiles any choice of rules, so a phase or target selects its rules
//! by filtering them once. A result is taken only if it costs no more than what it
//! replaces, where parts with other users are not replaced.

mod find;
mod plan;
mod rule;

pub use find::{Found, Host, Match, Matcher};
pub use plan::{Call, Plan, Sort, Type};
pub use rule::{Expr, Guard, Kind, Lit, Rel, Rule, Src, Step, Var};
pub use yo_mac::rules;
