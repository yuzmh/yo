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
//!   of the pattern have it. With `w`, `uw` or `sw` it also has both flags if all of them
//!   have both.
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
//! - `let NAME = 0.5;` defines a number.
//! - Several names may follow one `let`: `let a = x + y, b = a * a, b + 1`.
//! - `poly(x, c2, c1, c0)` is a polynomial of fused operations.
//! - One `rules!` may have several statics, which share the abbreviations.
//!
//! # Types and functions
//!
//! A rule that takes the place of a function names types and numbers:
//!
//! ```text
//! let bits(x) = bitcast.i32(x);
//!
//! exp2(x) if x: f32 => ... ftos.i32(round(x)) ...;
//! pow.afn(x, y) if x: f32 => ... log2.same(x) ...;
//! ```
//!
//! - `x: f32` and `root: f32` ask for the type of the elements.
//! - A conversion names its type, as `bitcast.i32(x)`, or that of a variable, as
//!   `ftou.y(x)`.
//! - `same` gives an operation all flags of the matched one.
//! - `inf` and `nan` are numbers.
//! - `lazy(c, a, b)` is `c ? a : b`, but the host may skip `a` if no lane needs it. `a`
//!   stands for rare and costly work.
//!
//! # Matching
//!
//! A [`Matcher`] compiles any choice of rules, so a phase or target selects its rules
//! by filtering them once. A result is taken only if it costs no more than what it
//! replaces, where parts with other users are not replaced. `tests/toy.rs` has a small
//! language with its host.

mod find;
mod host;
mod plan;
mod rule;

pub use find::{Found, Match, Matcher};
pub use host::Host;
pub use plan::{Call, Plan, Sort, Type};
pub use rule::{Expr, Guard, Kind, Lit, Rel, Rule, Src, Step, Var};
pub use yo_mac::rules;
