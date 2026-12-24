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
mod macros;
mod matcher;

pub use expr::{Expr, Src, Step};
pub use matcher::{Host, MAX_VARS, Match, Matcher};

/// A constant in a pattern.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Lit {
    /// An integer, reduced to the width of its type.
    Int(i64),
    /// A floating-point number.
    Real(f64),
}

/// A tree of operations.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pat<O: 'static> {
    /// Any value.
    Var(&'static str),
    /// Any constant.
    Const(&'static str),
    /// One constant.
    Lit(Lit),
    /// The width of a variable, as a number of its type.
    Bits(&'static str),
    /// An operation.
    Node {
        /// The operation.
        op: O,
        /// The flags that it needs, or gets.
        flags: u8,
        /// The variable whose type it has. Only results use this.
        ty: Option<&'static str>,
        /// The operands.
        args: &'static [Pat<O>],
    },
}

/// A relation of widths.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rel {
    /// Equal.
    Eq,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
}

impl Rel {
    /// Returns whether two widths are so related.
    pub fn holds(self, a: u32, b: u32) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Lt => a < b,
            Self::Le => a <= b,
        }
    }
}

/// A condition of a rule.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Guard<O: 'static> {
    /// The expression is true.
    Holds(Pat<O>),
    /// The widths of two variables are related.
    Width(&'static str, Rel, &'static str),
    /// The width of a variable is related to a number.
    Fixed(&'static str, Rel, u32),
}

/// A rewrite rule.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Rule<O: 'static> {
    /// The name, unique in its catalog.
    pub name: &'static str,
    /// What the rule replaces.
    pub from: Pat<O>,
    /// When it applies.
    pub guards: &'static [Guard<O>],
    /// What comes in its place.
    pub to: Pat<O>,
}

/// Turns a literal of the macro into a [`Lit`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Number<T>(pub T);

impl Number<i64> {
    /// Returns an integer.
    pub const fn lit(self) -> Lit {
        Lit::Int(self.0)
    }
}

impl Number<f64> {
    /// Returns a floating-point number.
    pub const fn lit(self) -> Lit {
        Lit::Real(self.0)
    }
}
