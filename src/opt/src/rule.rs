//! The catalog of transformations.
//!
//! Each file covers one kind of operation. The identities are mathematical facts
//! that every optimizing compiler knows; the wording, the grouping and the proofs
//! are our own. The tests of this crate check each rule against the semantics of
//! Yolang, and prove those of integers with an SMT solver.

mod arith;
mod bit;
mod cast;
mod cmp;
mod real;
mod select;

use std::sync::LazyLock;

use yo_rule::{Matcher, Rule};
use yo_yl::Op;

use crate::lang::View;

/// A catalog and its name.
pub type Catalog = (&'static str, &'static [Rule<Op>]);

/// Every catalog, in the order of priority.
pub const CATALOGS: [Catalog; 7] = [
    ("arith", arith::ARITH),
    ("bit", bit::BIT),
    ("shift", bit::SHIFT),
    ("cmp", cmp::CMP),
    ("select", select::SELECT),
    ("cast", cast::CAST),
    ("real", real::REAL),
];

/// Returns all rules, compiled once.
pub fn rules() -> &'static Matcher<Op> {
    static RULES: LazyLock<Matcher<Op>> =
        LazyLock::new(|| Matcher::new::<View<'static>>(&CATALOGS.map(|(_, c)| c)));

    &RULES
}
