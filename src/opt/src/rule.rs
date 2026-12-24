//! The catalog of transformations.
//!
//! Each file covers one kind of operation. The identities are mathematical facts
//! that every optimizing compiler knows; the wording, the grouping and the proofs
//! are our own. The tests of this crate check each rule against the semantics of
//! Yolang, and prove those of integers with an SMT solver.

use std::sync::LazyLock;

use yo_rule::{Matcher, Rule};
use yo_yl::Op;

use crate::{bit, cast, cmp, div, int, lang::View, real, sel};

/// A catalog and its name.
pub type Catalog = (&'static str, &'static [Rule<Op>]);

/// Every catalog, in the order of priority.
pub const CATALOGS: [Catalog; 7] = [
    ("int", int::INT),
    ("bit", bit::BIT),
    ("shift", bit::SHIFT),
    ("cmp", cmp::CMP),
    ("sel", sel::SEL),
    ("cast", cast::CAST),
    ("real", real::REAL),
];

/// Rules for the divisions of GPUs, which only [`lower`](crate::lower) uses.
pub const DIVISIONS: Catalog = ("div", div::DIV);

/// Returns all rules, compiled once.
pub fn rules() -> &'static Matcher<Op> {
    static RULES: LazyLock<Matcher<Op>> =
        LazyLock::new(|| Matcher::new::<View<'static>>(CATALOGS.iter().flat_map(|(_, c)| *c)));

    &RULES
}
