//! How the matcher scales.
//!
//! Catalogs of random rules are compiled, and searched for each value of a random
//! program. The language has 32 operations of two operands. `every` tries the rules
//! one after another, which is the simplest matcher.
//!
//! `cargo bench -p yo-rule --bench find` prints nanoseconds.
fn main() {}
