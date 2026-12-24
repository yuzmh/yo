//! Transformations and lowering of Yolang.
#![recursion_limit = "256"]

mod arith;
mod bit;
mod boolean;
mod cast;
mod cmp;
mod cost;
mod flow;
pub mod lang;
mod linear;
mod lower;
mod math;
mod memory;
mod pack;
mod pipeline;
mod place;
mod real;
mod rebuild;
mod region;
mod rule;
mod select;
mod simplify;
mod split;
mod tile;
mod version;

pub use cost::cost;
pub use lower::lower;
pub use pack::pack;
pub use pipeline::{Level, Report, optimize};
pub use rule::{CATALOGS, Catalog, rules};
pub use simplify::{Stats, compact, simplify};
pub use tile::distribute;
pub use version::version;
