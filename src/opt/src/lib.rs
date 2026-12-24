//! Transformations and lowering of Yolang.
#![recursion_limit = "256"]

mod boolean;
mod cost;
pub mod lang;
mod linear;
mod lower;
mod math;
mod pack;
mod pipeline;
mod rebuild;
mod rule;
mod simplify;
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
