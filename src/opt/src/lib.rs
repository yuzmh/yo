//! Transformations and lowering of Yolang.
#![recursion_limit = "256"]

mod bit;
mod cast;
mod cmp;
mod copy;
mod cost;
mod div;
mod flow;
mod hoist;
mod int;
pub mod lang;
mod lazy;
mod logic;
mod low;
mod math;
mod mem;
mod pack;
mod pipe;
mod place;
mod real;
mod region;
mod rule;
mod sel;
mod simp;
mod split;
mod sum;
mod tile;
mod ver;
mod wait;

pub use cost::cost;
pub use low::lower;
pub use pack::pack;
pub use pipe::{Level, Report, optimize};
pub use rule::{CATALOGS, Catalog, rules};
pub use simp::{Stats, compact, simp};
pub use tile::distribute;
pub use ver::version;
