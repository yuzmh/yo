//! The passes in order.

use yo_device::{Caps, Result};
use yo_yl::{Blk, Func};

use crate::{Stats, compact, distribute, lower::lower, pack::pack, simplify, version::version};

/// How much a kernel is optimized before it goes to a backend.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Level {
    /// Only what the backend needs. This measures what the rest is worth.
    None,
    /// Everything.
    #[default]
    Full,
}

/// What the passes did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// The simplifier, over all of its runs.
    pub stats: Stats,
    /// A version without bounds checks exists.
    pub versioned: bool,
    /// Narrow elements are computed in words.
    pub packed: bool,
}

/// Lowers a kernel for a device.
pub fn optimize(f: &Func, caps: &Caps, level: Level) -> Result<(Func, Report)> {
    let mut report = Report::default();
    if level == Level::None {
        let out = distribute(&compact(f), caps)?;
        return Ok((compact(&lower(&out, caps)), report));
    }

    let mut f = run(f, &mut report);
    if let Some(new) = version(&f) {
        f = run(&new, &mut report);
        report.versioned = true;
    }
    if let Some(new) = pack(&f) {
        f = run(&new, &mut report);
        report.packed = true;
    }
    if is_tiled(&f) {
        f = run(&distribute(&f, caps)?, &mut report);
    }
    f = run(&lower(&f, caps), &mut report);

    Ok((f, report))
}

fn run(f: &Func, report: &mut Report) -> Func {
    let (out, stats) = simplify(f);
    report.stats.add(&stats);

    out
}

/// Returns whether a kernel computes with tiles.
fn is_tiled(f: &Func) -> bool {
    let mut out = false;
    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        out |= inst.ty.is_tile() || f.args(v).iter().any(|&a| f.ty(a).is_tile());
    });

    out
}
