//! The passes in order.

use yo_device::{Caps, Kind, Result};
use yo_yl::{Blk, Func};

use crate::{
    Stats, compact, distribute, jam::jam, low::lowered, pack::pack, simp, unroll::unroll,
    ver::version,
};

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
        let mut f = compact(f);

        if is_tiled(&f) {
            f = distribute(&f, caps)?;
        }

        let new = lowered(&f, caps);

        return Ok((compact(new.as_ref().unwrap_or(&f)), report));
    }

    let mut f = run(f, &mut report);

    // Both work on whole tiles, so they come before these are distributed.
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

    // Loops fit the registers of a CPU, and the accesses of a GPU.
    let looped = match caps.kind {
        Kind::Cpu => jam(&f, caps),
        Kind::Gpu => unroll(&f),
    };

    if let Some(new) = looped {
        f = run(&new, &mut report);
    }

    if let Some(new) = lowered(&f, caps) {
        f = run(&new, &mut report);
    }

    Ok((f, report))
}

/// Simplifies a kernel, and adds to the counts.
fn run(f: &Func, report: &mut Report) -> Func {
    let (out, stats) = simp(f);
    report.stats.add(&stats);

    out
}

/// Returns whether a kernel computes with tiles.
fn is_tiled(f: &Func) -> bool {
    let mut out = false;

    f.walk(Blk::ENTRY, &mut |v| {
        out |= f.ty(v).is_tile() || f.args(v).iter().any(|&a| f.ty(a).is_tile());
    });

    out
}
