//! The passes in order.

use yo_device::{Caps, Kind, Level, Result};
use yo_yl::{Blk, Func};

use crate::{
    Stats, compact, distribute, fuse::apart, jam::jam, late::late, low::lowered, pack::pack, simp,
    tile::is_tiled, unroll::unroll, ver::version,
};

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

        if has_tiles(&f) {
            f = distribute(&f, caps)?;
        }

        let new = lowered(&f, caps);

        return Ok((compact(new.as_ref().unwrap_or(&f)), report));
    }

    let apart = (caps.kind == Kind::Cpu).then(|| apart(f)).flatten();
    let mut f = run(apart.as_ref().unwrap_or(f), &mut report);

    // Both work on whole tiles, so they come before these are distributed.
    if let Some(new) = version(&f) {
        f = run(&new, &mut report);
        report.versioned = true;
    }

    if let Some(new) = pack(&f) {
        f = run(&new, &mut report);
        report.packed = true;
    }

    if has_tiles(&f) {
        f = run(&distribute(&f, caps)?, &mut report);
    }

    if f.subgroup > 1
        && let Some(new) = late(&f)
    {
        f = run(&new, &mut report);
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

/// Returns whether any instruction of a kernel computes with tiles.
fn has_tiles(f: &Func) -> bool {
    let mut out = false;

    f.walk(Blk::ENTRY, &mut |v| out |= is_tiled(f, v));

    out
}
