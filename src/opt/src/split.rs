//! How the elements of tiles are split.

use yo_ana::uses;
use yo_device::{Caps, Kind, Result};
use yo_yl::{Blk, Class, Func, Op, Scalar, Shape, Ty};

use crate::tile::unsupported;

/// The most parts of a tile that become straight code on a CPU.
const STRAIGHT: usize = 4;

/// The most parts that a tile may have where no loop is possible.
const PARTS: usize = 128;

/// The split of tiles for a kernel and a device.
pub(crate) struct Plan {
    /// Threads of a group.
    pub threads: u32,
    /// The subgroup size that reductions rely on, or 0.
    pub subgroup: u32,
    /// Lanes of a vector.
    pub lanes: u32,
    /// Numbers of elements whose tiles need a value for each part, since a loop or
    /// condition carries them.
    carried: Vec<u32>,
}

/// One part of a tile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Part {
    /// Neighboring elements: the first, and how many.
    Run(u32, u32),
    /// The elements of each thread with this copy number, out of a total.
    Copy(u32, u32),
}

impl Plan {
    /// Chooses threads and lanes.
    pub fn new(f: &Func, caps: &Caps) -> Result<Self> {
        let mut out = Self {
            threads: 1,
            subgroup: 0,
            lanes: 1,
            carried: Vec::new(),
        };
        let (mut widest, mut largest) = (0, 1);
        let mut combines = false;
        let mut tiled = false;
        let live = uses(f);
        let note = |ty: Ty, out: &mut Self| {
            if ty.is_tile() && !out.carried.contains(&f.count(ty)) {
                out.carried.push(f.count(ty));
            }
        };
        f.walk(Blk::ENTRY, &mut |v| {
            let inst = f.inst(v);
            let data = match inst.op {
                Op::Load | Op::LoadMask => inst.ty,
                Op::Store | Op::StoreMask | Op::Atomic => f.ty(f.args(v)[2]),
                _ => inst.ty,
            };
            if data.is_tile() {
                tiled = true;
                largest = largest.max(f.count(data));
                if inst.op.has(Class::READ) || inst.op.has(Class::WRITE) {
                    widest = widest.max(data.elem().bits());
                }
            }
            combines |= inst.op == Op::Reduce && inst.ty.is_scalar() && live[v.idx()] > 0;
            if inst.op.has(Class::FLOW) {
                for r in f.results(v) {
                    note(f.ty(r), &mut out);
                }
                for b in inst.blocks() {
                    for p in f.block(b).params() {
                        note(f.ty(p), &mut out);
                    }
                }
            }
        });
        if !tiled {
            return Ok(out);
        }

        match caps.kind {
            Kind::Cpu => {
                // Narrow elements would need too many lanes for the other operands.
                let bits = widest.max(8).next_power_of_two();
                out.lanes = (caps.vector_bits / bits).clamp(1, 64);
            }
            Kind::Gpu => {
                let most = if combines {
                    // One subgroup combines a sum without memory.
                    out.subgroup = caps.subgroups.1;
                    out.subgroup.max(1)
                } else {
                    256
                };
                let fits = 1 << largest.ilog2();
                out.threads = most.min(fits).min(caps.max_threads);
                if out.threads < out.subgroup {
                    // Subgroups have to be full.
                    out.threads = out.subgroup;
                }
            }
        }
        for &n in &out.carried {
            if out.count(n) > PARTS {
                return Err(unsupported(format!(
                    "a loop or condition carries a tile of {n} elements, which is too large"
                )));
            }
        }

        Ok(out)
    }

    /// Returns about how many parts `n` elements have.
    fn count(&self, n: u32) -> usize {
        n.div_ceil(self.lanes * self.threads) as usize
    }

    /// Returns the parts of a shape in order.
    pub fn parts(&self, shape: &Shape) -> Vec<Part> {
        let n = shape.len();
        if self.threads > 1 {
            let copies = n.div_ceil(self.threads);
            return (0..copies).map(|k| Part::Copy(k, n)).collect();
        }

        let row = *shape.dims().last().expect("a tile has dimensions");
        let mut out = Vec::new();
        for start in (0..n).step_by(row as usize) {
            let mut at = 0;
            while at < row {
                let len = self.run(row - at);
                out.push(Part::Run(start + at, len));
                at += len;
            }
        }

        out
    }

    /// Returns the lanes of the next part, if `rest` elements remain in the row.
    pub fn run(&self, rest: u32) -> u32 {
        if rest >= self.lanes {
            self.lanes
        } else {
            1 << rest.ilog2()
        }
    }

    /// Returns whether a tile becomes straight code instead of a loop.
    pub fn is_straight(&self, shape: &Shape) -> bool {
        let count = self.count(shape.len());
        let most = if self.threads > 1 { 32 } else { STRAIGHT };

        count <= most || self.carried.contains(&shape.len())
    }
}

/// Returns the type of an element or run of a tile.
pub(crate) fn lanes(elem: Scalar, n: u32) -> Ty {
    if n == 1 {
        Ty::scalar(elem)
    } else {
        Ty::vector(elem, n)
    }
}
