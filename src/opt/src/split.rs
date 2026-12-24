//! How the elements of tiles are split.

use yo_device::{Caps, Kind, Result};
use yo_yl::{Blk, Class, Func, Op, Scalar, Shape, Ty};

use crate::{
    near::near,
    tile::{touches_memory, unsupported},
};

/// The most parts of a tile that become straight code on a CPU.
const STRAIGHT: usize = 4;

/// The most parts of a tile for each thread of a group, where code is always straight.
const COPIES: usize = 32;

/// The most parts that a tile may have where no loop is possible.
const PARTS: usize = 128;

/// The most lanes of a vector.
const LANES: u32 = 64;

/// The most threads of a group that computes no sum.
const THREADS: u32 = 256;

/// The split of tiles for a kernel and a device.
pub(crate) struct Plan {
    /// Threads of a group.
    pub(crate) threads: u32,

    /// The subgroup size that reductions rely on, or 0. A group is then one subgroup.
    pub(crate) subgroup: u32,

    /// Lanes of a vector.
    pub(crate) lanes: u32,

    /// The bits of the number of an element that belong to the copy, for tiles whose
    /// threads have neighbors. See [`near`].
    masks: Vec<(u32, u32)>,

    /// Numbers of elements whose tiles need a value for each part, since a loop or
    /// condition carries them.
    carried: Vec<u32>,
}

/// One part of a tile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Part {
    /// Neighboring elements: the first, and how many.
    Run(u32, u32),

    /// The elements of each thread with this copy number, and how many the tile has.
    Copy(u32, u32),
}

impl Plan {
    /// Chooses threads and lanes.
    pub(crate) fn new(f: &Func, caps: &Caps) -> Result<Self> {
        let mut out = Self {
            threads: 1,
            subgroup: 0,
            lanes: 1,
            masks: Vec::new(),
            carried: Vec::new(),
        };

        // Elements of the largest tile, and bits of the widest elements in memory.
        let (mut largest, mut widest) = (0, 0);
        let mut sums = false;

        f.walk(Blk::ENTRY, &mut |v| {
            let inst = f.inst(v);

            let data = match inst.op {
                Op::Store | Op::StoreMask | Op::Atomic => f.ty(f.args(v)[2]),
                _ => inst.ty,
            };

            if data.is_tile() {
                largest = largest.max(f.count(data));

                if touches_memory(inst.op) {
                    widest = widest.max(data.elem().bits());
                }
            }

            sums |= inst.op == Op::Reduce && inst.ty.is_scalar();

            if inst.op.has(Class::FLOW) {
                let params = inst.blocks().flat_map(|b| f.block(b).params());

                for ty in f.results(v).chain(params).map(|v| f.ty(v)) {
                    if ty.is_tile() && !out.carried.contains(&f.count(ty)) {
                        out.carried.push(f.count(ty));
                    }
                }
            }
        });

        if largest == 0 {
            return Ok(out);
        }

        match caps.kind {
            Kind::Cpu => {
                // Narrow elements would need too many lanes for the other operands.
                let bits = widest.max(8).next_power_of_two();
                out.lanes = (caps.vector_bits / bits).clamp(1, LANES);
            }

            Kind::Gpu => {
                let mut most = THREADS;

                // One subgroup combines a sum without memory.
                if sums {
                    out.subgroup = caps.subgroups.1;
                    most = out.subgroup.max(1);
                }

                // Subgroups have to be full, even if a tile has fewer elements.
                let fits = 1 << largest.ilog2();
                let threads = most.min(fits).min(caps.max_threads);
                out.threads = threads.max(out.subgroup);

                if let Some(near) = near(f, caps, out.threads, out.subgroup != 0) {
                    out.threads = near.threads;
                    out.masks = near.masks;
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
    pub(crate) fn parts(&self, shape: &Shape) -> Vec<Part> {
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

    /// Returns the bits of the copy in the numbers of `n` elements, if the threads have
    /// neighbors.
    pub(crate) fn mask(&self, n: u32) -> Option<u32> {
        self.masks.iter().find(|m| m.0 == n).map(|m| m.1)
    }

    /// Returns whether two shapes have the same parts.
    pub(crate) fn same(&self, a: &Shape, b: &Shape) -> bool {
        // Threads and rows of one length need no closer look.
        let alike = self.threads > 1 || a.dims().last() == b.dims().last();

        a.len() == b.len() && (alike || self.parts(a) == self.parts(b))
    }

    /// Returns the lanes of the next part, if `rest` elements remain in the row.
    pub(crate) fn run(&self, rest: u32) -> u32 {
        if rest >= self.lanes {
            self.lanes
        } else {
            1 << rest.ilog2()
        }
    }

    /// Returns whether a tile becomes straight code instead of a loop.
    pub(crate) fn is_straight(&self, shape: &Shape) -> bool {
        let most = if self.threads > 1 { COPIES } else { STRAIGHT };

        self.count(shape.len()) <= most || self.carried.contains(&shape.len())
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
