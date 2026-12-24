//! How the elements of tiles are split.

use yo_device::{Caps, Kind, Result};
use yo_yl::{Blk, Class, Func, Op, Scalar, Shape, Ty, Val};

use crate::{
    lazy::Lazy,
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

/// The most elements of a reduction that each thread keeps in registers.
const ELEMS: u32 = 16;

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

/// A reduction of some dimensions that threads compute without memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fold {
    /// Each result combines this many whole copies, one after another.
    Rows(usize),

    /// Each thread combines its own copies. The result has this many.
    Cols(usize),
}

impl Plan {
    /// Chooses the lanes. Threads follow in [`share`](Self::share).
    pub(crate) fn new(f: &Func, caps: &Caps) -> Self {
        let mut out = Self {
            threads: 1,
            subgroup: 0,
            lanes: 1,
            masks: Vec::new(),
            carried: Vec::new(),
        };

        // Bits of the widest elements in memory.
        let mut widest = 0;

        f.walk(Blk::ENTRY, &mut |v| {
            let inst = f.inst(v);
            let data = data(f, v);

            if data.is_tile() && touches_memory(inst.op) {
                widest = widest.max(data.elem().bits());
            }

            if inst.op.has(Class::FLOW) {
                let params = inst.blocks().flat_map(|b| f.block(b).params());

                for ty in f.results(v).chain(params).map(|v| f.ty(v)) {
                    if ty.is_tile() && !out.carried.contains(&f.count(ty)) {
                        out.carried.push(f.count(ty));
                    }
                }
            }
        });

        if caps.kind == Kind::Cpu {
            // Narrow elements would need too many lanes for the other operands.
            let bits = widest.max(8).next_power_of_two();
            out.lanes = (caps.vector_bits / bits).clamp(1, LANES);
        }

        out
    }

    /// Chooses the threads, and checks that loops can carry the parts of their tiles.
    /// Tiles in `lazy` need none, as those who need an element compute it.
    pub(crate) fn share(&mut self, f: &Func, caps: &Caps, lazy: &Lazy) -> Result<()> {
        if caps.kind == Kind::Gpu {
            self.threads(f, caps, lazy);
        }

        for &n in &self.carried {
            if self.count(n) > PARTS {
                return Err(unsupported(format!(
                    "a loop or condition carries a tile of {n} elements, which is too large"
                )));
            }
        }

        Ok(())
    }

    /// Chooses the threads of a group and what they expect of subgroups.
    fn threads(&mut self, f: &Func, caps: &Caps, lazy: &Lazy) {
        let size = caps.subgroups.1;

        // Elements of the largest tile.
        let mut largest = self.carried.iter().copied().max().unwrap_or(0);

        // Whether a sum needs a subgroup, and whether one would save memory.
        let (mut sums, mut rows) = (false, false);

        // The threads that sums of columns allow without memory.
        let mut cols = THREADS;

        f.walk(Blk::ENTRY, &mut |v| {
            let inst = f.inst(v);

            if lazy.has(v) {
                return;
            }

            let mut ty = data(f, v);

            if inst.op == Op::Reduce {
                let from = f.ty(f.args(v)[0]);
                // All of it is computed here, even if it is lazy.
                ty = from;

                if inst.ty.is_scalar() {
                    sums |= from.is_tile();
                } else {
                    let fold = |t| fold(f.shape(from), inst.imm(), t);

                    rows |= matches!(fold(size), Some(Fold::Rows(_)));

                    if let Some(t) = (3..=THREADS.ilog2())
                        .rev()
                        .map(|k| 1 << k)
                        .find(|&t| t <= cols && matches!(fold(t), Some(Fold::Cols(_))))
                    {
                        cols = t;
                    }
                }
            }

            if inst.op == Op::Scan {
                let row = f.shape(inst.ty).dims().last();
                rows |= row.is_some_and(|r| r.is_multiple_of(size));
            }

            if ty.is_tile() {
                largest = largest.max(f.count(ty));
            }
        });

        if largest == 0 {
            return;
        }

        // Only so many elements for each thread stay straight code.
        let few = |threads: u32| largest.div_ceil(threads) as usize <= COPIES;
        let mut most = THREADS;

        if few(cols) {
            most = cols;
        }

        // One subgroup combines a sum without memory.
        if sums || rows && size > 1 && few(size) {
            self.subgroup = size;
            most = size.max(1);
        }

        // Subgroups have to be full, even if a tile has fewer elements.
        let fits = 1 << largest.ilog2();
        let threads = most.min(fits).min(caps.max_threads);
        self.threads = threads.max(self.subgroup);

        if let Some(near) = near(f, caps, self.threads, self.subgroup != 0) {
            self.threads = near.threads;
            self.masks = near.masks;
        }
    }

    /// Returns how threads reduce the dimensions `axes` of a tile without memory, if
    /// they can.
    pub(crate) fn fold(&self, from: &Shape, axes: u32) -> Option<Fold> {
        fold(from, axes, self.threads)
            .filter(|fold| matches!(fold, Fold::Cols(_)) || self.subgroup == self.threads)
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
        // Single elements and rows of one length need no closer look.
        let alike = self.lanes == 1 || a.dims().last() == b.dims().last();

        a.len() == b.len() && (alike || self.parts(a) == self.parts(b))
    }

    /// Returns the dimension of `to` along which neighbors in the dimension `along` of
    /// `from` lie, where both shapes have the same elements in the same order. There is
    /// none if a vector may continue in another row.
    pub(crate) fn turn(&self, from: &Shape, along: usize, to: &Shape) -> Option<usize> {
        let step = from.strides()[along];
        let extent = from.dims()[along];

        (0..to.dims().len()).rev().find(|&k| {
            let n = to.dims()[k];

            // Vectors start at a multiple of their length.
            let whole = n.is_multiple_of(extent)
                || along == last(from)
                    && n.is_multiple_of(self.lanes)
                    && extent.is_multiple_of(self.lanes);

            to.strides()[k] == step && n > 1 && whole
        })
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

/// Returns the type of what an instruction computes, or of what it writes.
fn data(f: &Func, v: Val) -> Ty {
    match f.inst(v).op {
        Op::Store | Op::StoreMask | Op::Atomic | Op::Cas => f.ty(f.args(v)[2]),
        _ => f.ty(v),
    }
}

/// Returns how a number of threads reduces the dimensions `axes` of a tile without
/// memory, if they can.
///
/// The element of a thread in a copy is `thread + threads * copy`. If the inner dimensions
/// are reduced, and a row of them has whole copies, a row is a sum over the subgroup. If
/// the outer ones are, and a row of the others has whole copies, all elements of a column
/// belong to one thread.
fn fold(from: &Shape, axes: u32, threads: u32) -> Option<Fold> {
    let mut inner = 1;
    let mut outer = 1;
    let mut kind = None;

    for (k, &d) in from
        .dims()
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, d)| **d > 1)
    {
        let folds = axes >> k & 1 == 1;

        if *kind.get_or_insert(folds) == folds && outer == 1 {
            inner *= d;
        } else if kind == Some(folds) {
            return None;
        } else {
            outer *= d;
        }
    }

    if threads == 1 || !inner.is_multiple_of(threads) {
        return None;
    }

    let copies = (inner / threads) as usize;

    match kind {
        Some(true) if outer <= ELEMS => Some(Fold::Rows(copies)),
        Some(false) => Some(Fold::Cols(copies)),
        _ => None,
    }
}

/// Returns the number of the last dimension.
pub(crate) fn last(shape: &Shape) -> usize {
    shape.dims().len() - 1
}

/// Returns the type of an element or run of a tile.
pub(crate) fn lanes(elem: Scalar, n: u32) -> Ty {
    if n == 1 {
        Ty::scalar(elem)
    } else {
        Ty::vector(elem, n)
    }
}
