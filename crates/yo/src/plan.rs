//! How the elements of an expression are shared among groups and tiles.
//!
//! [`Plan::new`] joins axes that are one for all leaves, so that most expressions have a
//! single one, and cuts one or two of them into tiles. [`Plan::launch`] finds the kernel
//! in the [`Cache`], or has it written, and gives it all numbers.

use yo_device::Result;
use yo_yl::Scalar;

use crate::{
    Arg, Array, Device,
    code::{Job, Key, Slot, Step, Tile, index},
    fuse::{Cache, Graph, Leaf, cached},
};

/// The elements of a tile along an axis without gaps.
const LONG: u32 = 1024;

/// The side of a tile where some leaf has another order than the result. Such a block
/// stays in the cache.
const SIDE: u32 = 16;

/// Extents up to this one are part of the code, so that short rows need no masks.
const SHORT: usize = 16;

/// Elements of less than a byte are written in words of this many bits.
pub(crate) const WORD: usize = 32;

/// How groups share the elements of one result.
#[derive(Clone, Copy)]
pub(crate) struct Split {
    /// The elements of a tile along the axis that is combined.
    pub(crate) tile: u32,

    /// The steps of each part, which are tiles or single elements.
    pub(crate) each: usize,

    pub(crate) parts: usize,
}

/// A launch.
pub(crate) struct Plan {
    pub(crate) key: Key,

    /// The leaves with one stride for each joined axis.
    pub(crate) leaves: Vec<Leaf>,
    pub(crate) out: Leaf,

    /// The extents of the joined axes, and the number of tiles or indices along them.
    pub(crate) extents: Vec<usize>,
    pub(crate) cells: Vec<usize>,

    pub(crate) split: Split,

    /// The number of results of a combination.
    pub(crate) total: usize,

    /// What is before each part of a scan.
    pub(crate) carry: Option<Array>,
}

impl Plan {
    pub(crate) fn new(
        graph: &Graph,
        mut out: Leaf,
        folded: u32,
        job: Job,
        split: Option<Split>,
    ) -> Self {
        let mut leaves = graph.leaves.clone();
        let (extents, folded) = join(&graph.shape, folded, &mut leaves, &mut out);

        for leaf in leaves.iter_mut().chain([&mut out]) {
            leaf.anchor(&extents);
        }

        let tiles = cut(&extents, folded, job, (&leaves, &out), split);

        let len = |axis: usize| {
            let tile = tiles.iter().find(|t| t.axis as usize == axis);
            tile.map_or(1, |t| t.len as usize)
        };
        let cells: Vec<usize> = (extents.iter().enumerate())
            .map(|(axis, &n)| n.div_ceil(len(axis)))
            .collect();

        let split = split.unwrap_or_else(|| {
            let steps = |on: bool| {
                let some = (cells.iter().enumerate()).filter(|(k, _)| (folded >> k & 1 == 1) == on);
                some.map(|(_, &n)| n).product::<usize>()
            };

            share(steps(false), steps(true), extents.iter().product())
        });

        let reach = |leaf: &Leaf| {
            let far = leaf.strides.iter().zip(&extents);
            leaf.offset.abs() + far.map(|(s, &n)| s.abs() * n as isize).sum::<isize>()
        };
        let room = i32::MAX as isize - LONG as isize;
        let most = extents.iter().product::<usize>() as isize;
        let wide = most > room || leaves.iter().chain([&out]).any(|leaf| reach(leaf) > room);

        let own = (leaves.iter())
            .position(|leaf| leaf.is(&out))
            .map(|k| k as u16);
        let steps = |leaf: &Leaf| {
            let mut steps = [Step::Zero; 2];
            for (step, tile) in steps.iter_mut().zip(&tiles) {
                *step = match leaf.strides[tile.axis as usize] {
                    0 => Step::Zero,
                    1 => Step::One,
                    _ => Step::Any,
                };
            }

            (steps, leaf.offset != 0)
        };
        let elem = |leaf: &Leaf| leaf.array.as_ref().map_or(Scalar::VOID, Array::elem);

        let key = Key {
            items: graph.items.clone(),
            leaves: leaves.iter().chain([&out]).map(steps).collect(),
            elems: leaves.iter().map(elem).collect(),
            own,
            axes: extents.len() as u8,
            folded,
            tiles,
            wide,
            parts: split.parts > 1,
            job,
        };

        Self {
            key,
            leaves,
            out,
            extents,
            cells,
            split,
            total: 1,
            carry: None,
        }
    }

    /// Returns whether each group writes whole words of elements of less than a byte,
    /// from the given bit on.
    pub(crate) fn is_packed(&self, bit: usize) -> bool {
        let tile = self.key.tiles[0];

        self.extents.len() == 1
            && self.out.strides == [1]
            && bit.is_multiple_of(WORD)
            && (tile.len as usize).is_multiple_of(WORD)
    }

    /// Finds or compiles the kernel, and runs it.
    pub(crate) fn launch(&self, cache: &mut Cache, device: &Device, graph: &Graph) -> Result<()> {
        let write = || self.key.kernel();
        let kernel = cached(&mut cache.kernels, &self.key, device, write)?;

        let mut args = Vec::with_capacity(32);
        let arrays = self.leaves.iter().filter_map(|leaf| leaf.array.as_ref());
        args.extend(arrays.map(Arg::Array));
        if self.key.own.is_none() {
            args.extend(self.out.array.as_ref().map(Arg::Array));
        }
        args.extend(self.carry.as_ref().map(Arg::Array));
        args.extend(graph.nums.iter().map(|&bits| Arg::Bits(bits)));

        self.key.slots(|slot| {
            args.push(index(self.value(slot), self.key.wide));
        });

        let groups = (0..self.extents.len())
            .filter(|&axis| !self.key.is_folded(axis))
            .map(|axis| self.cells[axis])
            .product::<usize>();

        kernel.run(groups * self.split.parts, &args)
    }

    fn value(&self, slot: Slot) -> isize {
        let leaf = |k: usize| self.leaves.get(k).unwrap_or(&self.out);

        match slot {
            Slot::Cells(axis) => self.cells[axis] as isize,
            Slot::Extent(axis) => self.extents[axis] as isize,
            Slot::Offset(k) => leaf(k).offset,
            Slot::Step(k, axis) => leaf(k).strides[axis],
            Slot::Each => self.split.each as isize,
            Slot::Total => self.total as isize,
            Slot::Size(k) => leaf(k).array.as_ref().map_or(0, |a| a.len() as isize),

            Slot::Steps => {
                let axes = (0..self.extents.len()).filter(|&axis| self.key.is_folded(axis));
                axes.map(|axis| self.cells[axis] as isize).product()
            }
        }
    }
}

impl Leaf {
    /// Moves the start of the memory to the first element that is used, so that only few
    /// leaves need an offset, and none has negative positions.
    fn anchor(&mut self, extents: &[usize]) {
        let Some(array) = &self.array else { return };
        let bits = array.elem().bits() as usize;

        let back = |(&s, &n): (&isize, &usize)| s.min(0) * (n as isize - 1);
        let low = self.offset + self.strides.iter().zip(extents).map(back).sum::<isize>();

        // Memory of narrow elements starts at a word.
        let each = (WORD / bits).max(1) as isize;
        let start = if bits < 8 { low / each * each } else { low };

        if start > 0
            && let Ok(rest) = array.slice(start as usize, array.len() - start as usize)
        {
            self.array = Some(rest);
            self.offset -= start;
        }
    }

    /// Returns whether both have the same elements in the same order.
    fn is(&self, other: &Self) -> bool {
        let (Some(a), Some(b)) = (&self.array, &other.array) else {
            return false;
        };

        a.is_with(b)
            && a.addr() == b.addr()
            && a.elem() == b.elem()
            && self.offset == other.offset
            && self.strides == other.strides
    }
}

/// Joins neighboring axes that are one for all leaves, and drops those of extent 1.
/// Returns the new extents and the new set of axes that are combined. There is always an
/// axis.
fn join(shape: &[usize], folded: u32, leaves: &mut [Leaf], out: &mut Leaf) -> (Vec<usize>, u32) {
    // The extent of each new axis, whether it is combined, and its innermost old axis.
    let mut axes: Vec<(usize, bool, usize)> = Vec::with_capacity(shape.len());

    for (k, &n) in shape.iter().enumerate().rev() {
        let on = folded >> k & 1 == 1;
        if n == 1 {
            continue;
        }

        if let Some((extent, same, inner)) = axes.last_mut() {
            let follows = |leaf: &Leaf| leaf.strides[k] == leaf.strides[*inner] * *extent as isize;

            if *same == on && leaves.iter().chain([&*out]).all(follows) {
                *extent *= n;
                continue;
            }
        }

        axes.push((n, on, k));
    }
    axes.reverse();

    for leaf in leaves.iter_mut().chain([&mut *out]) {
        leaf.strides = axes.iter().map(|&(.., k)| leaf.strides[k]).collect();
        if axes.is_empty() {
            leaf.strides.push(0);
        }
    }

    if axes.is_empty() {
        // A single element. Something is combined if there was anything to combine.
        let on = folded != 0;
        if !on {
            out.strides = vec![1];
        }
        return (vec![1], u32::from(on));
    }

    let set = axes.iter().enumerate();
    let set = set.fold(0, |set, (k, &(_, on, _))| set | u32::from(on) << k);

    (axes.iter().map(|&(n, ..)| n).collect(), set)
}

/// Chooses one or two axes to cut into tiles, and the extents of the tiles.
///
/// The innermost axis gives long tiles if it has no gaps. Short rows and other orders
/// take two axes. `split` tells the tile along the axis that is combined, if it is known.
fn cut(
    extents: &[usize],
    folded: u32,
    job: Job,
    (leaves, out): (&[Leaf], &Leaf),
    split: Option<Split>,
) -> Vec<Tile> {
    let last = extents.len() - 1;
    let is_folded = |axis: usize| folded >> axis & 1 == 1;
    let inner = |on: bool| (0..extents.len()).rev().find(|&axis| is_folded(axis) == on);

    let tile = |axis: usize, len: u32| Tile {
        axis: axis as u8,
        len,
        partial: !extents[axis].is_multiple_of(len as usize),
    };
    let short = |n: usize| {
        if n <= SHORT {
            n as u32
        } else {
            (n as u32).next_power_of_two()
        }
    };

    // What a loop carries stays in registers, so there is not much of it.
    let (sums, long, most, rows) = (64, LONG, 4096, LONG as usize / 8);
    let n = extents[last];

    if job == Job::Map {
        let has_gaps = |leaf: &Leaf| !matches!(leaf.strides[last], 0 | 1);
        let gaps = leaves.iter().chain([out]).any(has_gaps);

        if last > 0 && gaps {
            // The best partner is the axis along which such a leaf has no gaps.
            let near = |axis: &usize| {
                let mut some = leaves.iter().chain([out]).filter(|leaf| has_gaps(leaf));
                some.any(|leaf| leaf.strides[*axis] == 1)
            };
            let other = (0..last).rev().find(near).unwrap_or(last - 1);

            return vec![tile(other, SIDE), tile(last, SIDE)];
        }

        if last > 0 && n < LONG as usize / 8 {
            let row = short(n);
            return vec![tile(last - 1, LONG / row), tile(last, row)];
        }

        return vec![tile(last, LONG)];
    }

    let Some(r) = inner(true) else {
        // Every axis that is combined has extent 1.
        return vec![tile(last, sums)];
    };
    let Some(k) = inner(false) else {
        return vec![tile(r, long)];
    };

    // The parts of a scan and of the sums before it have to be the same.
    if let Some(split) = split {
        return match split.tile {
            1 => vec![tile(k, sums)],
            len => vec![tile(r, len)],
        };
    }
    if let Job::Scan(..) = job {
        return if r == last {
            vec![tile(r, long)]
        } else {
            vec![tile(k, sums)]
        };
    }

    match (r == last, n) {
        (true, n) if n >= rows => vec![tile(r, long)],

        (true, n) => {
            let row = short(n);
            vec![tile(k, sums.min(most / row)), tile(r, row)]
        }

        (false, n) if n <= SHORT => {
            let row = short(n);
            vec![tile(r, sums.min(most / row)), tile(k, row)]
        }

        (false, _) => vec![tile(k, sums)],
    }
}

/// Decides how many groups share the steps of one result. There are `results` tiles of
/// results, and `size` elements in all.
fn share(results: usize, steps: usize, size: usize) -> Split {
    // Enough groups for all cores, with so many elements at least.
    let (groups, least) = (64, 1 << 15);

    // The parts are combined in the same way, so there have to be fewer than steps.
    let most = (size / results / least).clamp(1, steps.div_ceil(8).max(1));
    let parts = (groups / results).clamp(1, most);
    let each = steps.div_ceil(parts).max(1);

    Split {
        tile: 1,
        each,
        parts: steps.div_ceil(each).max(1),
    }
}
