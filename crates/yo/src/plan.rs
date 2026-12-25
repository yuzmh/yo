//! How the elements of an expression are shared among groups and tiles.
//!
//! [`Plan::new`] joins axes that are one for all leaves, so that most expressions have a
//! single one, and cuts one or two of them into tiles. [`Plan::launch`] finds the kernel
//! in the [`Cache`], or has it written, and gives it all numbers.

use yo_device::{Caps, Kind, Result};
use yo_yl::Scalar;

use crate::{
    Arg, Array, Device,
    code::{Job, Key, Slot, Step, Tile, index},
    fuse::{Cache, Graph, Leaf, cached},
};

/// The elements of a tile along an axis without gaps.
const LONG: u32 = 1024;

/// The most threads of a group of a GPU that needs no subgroup.
const THREADS: u32 = 256;

/// About how many instructions a thread of a GPU has without a loop. Its registers and the
/// cache for its code are small.
const BODY: u32 = 256;

/// Extents up to this one are part of the code, so that short rows need no masks.
const SHORT: usize = 16;

/// Elements of less than a byte are written in words of this many bits.
pub(crate) const WORD: usize = 32;

/// The tiles and groups that a kind of device wants.
struct Size {
    /// The side of a tile where some leaf has another order than the result.
    side: u32,

    /// The results that a group carries through its loop.
    sums: u32,

    /// The elements of a tile along the innermost axis, if it has no gaps.
    long: u32,

    /// The fewest and the most elements of a tile along an axis that is combined and has no
    /// gaps.
    row: [u32; 2],

    /// The elements of a tile whose rows are short, and the most rows of it.
    short: u32,
    many: u32,

    /// The most elements of a tile that has both, an axis that is combined and one that
    /// stays.
    most: u32,

    /// Rows from this extent on have a tile of their own.
    rows: usize,

    /// Each thread takes the elements that are as many apart as the group has threads. So
    /// it keeps whole results if the shorter one of two axes is the outer one.
    has_threads: bool,

    /// The groups that keep the device busy, and the elements that each is worth.
    groups: usize,
    least: usize,
}

impl Size {
    /// Returns the sizes for a device, and for elements that cost so many instructions.
    fn new(caps: &Caps, cost: u32) -> Self {
        // The elements that each thread of a GPU can have. The optimizer may choose only one
        // subgroup of threads, if elements of less than a byte share their memory.
        let body = 1 << (BODY / cost.max(1)).max(1).ilog2();
        let most = body.min(16);
        let few = body.min(4);
        let whole = body * caps.subgroups.1.max(32);
        let threads = THREADS.min(caps.max_threads);

        match caps.kind {
            // A block of 16 x 16 stays in the cache, and sums in registers. Each group
            // costs more than a loop, so there are only enough of them for all cores.
            Kind::Cpu => Self {
                side: 16,
                sums: 64,
                long: LONG,
                row: [LONG / 16, LONG],
                short: LONG,
                many: LONG,
                most: 4096,
                rows: LONG as usize / 8,
                has_threads: false,
                groups: 64,
                least: 1 << 15,
            },

            // Threads have a few elements each. Most sums need no shared memory: a thread has
            // results of its own, or one subgroup combines the row of a group. Groups cost
            // nothing, and there have to be thousands of threads.
            Kind::Gpu => Self {
                side: (8 * body).min(32),
                sums: threads,
                long: whole.min(threads * few),
                row: [1, most].map(|n| n * caps.subgroups.1.max(1)),
                short: whole.min(threads * most),
                many: threads,
                most: whole.min(threads * few),
                rows: SHORT + 1,
                has_threads: true,
                groups: 1024,
                least: 1,
            },
        }
    }
}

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
        caps: &Caps,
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

        let cost = graph.items.iter().map(|item| item.cost()).sum();
        let size = Size::new(caps, cost);
        let tiles = cut(&size, &extents, folded, job, (&leaves, &out), split);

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

            share(&size, steps(false), steps(true), extents.iter().product())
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

        // The innermost axes have a dimension of the grid each, and all others the last.
        let axes = self
            .key
            .axes(false)
            .into_iter()
            .map(|axis| self.cells[axis]);
        let mut grid = [1; 3];

        for (k, n) in axes.chain([self.split.parts]).enumerate() {
            grid[k.min(2)] *= n;
        }

        kernel.run(grid, &args)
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

    if axes.is_empty() {
        // A single element. Something is combined if there was anything to combine.
        let on = folded != 0;
        for leaf in leaves {
            leaf.strides = vec![1];
        }
        out.strides = vec![isize::from(!on)];

        return (vec![1], u32::from(on));
    }

    for leaf in leaves.iter_mut().chain([out]) {
        leaf.strides = axes.iter().map(|&(.., k)| leaf.strides[k]).collect();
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
    size: &Size,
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

    // A row that is combined needs no tile beyond its end.
    let row = |axis: usize| {
        let [least, most] = size.row;
        let whole = extents[axis].min(most as usize) as u32;

        tile(axis, whole.next_power_of_two().max(least))
    };
    // Vectors run along the axis that is last in memory.
    let pair = |a: Tile, b: Tile| {
        if size.has_threads && a.len > b.len {
            vec![b, a]
        } else {
            vec![a, b]
        }
    };
    let (sums, most) = (size.sums, size.most);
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

            return vec![tile(other, size.side), tile(last, size.side)];
        }

        if last > 0 && n < LONG as usize / 8 {
            let own = short(n);
            let rows = (size.short / own).clamp(1, size.many);

            return pair(tile(last - 1, rows), tile(last, own));
        }

        return vec![tile(last, size.long)];
    }

    let Some(r) = inner(true) else {
        // Every axis that is combined has extent 1.
        return vec![tile(last, sums)];
    };
    let Some(k) = inner(false) else {
        return vec![row(r)];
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
            vec![row(r)]
        } else {
            vec![tile(k, sums)]
        };
    }

    match (r == last, n) {
        (true, n) if n >= size.rows => vec![row(r)],

        (true, n) => {
            let own = short(n);
            pair(tile(k, sums.min(most / own)), tile(r, own))
        }

        (false, n) if n <= SHORT => {
            let own = short(n);
            pair(tile(r, sums.min(most / own)), tile(k, own))
        }

        (false, _) => vec![tile(k, sums)],
    }
}

/// Decides how many groups share the steps of one result. There are `results` tiles of
/// results, and `len` elements in all.
fn share(size: &Size, results: usize, steps: usize, len: usize) -> Split {
    // The parts are combined in the same way, so there have to be fewer than steps.
    let most = (len / results / size.least).clamp(1, steps.div_ceil(8).max(1));
    let parts = (size.groups / results).clamp(1, most);
    let each = steps.div_ceil(parts).max(1);

    Split {
        tile: 1,
        each,
        parts: steps.div_ceil(each).max(1),
    }
}
