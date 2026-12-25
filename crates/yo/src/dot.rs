//! Products of matrices.
//!
//! On a CPU, a group computes 64 rows and as many columns as two vector registers hold.
//! For each block of the inner extent, it copies its columns of the right matrix to
//! memory that follows itself, and runs over them for four rows at a time. So the
//! innermost loop reads one stream of neighbors and four numbers of the left matrix,
//! whatever order the matrices have in memory.
//!
//! On a GPU, a group computes a tile of 64 x 64. For each block of the inner extent, it copies
//! its part of both matrices to the memory that its threads share, as each element is needed
//! by many of them.
//!
//! Rows and columns outside of the result repeat the last one, or are zero, and only the
//! final store leaves them out. So the inner loops need no masks.

use yo_device::{Caps, Error, Kind, Result};
use yo_yl::{Access, Builder, Flags, Func, Op, Param, Scalar, Space, Ty, Val};

use crate::{
    Arg, Array, DType, Fun, Tensor,
    code::{greatest, index, numbers, pointer},
    fuse::{Cache, cached},
    ops::broadcast,
    tensor::{Expr, Place},
};

impl Tensor {
    /// Returns the product of matrices, by the rules of NumPy: the last two axes are rows
    /// and columns, those before broadcast, and a tensor with one axis is a row on the
    /// left and a column on the right.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        self.meets(other)?;

        let (rank_a, rank_b) = (self.shape().len(), other.shape().len());
        if rank_a == 0 || rank_b == 0 {
            return Err(Error::new("a number is no matrix: use *"));
        }

        let row = if rank_a == 1 {
            self.expand(0)?
        } else {
            self.clone()
        };
        let column = if rank_b == 1 {
            other.expand(1)?
        } else {
            other.clone()
        };

        let (outer_a, [m, k]) = matrix(row.shape());
        let (outer_b, [inner, n]) = matrix(column.shape());
        if k != inner {
            return Err(Error::new(format!(
                "matrices of shape {:?} and {:?} have no product: {k} is not {inner}",
                self.shape(),
                other.shape()
            )));
        }

        let mut dtype = self.dtype().promote(other.dtype());
        if dtype == DType::U1 {
            dtype = DType::I32;
        }
        if dtype.bits() < 8 {
            return Err(Error::new(format!(
                "there are no products of {dtype} matrices"
            )));
        }

        let outer = broadcast(outer_a, outer_b)?;
        let mut shape = outer.clone();
        shape.extend((rank_a > 1).then_some(m));
        shape.extend((rank_b > 1).then_some(n));

        if k == 0 {
            return Self::zeros(self.device(), &shape, dtype);
        }

        // Without two sides, a combination of products is faster.
        if m == 1 || n == 1 {
            let left = row.cast(dtype)?.expand(-1)?;
            let right = column.cast(dtype)?.expand(-3)?;
            let sums = left.mul(&right)?;

            // A tensor with one axis has no side in the result.
            let axes = match (rank_a, rank_b) {
                (1, 1) => vec![-3, -2, -1],
                (1, _) => vec![-3, -2],
                (_, 1) => vec![-2, -1],
                _ => vec![-2],
            };

            return sums.fold(Fun::Add, &axes.into(), false);
        }

        let whole = |t: &Self, inner: [usize; 2]| {
            t.cast(dtype)?
                .broadcast_to(&[&outer[..], &inner[..]].concat())
        };
        let pair = [whole(&row, [m, k])?, whole(&column, [k, n])?];

        Self::lazy(self.device(), dtype, shape, Expr::Dot(pair))
    }
}

/// Splits a shape of at least two axes before the last two.
fn matrix(shape: &[usize]) -> (&[usize], [usize; 2]) {
    let (outer, inner) = shape.split_at(shape.len() - 2);

    (outer, [inner[0], inner[1]])
}

/// Rows that a group computes at once, in registers.
const ROWS: u32 = 4;

/// How many times [`ROWS`] a group has.
const TIMES: u32 = 16;

/// The block of the inner extent, whose copy fits the cache next to a core.
const DEPTH: u32 = 512;

/// The least and the greatest side of a tile on a GPU. Small matrices need no large ones.
const SIDES: [u32; 2] = [16, 64];

/// The block of the inner extent whose parts of both matrices the threads of a GPU share.
const SHARED: u32 = 32;

/// What the code depends on.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    dtype: DType,

    /// The rows and columns of a tile.
    tile: [u32; 2],

    /// The threads of a group share memory.
    is_shared: bool,

    /// Neighbors in a row of the right matrix are neighbors in memory.
    unit: bool,

    /// Indices need 64 bits.
    wide: bool,
}

/// The numbers that a launch gives, in the order of the parameters.
#[derive(Clone, Copy)]
enum Slot {
    /// The extents of the result, and the one that is summed over.
    M,
    N,
    K,
    /// The first position in each matrix, and its strides for the batch, the row and the
    /// column.
    A0,
    Ab,
    Am,
    Ak,
    B0,
    Bb,
    Bk,
    Bn,
}

/// The number of [`Slot`]s.
const SLOTS: usize = 11;

/// Returns the product of two tensors with the same outer axes, as an array.
pub(crate) fn compute(cache: &mut Cache, a: &Tensor, b: &Tensor) -> Result<Array> {
    let device = a.device();
    let [x, y] = [a.ready(cache)?, b.ready(cache)?];
    let rank = a.shape().len();
    let (outer, inner) = a.shape().split_at(rank - 2);
    let (m, k, n) = (inner[0], inner[1], b.shape()[rank - 1]);
    let batch: usize = outer.iter().product();

    let dtype = a.dtype();
    let out = device.array(dtype.elem, batch * m * n)?;

    let is_shared = device.caps().kind == Kind::Gpu;
    let tile = if is_shared {
        [m, n].map(|n| side(device.caps(), dtype, n))
    } else {
        [ROWS * TIMES, columns(dtype)]
    };
    let [rows, columns] = tile.map(|n| n as usize);

    // The outer axes become one if the strides permit, else each has its own launch.
    let steps = [&x, &y].map(|place| joined(outer, &place.strides[..rank - 2]));
    let (count, times, steps) = match steps {
        [Some(a), Some(b)] => (batch, 1, [a, b]),
        _ => (1, batch, [0, 0]),
    };

    let room = i64::from(i32::MAX) / 2;
    let reach = |place: &Place, shape: &[usize]| {
        let (low, high) = place.span(shape);
        (high.max(low) + shape.iter().sum::<usize>()) as i64
    };
    let wide = reach(&x, a.shape()) > room
        || reach(&y, b.shape()) > room
        || (batch * (m + rows) * (n + columns)) as i64 > room;

    let key = Key {
        dtype,
        tile,
        is_shared,
        unit: y.strides[rank - 1] == 1,
        wide,
    };
    let kernel = cached(&mut cache.dots, &key, device, || Gen::new(key).kernel())?;

    for t in 0..times {
        let [from_a, from_b] = [&x, &y].map(|place| place.offset as isize + at(t, outer, place));
        let slots: [isize; SLOTS] = [
            m as isize,
            n as isize,
            k as isize,
            from_a,
            steps[0],
            x.strides[rank - 2],
            x.strides[rank - 1],
            from_b,
            steps[1],
            y.strides[rank - 2],
            y.strides[rank - 1],
        ];
        let part = out.slice(t * m * n, count * m * n)?;

        let mut args = vec![
            Arg::Array(&x.array),
            Arg::Array(&y.array),
            Arg::Array(&part),
        ];
        args.extend(slots.map(|v| index(v, wide)));
        kernel.run([count, n.div_ceil(columns), m.div_ceil(rows)], &args)?;
    }

    Ok(out)
}

/// Returns the columns of a tile, which fill two vectors.
fn columns(dtype: DType) -> u32 {
    if dtype.bits() == 64 { 8 } else { 16 }
}

/// Returns the side of a tile on a GPU for an extent of the result.
fn side(caps: &Caps, dtype: DType, extent: usize) -> u32 {
    let [least, most] = SIDES;
    let side = extent.clamp(least as usize, most as usize) as u32;

    // Parts of both matrices have to fit.
    let fits = caps.shared_bytes / (2 * SHARED * dtype.bits() / 8);

    side.next_power_of_two().min(1 << fits.max(1).ilog2())
}

/// Returns the stride of several axes as one, if they are.
fn joined(shape: &[usize], strides: &[isize]) -> Option<isize> {
    let mut axes = shape.iter().zip(strides).rev().filter(|&(&d, _)| d != 1);
    let Some((&d, &stride)) = axes.next() else {
        return Some(0);
    };
    let mut next = stride * d as isize;

    for (&d, &s) in axes {
        if s != next {
            return None;
        }
        next *= d as isize;
    }

    Some(stride)
}

/// Returns the distance of the outer index with the number `t` from the first one.
fn at(mut t: usize, shape: &[usize], place: &Place) -> isize {
    let mut out = 0;

    for (&d, &stride) in shape.iter().zip(&place.strides).rev() {
        out += (t % d) as isize * stride;
        t /= d;
    }

    out
}

/// Writes the kernel.
struct Gen {
    b: Builder,
    key: Key,
    int: Scalar,
    ptrs: [Val; 3],
    slots: [Val; SLOTS],
}

impl Gen {
    fn new(key: Key) -> Self {
        let mut b = Builder::new("matmul");
        let elem = key.dtype.elem;
        let int = if key.wide { Scalar::I64 } else { Scalar::I32 };

        let ptrs = [
            b.param(pointer("a", elem, Access::Read)),
            b.param(pointer("b", elem, Access::Read)),
            b.param(pointer("y", elem, Access::ReadWrite)),
        ];
        let names = [
            "m", "n", "k", "a0", "ab", "am", "ak", "b0", "bb", "bk", "bn",
        ];
        let most = greatest(key.wide);
        let slots = std::array::from_fn(|k| {
            b.param(if k < 3 {
                Param::ranged(names[k], int, 1, most)
            } else {
                Param::scalar(names[k], int)
            })
        });

        Self {
            b,
            key,
            int,
            ptrs,
            slots,
        }
    }

    fn slot(&self, slot: Slot) -> Val {
        self.slots[slot as usize]
    }

    fn int(&mut self, v: u32) -> Val {
        self.b.int(Ty::scalar(self.int), i64::from(v))
    }

    fn add(&mut self, a: Val, b: Val) -> Val {
        self.b.elem(Op::Add, &[a, b], Flags::NSW)
    }

    fn mul(&mut self, a: Val, b: Val) -> Val {
        self.b.elem(Op::Mul, &[a, b], Flags::NSW)
    }

    /// Returns `a * b + c`.
    fn mul_add(&mut self, a: Val, b: Val, c: Val) -> Val {
        let v = self.mul(a, b);
        self.add(v, c)
    }

    /// Adds the product of elements to a sum. It may round once or twice.
    fn accumulate(&mut self, a: Val, b: Val, sum: Val) -> Val {
        let dtype = self.key.dtype;
        let flags = if dtype.is_float() {
            Flags::CONTRACT
        } else {
            Flags::NONE
        };
        let op = |fun: Fun| fun.op(dtype).expect("every type has it");
        let v = self.b.elem(op(Fun::Mul), &[a, b], flags);

        self.b.elem(op(Fun::Add), &[v, sum], flags)
    }

    /// Returns the numbers of the rows or columns of a tile as a tile of `[rows, 1]` or
    /// `[columns]`, from `first` on.
    fn lanes(&mut self, first: Val, count: u32, is_row: bool) -> Val {
        let lane = numbers(&mut self.b, self.int, count, is_row);

        self.shift(first, lane)
    }

    /// Returns `first + lane` for each number of a tile.
    fn shift(&mut self, first: Val, lane: Val) -> Val {
        let first = self.b.splat(first, self.b.ty(lane));

        self.add(first, lane)
    }

    /// Returns `lane * stride + first` for each number of a tile.
    fn place(&mut self, lane: Val, stride: Val, first: Val) -> Val {
        let stride = self.b.splat(stride, self.b.ty(lane));
        let lane = self.mul(lane, stride);

        self.shift(first, lane)
    }

    /// Returns the smaller of an index and the last one of an extent.
    fn clamp(&mut self, lane: Val, extent: Val) -> Val {
        let one = self.int(1);
        let last = self.b.elem(Op::Sub, &[extent, one], Flags::NSW);
        let last = self.b.splat(last, self.b.ty(lane));

        self.b.binary(Op::SMin, lane, last)
    }

    fn below(&mut self, lane: Val, extent: Val) -> Val {
        let extent = self.b.splat(extent, self.b.ty(lane));

        self.b.binary(Op::Slt, lane, extent)
    }

    /// Returns the batch and the first row and column of this group. Batches are the innermost
    /// dimension of the grid, which costs a CPU the least: matrices may be small.
    fn origin(&mut self, rows: u32, columns: u32) -> [Val; 3] {
        let [batch, column, row] = [0, 1, 2].map(|k| {
            let id = self.b.group_id(k);
            self.b.resize(id, false, self.int)
        });
        let [rows, columns] = [rows, columns].map(|n| self.int(n));

        [batch, self.mul(row, rows), self.mul(column, columns)]
    }

    /// Returns the positions of a tile in the result, and which of them exist.
    fn result(&mut self, batch: Val, row: Val, column: Val, whole: Ty) -> (Val, Val) {
        let (m, n) = (self.slot(Slot::M), self.slot(Slot::N));
        let size = self.mul(m, n);
        let first = self.mul(batch, size);

        let at = self.place(row, n, first);
        let at = self.b.broadcast(at, whole);
        let lane = self.b.broadcast(column, whole);
        let at = self.add(at, lane);

        let rows = self.exist(row, Slot::M, whole);
        let columns = self.exist(column, Slot::N, whole);

        (at, self.b.binary(Op::And, rows, columns))
    }

    fn kernel(mut self) -> Func {
        if self.key.is_shared {
            self.share();
        } else {
            self.pack();
        }

        self.b.finish()
    }

    /// Writes the kernel of a CPU, which packs columns of the right matrix.
    fn pack(&mut self) {
        let elem = self.key.dtype.elem;
        let [rows, columns] = self.key.tile;
        let width = self.int(columns);
        let [batch, first_row, first] = self.origin(rows, columns);
        let whole = self.b.tile(elem, &[ROWS, columns]);
        let line = self.b.tile(elem, &[columns]);

        let [zero, one, depth] = [0, 1, DEPTH].map(|n| self.int(n));
        let [m, n, inner] = [Slot::M, Slot::N, Slot::K].map(|slot| self.slot(slot));
        let near = self.b.alloc(Space::Private, elem, DEPTH * columns);

        let column = self.lanes(first, columns, false);
        let exists = self.below(column, n);
        let own = self.lanes(zero, columns, false);

        let from_a = self.mul_add(batch, self.slot(Slot::Ab), self.slot(Slot::A0));
        let from_b = self.mul_add(batch, self.slot(Slot::Bb), self.slot(Slot::B0));

        // The last group has fewer rows.
        let four = self.int(ROWS);
        let rest = self.b.elem(Op::Sub, &[m, first_row], Flags::NSW);
        let three = self.int(ROWS - 1);
        let rest = self.add(rest, three);
        let rest = self.b.binary(Op::UDiv, rest, four);
        let times = self.int(TIMES);
        let times = self.b.binary(Op::SMin, rest, times);

        let (blocks, start, _) = self.b.open([zero, inner, depth], &[]);
        let count = self.b.elem(Op::Sub, &[inner, start], Flags::NSW);
        let count = self.b.binary(Op::SMin, count, depth);

        // Copy the columns.
        let (copy, k, _) = self.b.open([zero, count, one], &[]);
        let depth_at = self.add(start, k);
        let from = self.mul_add(depth_at, self.slot(Slot::Bk), from_b);
        let at = if self.key.unit {
            self.shift(from, column)
        } else {
            self.place(column, self.slot(Slot::Bn), from)
        };
        let v = self.b.load_mask(line, self.ptrs[1], at, exists);
        let to = self.mul(k, width);
        let to = self.shift(to, own);
        self.b.store(near, to, v);
        self.b.close(copy, &[]);

        // Go on with the sums of the block before.
        let (bands, band, _) = self.b.open([zero, times, one], &[]);
        let row = self.mul_add(band, four, first_row);
        let row = self.lanes(row, ROWS, true);
        let (at, mask) = self.result(batch, row, column, whole.with(self.int));
        let later = self.b.binary(Op::Ne, start, zero);
        let later = self.b.splat(later, self.b.ty(mask));
        let later = self.b.binary(Op::And, later, mask);
        let old = self.b.load_mask(whole, self.ptrs[2], at, later);

        let inside = self.clamp(row, m);
        let from = self.place(inside, self.slot(Slot::Am), from_a);

        let (sums, k, sum) = self.b.open([zero, count, one], &[old]);
        let depth_at = self.add(start, k);
        let near_a = self.mul(depth_at, self.slot(Slot::Ak));
        let near_a = self.shift(near_a, from);
        let x = self.b.ty(near_a).with(elem);
        let x = self.b.load(x, self.ptrs[0], near_a);
        let x = self.b.broadcast(x, whole);

        let to = self.mul(k, width);
        let to = self.shift(to, own);
        let y = self.b.load(line, near, to);
        let y = self.b.broadcast(y, whole);

        let next = self.accumulate(x, y, sum[0]);
        let sum = self.b.close(sums, &[next])[0];
        self.b.store_mask(self.ptrs[2], at, sum, mask);

        self.b.close(bands, &[]);
        self.b.close(blocks, &[]);
    }

    /// Writes the kernel of a GPU, whose threads share blocks of both matrices.
    fn share(&mut self) {
        let elem = self.key.dtype.elem;
        let [rows, columns] = self.key.tile;
        let [batch, row, column] = self.origin(rows, columns);
        let whole = self.b.tile(elem, &[rows, columns]);

        let row = self.lanes(row, rows, true);
        let column = self.lanes(column, columns, false);

        let from = self.mul_add(batch, self.slot(Slot::Ab), self.slot(Slot::A0));
        let from_a = self.place(row, self.slot(Slot::Am), from);

        let from = self.mul_add(batch, self.slot(Slot::Bb), self.slot(Slot::B0));
        let from_b = if self.key.unit {
            self.shift(from, column)
        } else {
            self.place(column, self.slot(Slot::Bn), from)
        };

        let near_a = self.b.alloc(Space::Private, elem, rows * SHARED);
        let near_b = self.b.alloc(Space::Private, elem, SHARED * columns);

        // Whole blocks, and then what is left.
        let inner = self.slot(Slot::K);
        let depth = self.int(SHARED);
        let count = self.b.binary(Op::UDiv, inner, depth);
        let end = self.mul(count, depth);
        let mut sum = self.b.bits(whole, 0);

        for (is_rest, [from, to]) in [(false, [self.int(0), end]), (true, [end, inner])] {
            let (blocks, start, sums) = self.b.open([from, to, depth], &[sum]);

            // Beyond the end is the last element again, which no sum takes.
            let across = self.lanes(start, SHARED, false);
            let down = self.lanes(start, SHARED, true);
            let [across, down] = if is_rest {
                [across, down].map(|lane| self.clamp(lane, inner))
            } else {
                [across, down]
            };

            let near = self.b.tile(elem, &[rows, SHARED]);
            let exists = self.exist(row, Slot::M, near);
            self.copy((self.ptrs[0], from_a, exists), across, Slot::Ak, near_a);

            let near = self.b.tile(elem, &[SHARED, columns]);
            let exists = self.exist(column, Slot::N, near);
            self.copy((self.ptrs[1], from_b, exists), down, Slot::Bk, near_b);

            let count = if is_rest {
                self.b.elem(Op::Sub, &[inner, start], Flags::NSW)
            } else {
                depth
            };
            let next = self.multiply(near_a, near_b, count, sums[0]);
            sum = self.b.close(blocks, &[next])[0];
        }

        let (at, mask) = self.result(batch, row, column, whole.with(self.int));
        self.b.store_mask(self.ptrs[2], at, sum, mask);
    }

    /// Returns which elements of a tile are within an extent of the result. The comparison is
    /// one of the whole tile, so that groups inside of all extents get a version without masks.
    fn exist(&mut self, lane: Val, extent: Slot, ty: Ty) -> Val {
        let lane = self.b.broadcast(lane, ty.with(self.int));

        self.below(lane, self.slot(extent))
    }

    /// Copies a block of a matrix to `near`. The position of an element is the sum of `from`,
    /// for the side of the result, and of the index along the inner extent times a stride.
    fn copy(&mut self, (ptr, from, exists): (Val, Val, Val), inner: Val, stride: Slot, near: Val) {
        let index = self.b.ty(exists).with(self.int);
        let zero = self.int(0);
        let inner = self.place(inner, self.slot(stride), zero);
        let [from, inner] = [from, inner].map(|lane| self.b.broadcast(lane, index));
        let at = self.add(from, inner);

        let v = (self.b).load_mask(index.with(self.key.dtype.elem), ptr, at, exists);
        let to = self.b.iota(index);
        self.b.store(near, to, v);
    }

    /// Adds the products of the first `count` columns and rows of two blocks to a sum.
    fn multiply(&mut self, a: Val, b: Val, count: Val, sum: Val) -> Val {
        let [rows, columns] = self.key.tile;
        let whole = self.b.ty(sum);
        let [zero, one, depth, width] = [0, 1, SHARED, columns].map(|n| self.int(n));

        let row = self.lanes(zero, rows, true);
        let from_a = self.place(row, depth, zero);
        let column = self.lanes(zero, columns, false);
        let index = whole.with(self.int);
        let [from_a, column] = [from_a, column].map(|lane| self.b.broadcast(lane, index));

        // Each thread reads the elements that it needs, though others need them too.
        let (open, k, sums) = self.b.open([zero, count, one], &[sum]);

        let at = self.shift(k, from_a);
        let x = self.b.load(whole, a, at);

        let first = self.mul(k, width);
        let at = self.shift(first, column);
        let y = self.b.load(whole, b, at);

        let next = self.accumulate(x, y, sums[0]);

        self.b.close(open, &[next])[0]
    }
}
