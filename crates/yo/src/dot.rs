//! Products of matrices.
//!
//! On a CPU a group computes 64 rows and as many columns as two vector registers hold.
//! For each block of the inner extent, it copies its columns of the right matrix to
//! memory that follows itself, and runs over them for four rows at a time. So the
//! innermost loop reads one stream of neighbors and four numbers of the left matrix,
//! whatever order the matrices have in memory.
//!
//! On a GPU a group computes a tile with one loop over the inner extent.
//!
//! Rows and columns outside of the result repeat the last one, or are zero, and only the
//! final store leaves them out. So the inner loops need no masks.

use yo_device::{Error, Kind, Result};
use yo_yl::{Access, Builder, Flags, Func, Inst, Op, Param, Scalar, Space, Ty, Val};

use crate::{Arg, Array, DType, Fun, Tensor, code::pointer, fuse::Cache, tensor::Place};

/// Rows that a group of a CPU computes at once, in registers.
const ROWS: u32 = 4;

/// How many times [`ROWS`] a group has.
const TIMES: u32 = 16;

/// The block of the inner extent, whose copy fits the cache next to a core.
const DEPTH: u32 = 512;

/// The rows and columns of a tile on a GPU.
const TILE: [u32; 2] = [32, 32];

/// What the code depends on.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    dtype: DType,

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
    /// The number of tiles along rows and columns.
    Rows,
    Columns,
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
const SLOTS: usize = 13;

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

    let is_gpu = device.caps().kind == Kind::Gpu;
    let [rows, columns] = if is_gpu {
        TILE
    } else {
        [ROWS * TIMES, columns(dtype)]
    }
    .map(|n| n as usize);
    let cells = [m.div_ceil(rows), n.div_ceil(columns)];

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
        unit: y.strides[rank - 1] == 1,
        wide,
    };
    let kernel = match cache.dots.get(&key) {
        Some(known) => known.clone(),
        None => {
            let func = Gen::new(key).kernel(is_gpu);
            let new = device.compile(&func)?;
            cache.dots.insert(key, new.clone());
            new
        }
    };

    for t in 0..times {
        let [from_a, from_b] = [&x, &y].map(|place| place.offset as isize + at(t, outer, place));
        let numbers: [isize; SLOTS] = [
            m as isize,
            n as isize,
            k as isize,
            cells[0] as isize,
            cells[1] as isize,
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

        let mask = if wide { u64::MAX } else { u64::from(u32::MAX) };
        let mut args = vec![
            Arg::Array(&x.array),
            Arg::Array(&y.array),
            Arg::Array(&part),
        ];
        args.extend(numbers.iter().map(|&v| Arg::Bits(v as u64 & mask)));
        kernel.run(count * cells[0] * cells[1], &args)?;
    }

    Ok(out)
}

/// Returns the columns of a tile on a CPU, which fill two vectors.
fn columns(dtype: DType) -> u32 {
    if dtype.bits() == 64 { 8 } else { 16 }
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

/// Fails if elements of a type have no products and sums.
pub(crate) fn check(dtype: DType) -> Result<()> {
    if dtype.bits() < 8 {
        return Err(Error::new(format!(
            "there are no products of {dtype} matrices"
        )));
    }

    Ok(())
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
            "m", "n", "k", "rows", "columns", "a0", "ab", "am", "ak", "b0", "bb", "bk", "bn",
        ];
        let most = if key.wide {
            i64::MAX
        } else {
            i64::from(i32::MAX)
        };
        let slots = std::array::from_fn(|k| {
            b.param(if k < 5 {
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
        let line = self.b.tile(self.int, &[count]);
        let mut v = self.b.iota(line);
        let mut ty = line;

        if is_row {
            ty = self.b.tile(self.int, &[count, 1]);
            v = self.b.push(Inst::new(Op::Reshape, ty, &[v]));
        }
        let first = self.b.splat(first, ty);

        self.add(first, v)
    }

    /// Returns `lane * stride + first` for each number of a tile.
    fn place(&mut self, lane: Val, stride: Val, first: Val) -> Val {
        let ty = self.b.ty(lane);
        let stride = self.b.splat(stride, ty);
        let first = self.b.splat(first, ty);

        self.mul_add(lane, stride, first)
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

    /// Returns the batch and the first row and column of this group.
    fn origin(&mut self, rows: u32, columns: u32) -> [Val; 3] {
        let id = self.b.group_id(0);
        let id = self.b.resize(id, false, self.int);
        let (across, down) = (self.slot(Slot::Columns), self.slot(Slot::Rows));

        let column = self.b.binary(Op::URem, id, across);
        let rest = self.b.binary(Op::UDiv, id, across);
        let row = self.b.binary(Op::URem, rest, down);
        let batch = self.b.binary(Op::UDiv, rest, down);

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

        let rows = self.below(row, m);
        let rows = self.b.broadcast(rows, whole);
        let columns = self.below(column, n);
        let columns = self.b.broadcast(columns, whole);

        (at, self.b.binary(Op::And, rows, columns))
    }

    fn kernel(mut self, is_gpu: bool) -> Func {
        if is_gpu {
            self.tiles();
        } else {
            self.blocks();
        }

        self.b.finish()
    }

    fn tiles(&mut self) {
        let [rows, columns] = TILE;
        let elem = self.key.dtype.elem;
        let [batch, row, column] = self.origin(rows, columns);
        let row = self.lanes(row, rows, true);
        let column = self.lanes(column, columns, false);
        let whole = self.b.tile(elem, &[rows, columns]);

        let ab = self.slot(Slot::Ab);
        let from = self.mul_add(batch, ab, self.slot(Slot::A0));
        let inside = self.clamp(row, self.slot(Slot::M));
        let from_a = self.place(inside, self.slot(Slot::Am), from);

        let bb = self.slot(Slot::Bb);
        let from = self.mul_add(batch, bb, self.slot(Slot::B0));
        let inside = self.clamp(column, self.slot(Slot::N));
        let from_b = self.place(inside, self.slot(Slot::Bn), from);

        let zero = self.b.bits(whole, 0);
        let bounds = [self.int(0), self.slot(Slot::K), self.int(1)];
        let (open, k, sums) = self.b.open(bounds, &[zero]);

        let at = self.mul(k, self.slot(Slot::Ak));
        let at = self.b.splat(at, self.b.ty(from_a));
        let at = self.add(from_a, at);
        let x = self.b.load(self.b.ty(at).with(elem), self.ptrs[0], at);
        let x = self.b.broadcast(x, whole);

        let at = self.mul(k, self.slot(Slot::Bk));
        let at = self.b.splat(at, self.b.ty(from_b));
        let at = self.add(from_b, at);
        let y = self.b.load(self.b.ty(at).with(elem), self.ptrs[1], at);
        let y = self.b.broadcast(y, whole);

        let next = self.accumulate(x, y, sums[0]);
        let sum = self.b.close(open, &[next])[0];

        let (at, mask) = self.result(batch, row, column, whole.with(self.int));
        self.b.store_mask(self.ptrs[2], at, sum, mask);
    }

    fn blocks(&mut self) {
        let elem = self.key.dtype.elem;
        let columns = columns(self.key.dtype);
        let width = self.int(columns);
        let [batch, first_row, first] = self.origin(ROWS * TIMES, columns);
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
            let from = self.b.splat(from, self.b.ty(column));
            self.add(from, column)
        } else {
            self.place(column, self.slot(Slot::Bn), from)
        };
        let v = self.b.load_mask(line, self.ptrs[1], at, exists);
        let to = self.mul(k, width);
        let to = self.b.splat(to, self.b.ty(own));
        let to = self.add(to, own);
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
        let near_a = self.b.splat(near_a, self.b.ty(from));
        let near_a = self.add(from, near_a);
        let x = self
            .b
            .load(self.b.ty(near_a).with(elem), self.ptrs[0], near_a);
        let x = self.b.broadcast(x, whole);

        let to = self.mul(k, width);
        let to = self.b.splat(to, self.b.ty(own));
        let to = self.add(to, own);
        let y = self.b.load(line, near, to);
        let y = self.b.broadcast(y, whole);

        let next = self.accumulate(x, y, sum[0]);
        let sum = self.b.close(sums, &[next])[0];
        self.b.store_mask(self.ptrs[2], at, sum, mask);

        self.b.close(bands, &[]);
        self.b.close(blocks, &[]);
    }
}
