//! Code for one part of a tile.
//!
//! A [`Pos`] says which elements the part has. [`Tiles::eval`] gives their values: it
//! computes an operation from the same part of its operands, and reads other parts from
//! memory. Tiles that follow from the position are computed for any part.

use rustc_hash::FxHashMap;
use yo_ana::strides;
use yo_device::Result;
use yo_yl::{Builder, Flags, Inst, MAX_RANK, Op, Scalar, Shape, Ty, Val};

use crate::{
    near::deposit,
    split::{Part, lanes},
    tile::{Tiles, unsupported, when},
};

/// The values of one part that were computed so far.
pub(crate) type Memo = FxHashMap<Val, Val>;

/// A part of a tile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pos {
    /// The row-major number of the first element.
    pub(crate) flat: Val,

    /// The number of the shape that the index refers to.
    shape: u16,

    /// The index of the first element in each dimension.
    pub(crate) coords: [Val; MAX_RANK],

    /// Neighbors along the last dimension that belong to the part.
    pub(crate) lanes: u32,

    /// The number of the part, if it is known while compiling.
    part: Option<usize>,

    /// Whether this thread has the element for itself, if some threads only repeat one.
    pub(crate) active: Option<Val>,
}

/// How a part addresses memory.
enum Index {
    /// Neighbors from a scalar index on.
    Near(Val),

    /// One element for all lanes.
    Same(Val),

    /// An index for each lane.
    Far(Val),
}

impl Pos {
    /// Returns the part of a tile of type `ty` that starts at an element.
    pub(crate) fn new(ty: Ty, flat: Val, coords: [Val; MAX_RANK], lanes: u32) -> Self {
        Self {
            flat,
            shape: ty.shape(),
            coords,
            lanes,
            part: None,
            active: None,
        }
    }
}

impl Tiles<'_> {
    /// Returns all parts of a tile.
    pub(crate) fn places(&mut self, ty: Ty) -> Vec<Pos> {
        let shape = *self.src.shape(ty);
        let threads = self.plan.threads;
        let parts = self.plan.parts(&shape);
        let mut out = Vec::with_capacity(parts.len());

        for (k, part) in parts.into_iter().enumerate() {
            if let Some(mask) = self.plan.mask(shape.len()) {
                let flat = self.field(mask, k, 0, shape.len().ilog2());
                let coords = self.fields(mask, k, &shape);

                out.push(Pos {
                    part: Some(k),
                    ..Pos::new(ty, flat, coords, 1)
                });

                continue;
            }

            let mut active = None;

            let (flat, lanes) = match part {
                Part::Run(start, len) => (self.int(start), len),

                Part::Copy(copy, n) => {
                    let thread = self.thread();
                    let base = self.int(copy * threads);
                    let mut flat = self.offset(thread, base);

                    // Threads without an element repeat one.
                    if n < (copy + 1) * threads {
                        let n = self.int(n);
                        active = Some(self.b.binary(Op::Ult, flat, n));
                        flat = self.b.binary(Op::URem, flat, n);
                    }

                    (flat, 1)
                }
            };

            let coords = self.unravel(flat, &shape);

            out.push(Pos {
                part: Some(k),
                active,
                ..Pos::new(ty, flat, coords, lanes)
            });
        }

        out
    }

    /// Returns some bits of the number of an element, whose copy has the bits of the mask
    /// and whose thread has the others.
    fn field(&mut self, mask: u32, copy: usize, from: u32, count: u32) -> Val {
        let known = deposit(copy as u32, mask) >> from & ((1 << count) - 1);
        let mut out = self.int(0);
        let mut at = 0;

        // Each run of ones in the bits of the thread moves as a whole.
        while at < count {
            let rest = !mask >> (from + at);

            if rest & 1 == 0 {
                at += rest.trailing_zeros().min(count - at);
                continue;
            }

            let len = rest.trailing_ones().min(count - at);
            let below = from + at - (mask & ((1 << (from + at)) - 1)).count_ones();

            let thread = self.thread();
            let [skip, ones, to] = [below, (1 << len) - 1, at].map(|n| self.int(n));
            let bits = self.b.binary(Op::LShr, thread, skip);
            let bits = self.b.binary(Op::And, bits, ones);
            let bits = self.b.elem(Op::Shl, &[bits, to], Flags::NSW | Flags::NUW);

            out = self.offset(out, bits);
            at += len;
        }

        let known = self.int(known);

        self.offset(out, known)
    }

    /// Returns the index of an element in each dimension, as [`field`](Self::field) does.
    fn fields(&mut self, mask: u32, copy: usize, shape: &Shape) -> [Val; MAX_RANK] {
        let steps = shape.strides();
        let mut out = [self.int(0); MAX_RANK];

        for (k, &d) in shape.dims().iter().enumerate() {
            out[k] = self.field(mask, copy, steps[k].ilog2(), d.ilog2());
        }

        out
    }

    /// Returns the index of an element in each dimension.
    pub(crate) fn unravel(&mut self, flat: Val, shape: &Shape) -> [Val; MAX_RANK] {
        let steps = shape.strides();
        let mut out = [flat; MAX_RANK];

        for (k, &d) in shape.dims().iter().enumerate() {
            if steps[k] > 1 {
                let step = self.int(steps[k]);
                out[k] = self.b.binary(Op::UDiv, out[k], step);
            }

            if k > 0 {
                let d = self.int(d);
                out[k] = self.b.binary(Op::URem, out[k], d);
            }
        }

        out
    }

    /// Returns the row-major number of an element.
    pub(crate) fn ravel(&mut self, coords: &[Val], steps: &[u32]) -> Val {
        let mut out = self.int(0);

        for (&c, &step) in coords.iter().zip(steps) {
            let step = self.int(step);
            let ahead = self.b.elem(Op::Mul, &[c, step], Flags::NSW | Flags::NUW);

            out = self.offset(out, ahead);
        }

        out
    }

    /// Returns a position plus a distance, which stays inside of the tile.
    pub(crate) fn offset(&mut self, at: Val, ahead: Val) -> Val {
        self.b.elem(Op::Add, &[at, ahead], Flags::NSW | Flags::NUW)
    }

    /// Returns the same elements as a part of a tile of type `ty`.
    fn view(&mut self, pos: &Pos, ty: Ty) -> Pos {
        let shape = *self.src.shape(ty);

        let coords = match (self.plan.mask(shape.len()), pos.part) {
            (Some(mask), Some(copy)) => self.fields(mask, copy, &shape),
            _ => self.unravel(pos.flat, &shape),
        };

        Pos {
            shape: ty.shape(),
            coords,
            ..*pos
        }
    }

    /// Writes one part of a tile to the memory of the tile.
    pub(crate) fn put(&mut self, buf: Val, pos: &Pos, v: Val) {
        self.guard(pos, |b| b.store(buf, pos.flat, v));
    }

    /// Runs code only in the thread that has the element for itself.
    fn guard(&mut self, pos: &Pos, then: impl FnOnce(&mut Builder)) {
        match pos.active {
            Some(active) => when(&mut self.b, active, then),
            None => then(&mut self.b),
        }
    }

    /// Returns one part of a tile.
    pub(crate) fn eval(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let ty = lanes(inst.ty.elem(), pos.lanes);

        if let Some(bits) = inst.bits() {
            return self.b.bits(ty, bits);
        }
        if let Some(&done) = memo.get(&v) {
            return done;
        }

        let home = &self.homes[v.idx()];

        if let (Some(copies), Some(part)) = (&home.copies, pos.part) {
            return copies[part];
        }
        if let Some(buf) = home.buf {
            return self.b.load(ty, buf, pos.flat);
        }

        debug_assert!(home.copies.is_none(), "%{} is not in memory", v.0);

        // Shapes with the same parts share a region, but not the index.
        let indexed = matches!(inst.op, Op::Broadcast | Op::Permute | Op::Reduce);
        let pos = if indexed && inst.ty.shape() != pos.shape {
            self.view(pos, inst.ty)
        } else {
            *pos
        };

        let out = match inst.op {
            Op::Splat => {
                let x = self.one(src.args(v)[0]);
                self.b.splat(x, ty)
            }

            Op::Iota => {
                let first = self.b.resize(pos.flat, false, ty.elem());
                self.ramp(first, 1, ty)
            }

            Op::Lookup => {
                let table = self.one(src.args(v)[0]);
                let index = self.eval(src.args(v)[1], &pos, memo);
                self.b.lookup(table, index)
            }

            Op::Load | Op::LoadMask => self.load(v, &pos, memo),
            Op::Broadcast => self.broadcast(v, &pos),
            Op::Permute => self.permute(v, &pos),
            Op::Reduce => self.fold(v, &pos),
            Op::Reshape => self.reshape(v, &pos, memo),

            _ => {
                // An operation on elements has three operands at most.
                let mut args = [Val::NONE; 3];
                let count = src.args(v).len();

                for (new, &a) in args.iter_mut().zip(src.args(v)) {
                    *new = self.eval(a, &pos, memo);
                }

                let new = Inst::new(inst.op, ty, &args[..count]);
                self.b.push(new.with_flags(inst.flags).with_sub(inst.sub))
            }
        };
        memo.insert(v, out);

        out
    }

    /// Returns a part of a tile that may belong to other parts of the region.
    pub(crate) fn far(&mut self, v: Val, pos: &Pos) -> Val {
        self.eval(v, pos, &mut Memo::default())
    }

    /// Returns `first`, `first + step`, and so on.
    fn ramp(&mut self, first: Val, step: i64, ty: Ty) -> Val {
        let first = self.b.splat(first, ty);

        if ty.is_scalar() || step == 0 {
            return first;
        }

        let mut lane = self.b.iota(ty);

        if step != 1 {
            let step = self.b.int(ty, step);
            lane = self.b.binary(Op::Mul, lane, step);
        }

        self.b.binary(Op::Add, first, lane)
    }

    /// Returns a vector whose lanes are computed one by one.
    fn each(&mut self, ty: Ty, mut lane: impl FnMut(&mut Self, u32) -> Val) -> Val {
        let mut out = self.b.bits(ty, 0);

        for k in 0..ty.lanes() {
            let one = lane(self, k);
            let new = Inst::new(Op::Insert, ty, &[out, one]);

            out = self.b.push(new.with_imm(k));
        }

        out
    }

    /// Returns how a part of an index addresses memory.
    fn index(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Index {
        if pos.lanes == 1 {
            return Index::Near(self.eval(v, pos, memo));
        }

        let src = self.src;
        let last = src.shape(src.ty(v)).dims().len() - 1;
        let step = strides(src, v).map(|s| s[last]);

        let first = Pos {
            lanes: 1,
            part: None,
            ..*pos
        };

        match step {
            Some(1) => Index::Near(self.far(v, &first)),
            Some(0) => Index::Same(self.far(v, &first)),
            _ => Index::Far(self.eval(v, pos, memo)),
        }
    }

    /// Reads a part of a tile from memory of the kernel.
    fn load(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);
        let ty = lanes(inst.ty.elem(), pos.lanes);

        let ptr = self.one(args[0]);
        let index = self.index(args[1], pos, memo);
        let mask = args.get(2).map(|&m| self.eval(m, pos, memo));

        let at = match index {
            Index::Near(at) | Index::Far(at) => at,

            Index::Same(at) if mask.is_none() => {
                let one = Inst::new(Op::Load, Ty::scalar(ty.elem()), &[ptr, at]);
                let one = self.b.push(one.with_flags(inst.flags));

                return self.b.splat(one, ty);
            }

            Index::Same(at) => self.b.splat(at, ty),
        };

        let new = match mask {
            Some(mask) => Inst::new(Op::LoadMask, ty, &[ptr, at, mask]),
            None => Inst::new(Op::Load, ty, &[ptr, at]),
        };

        self.b.push(new.with_flags(inst.flags))
    }

    /// Writes a part of a tile to memory of the kernel.
    pub(crate) fn store(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Result<()> {
        let args = self.src.args(v);

        let ptr = self.one(args[0]);
        let data = self.eval(args[2], pos, memo);
        let mask = args.get(3).map(|&m| self.eval(m, pos, memo));

        let at = match self.index(args[1], pos, memo) {
            Index::Near(at) | Index::Far(at) => at,
            Index::Same(_) => return Err(unsupported("several elements go to the same place")),
        };

        self.guard(pos, |b| match mask {
            Some(mask) => b.store_mask(ptr, at, data, mask),
            None => b.store(ptr, at, data),
        });

        Ok(())
    }

    /// Applies an atomic operation of a tile, one lane after another. Threads that only
    /// repeat an element get zero.
    pub(crate) fn atomic(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let one = Ty::scalar(inst.ty.elem());
        let ty = lanes(inst.ty.elem(), pos.lanes);

        let ptr = self.one(src.args(v)[0]);
        let operands: Vec<Val> = src.args(v)[1..]
            .iter()
            .map(|&a| self.eval(a, pos, memo))
            .collect();
        let zero = self.b.bits(ty, 0);

        let run = |b: &mut Builder| {
            let mut out = zero;

            for k in 0..pos.lanes {
                let mut args = vec![ptr];
                args.extend(operands.iter().map(|&v| extract(b, v, k)));

                let new = b.func_mut().make(inst.op, one, &args);
                let old = b.push(new.with_sub(inst.sub));

                out = if ty.is_scalar() {
                    old
                } else {
                    b.push(Inst::new(Op::Insert, ty, &[out, old]).with_imm(k))
                };
            }

            out
        };

        match pos.active {
            Some(active) => self.b.branch(active, |b| vec![run(b)], |_| vec![zero])[0],
            None => run(&mut self.b),
        }
    }

    /// Reads a part of a tile whose elements are in the same order.
    fn reshape(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Val {
        let src = self.src;
        let from = src.args(v)[0];
        let old = src.ty(from);

        if self.same_parts(src.ty(v), old) {
            let pos = self.view(pos, old);
            return self.eval(from, &pos, memo);
        }

        // Neighbors are neighbors in memory, too.
        if self.homes[from.idx()].buf.is_some() || pos.lanes == 1 {
            let pos = self.view(pos, old);
            return self.far(from, &Pos { part: None, ..pos });
        }

        // They may lie in different rows of the other shape.
        let ty = lanes(old.elem(), pos.lanes);
        let inner = *src.shape(old);

        self.each(ty, |s, k| {
            let k = s.int(k);
            let flat = s.b.binary(Op::Add, pos.flat, k);
            let coords = s.unravel(flat, &inner);

            s.far(from, &Pos::new(old, flat, coords, 1))
        })
    }

    /// Reads a part of a tile whose dimensions are repeated.
    fn broadcast(&mut self, v: Val, pos: &Pos) -> Val {
        let src = self.src;
        let from = src.args(v)[0];
        let inner = *src.shape(src.ty(from));
        let rank = inner.dims().len();
        let skip = src.shape(src.ty(v)).dims().len() - rank;

        let zero = self.int(0);
        let mut coords = [zero; MAX_RANK];

        for (k, &d) in inner.dims().iter().enumerate() {
            if d > 1 {
                coords[k] = pos.coords[k + skip];
            }
        }

        // One element fills all lanes if the last dimension is repeated.
        let count = if inner.dims()[rank - 1] == 1 {
            1
        } else {
            pos.lanes
        };
        let flat = self.ravel(&coords[..rank], &inner.strides());
        let out = self.far(from, &Pos::new(src.ty(from), flat, coords, count));

        if count == pos.lanes {
            out
        } else {
            self.b.splat(out, lanes(src.ty(v).elem(), pos.lanes))
        }
    }

    /// Reads a part of a tile whose dimensions changed places.
    fn permute(&mut self, v: Val, pos: &Pos) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let from = src.args(v)[0];
        let old = src.ty(from);

        let steps = src.shape(old).strides();
        let rank = src.shape(old).dims().len();
        let axis = |k: usize| (inst.imm() >> (4 * k) & 15) as usize;

        let mut coords = pos.coords;

        for k in 0..rank {
            coords[axis(k)] = pos.coords[k];
        }

        let flat = self.ravel(&coords[..rank], &steps);
        let along = axis(rank - 1);

        // Neighbors stay neighbors if the last dimension keeps its place.
        if pos.lanes == 1 || along == rank - 1 {
            return self.far(from, &Pos::new(old, flat, coords, pos.lanes));
        }

        if let Some(buf) = self.homes[from.idx()].buf {
            let index = lanes(Scalar::I32, pos.lanes);
            let at = self.ramp(flat, i64::from(steps[along]), index);

            return self.b.load(lanes(old.elem(), pos.lanes), buf, at);
        }

        // The tile follows from the position, so each lane is computed.
        self.each(lanes(old.elem(), pos.lanes), |s, k| {
            let k = s.int(k);
            let mut coords = coords;
            coords[along] = s.b.binary(Op::Add, coords[along], k);
            let flat = s.ravel(&coords[..rank], &steps);

            s.far(from, &Pos::new(old, flat, coords, 1))
        })
    }

    /// Combines the dimensions of a stored tile that the result lacks.
    ///
    /// Neighbors of the result are neighbors in memory if the last dimension stays. If
    /// it does not, neighbors in memory are combined, for one element of the result.
    fn fold(&mut self, v: Val, pos: &Pos) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let from = src.args(v)[0];
        let op = inst.monoid();
        let elem = inst.ty.elem();

        let shape = *src.shape(src.ty(from));
        let dims = shape.dims();
        let last = dims.len() - 1;
        let folds = |k: usize| inst.imm() >> k & 1 == 1;

        if folds(last) && pos.lanes > 1 {
            let last = src.shape(inst.ty).dims().len() - 1;

            return self.each(lanes(elem, pos.lanes), |s, k| {
                let k = s.int(k);
                let mut one = Pos { lanes: 1, ..*pos };
                one.coords[last] = s.b.binary(Op::Add, one.coords[last], k);

                s.fold(v, &one)
            });
        }

        // The index in the dimensions that stay.
        let (zero, one) = (self.int(0), self.int(1));
        let mut coords = [zero; MAX_RANK];
        let kept = (0..dims.len()).filter(|&k| !folds(k));

        for (k, &c) in kept.zip(&pos.coords) {
            coords[k] = c;
        }

        // A row that does not consist of whole vectors goes element by element.
        let run = self.plan.run(dims[last]);
        let width = match folds(last) {
            true if dims[last].is_multiple_of(run) => run,
            true => 1,
            false => pos.lanes,
        };

        // One loop for each of the others.
        let mut sum = self.b.bits(lanes(elem, width), op.identity(elem));
        let mut open = Vec::with_capacity(dims.len());

        for k in (0..dims.len()).filter(|&k| folds(k)) {
            let hi = self.int(dims[k]);
            let step = if k == last { self.int(width) } else { one };
            let (outer, i, carried) = self.b.open([zero, hi, step], &[sum]);

            coords[k] = i;
            sum = carried[0];
            open.push(outer);
        }

        let flat = self.ravel(&coords[..dims.len()], &shape.strides());
        let x = self.far(from, &Pos::new(src.ty(from), flat, coords, width));
        sum = self.join(inst, sum, x);

        for outer in open.into_iter().rev() {
            sum = self.b.close(outer, &[sum])[0];
        }

        if folds(last) {
            self.across(op, sum)
        } else {
            sum
        }
    }
}

/// Returns one lane of a value.
fn extract(b: &mut Builder, v: Val, k: u32) -> Val {
    let ty = b.ty(v);

    if ty.is_scalar() {
        return v;
    }

    b.push(Inst::new(Op::Extract, Ty::scalar(ty.elem()), &[v]).with_imm(k))
}
