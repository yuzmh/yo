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
    region::INTERLEAVE,
    split::{Part, lanes, last},
    tile::{Tiles, unsupported, when},
};

/// The values of one part that were computed so far.
pub(crate) type Memo = FxHashMap<Val, Val>;

/// A part of a tile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pos {
    /// The row-major number of the first element.
    pub(crate) flat: Val,

    /// The type of a tile with the shape that the index refers to.
    ty: Ty,

    /// The index of the first element in each dimension.
    pub(crate) coords: [Val; MAX_RANK],

    /// How many elements belong to the part.
    pub(crate) lanes: u32,

    /// The dimension along which they are neighbors. It is the last one, unless this is
    /// a part for a user that exchanged dimensions.
    along: usize,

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

impl Tiles<'_> {
    /// Returns the part of a tile of type `ty` that starts at an element and runs along
    /// the last dimension.
    pub(crate) fn pos(&self, ty: Ty, flat: Val, coords: [Val; MAX_RANK], lanes: u32) -> Pos {
        Pos {
            flat,
            ty,
            coords,
            lanes,
            along: last(self.src.shape(ty)),
            part: None,
            active: None,
        }
    }

    /// Returns all parts of a tile.
    pub(crate) fn places(&mut self, ty: Ty) -> Vec<Pos> {
        let shape = *self.src.shape(ty);
        let threads = self.plan.threads;
        let mask = self.plan.mask(shape.len());
        let parts = self.plan.parts(&shape);
        let mut out = Vec::with_capacity(parts.len());

        for (k, part) in parts.into_iter().enumerate() {
            let mut active = None;

            let (flat, lanes) = match (part, mask) {
                (Part::Run(start, len), _) => (self.int(start), len),

                (Part::Copy(..), Some(mask)) => (self.field(mask, k, 0, shape.len().ilog2()), 1),

                (Part::Copy(copy, n), None) => {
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

            let coords = self.coords(flat, Some(k), &shape);

            out.push(Pos {
                part: Some(k),
                active,
                ..self.pos(ty, flat, coords, lanes)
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

    /// Returns the index of the first element of a part in each dimension. If threads have
    /// neighbors, it takes fewer operations than from the number of the element.
    fn coords(&mut self, flat: Val, part: Option<usize>, shape: &Shape) -> [Val; MAX_RANK] {
        let (Some(mask), Some(copy)) = (self.plan.mask(shape.len()), part) else {
            return self.unravel(flat, shape);
        };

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

    /// Returns the same elements as a part of a tile of type `ty`, where they are
    /// neighbors along the dimension `along`.
    fn view(&mut self, pos: &Pos, ty: Ty, along: usize) -> Pos {
        let shape = *self.src.shape(ty);

        let coords = self.coords(pos.flat, pos.part, &shape);

        Pos {
            ty,
            coords,
            along,
            ..*pos
        }
    }

    /// Returns one element of a part, without the others.
    fn lane(&mut self, pos: &Pos, k: u32) -> Pos {
        let shape = *self.src.shape(pos.ty);
        let ahead = self.int(k);
        let step = self.int(k * shape.strides()[pos.along]);

        let mut coords = pos.coords;
        coords[pos.along] = self.offset(coords[pos.along], ahead);
        let flat = self.offset(pos.flat, step);

        self.pos(pos.ty, flat, coords, 1)
    }

    /// Returns by how much the row-major number grows from one element of a part to the
    /// next.
    fn gap(&self, pos: &Pos) -> i64 {
        i64::from(self.src.shape(pos.ty).strides()[pos.along])
    }

    /// Returns the least and the greatest value of a position.
    fn range(&self, v: Val) -> (u32, u32) {
        let f = self.b.func();
        let inst = f.inst(v);
        let args = f.args(v);

        if let Some(bits) = inst.bits() {
            return (bits as u32, bits as u32);
        }

        let both = |f: fn(u32, u32) -> u32| {
            let ((a, b), (c, d)) = (self.range(args[0]), self.range(args[1]));

            (f(a, c), f(b, d))
        };

        match inst.op {
            Op::LocalId => (0, f.threads - 1),
            Op::Add => both(u32::saturating_add),
            Op::Mul => both(u32::saturating_mul),
            Op::UDiv => both(u32::div_euclid),

            Op::URem => {
                let ((a, b), (d, _)) = (self.range(args[0]), self.range(args[1]));

                if a / d == b / d {
                    (a % d, b % d)
                } else {
                    (0, d - 1)
                }
            }

            _ => (0, u32::MAX),
        }
    }

    /// Chooses the element at a position from all elements of a tile.
    fn choose(&mut self, elems: &[Val], at: Val) -> Val {
        let (first, last) = self.range(at);
        let last = (last as usize).min(elems.len() - 1);
        let first = (first as usize).min(last);
        let mut out = elems[last];

        for k in (first..last).rev() {
            let here = self.int(k as u32);
            let here = self.b.binary(Op::Eq, at, here);

            out = self.b.select(here, elems[k], out);
        }

        out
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

        if let Some(elems) = home.elems.clone() {
            return self.choose(&elems, pos.flat);
        }

        if let Some(buf) = home.buf {
            return self.recall(buf, pos, ty);
        }

        debug_assert!(
            home.copies.is_none() || self.lazy.has(v),
            "%{} is not in memory",
            v.0
        );

        // Shapes with the same parts share a region, but not the index.
        let indexed = matches!(inst.op, Op::Broadcast | Op::Permute | Op::Reduce);

        let pos = if indexed && inst.ty.shape() != pos.ty.shape() {
            self.view(pos, inst.ty, last(src.shape(inst.ty)))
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
                self.ramp(first, self.gap(&pos), ty)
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

    /// Reads a part of a tile from the memory that has all of it.
    fn recall(&mut self, buf: Val, pos: &Pos, ty: Ty) -> Val {
        let step = self.gap(pos);

        let at = if pos.lanes == 1 || step == 1 {
            pos.flat
        } else {
            self.ramp(pos.flat, step, lanes(Scalar::I32, pos.lanes))
        };

        self.b.load(ty, buf, at)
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

    /// Returns a part whose elements are computed one by one. Each goes into the vector at
    /// once, as `norm` in the benchmarks is slower if all of them wait for the last one.
    fn each(
        &mut self,
        elem: Scalar,
        pos: &Pos,
        mut eval: impl FnMut(&mut Self, &Pos) -> Val,
    ) -> Val {
        let ty = lanes(elem, pos.lanes);
        let mut out = self.b.bits(ty, 0);

        for k in 0..pos.lanes {
            let one = self.lane(pos, k);
            let one = eval(self, &one);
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

        // Another shape with the same parts has the same rows.
        let along = if pos.along == last(src.shape(pos.ty)) {
            last(src.shape(src.ty(v)))
        } else {
            pos.along
        };

        let first = Pos {
            lanes: 1,
            part: None,
            ..*pos
        };

        match strides(src, v)[along] {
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

        let lane = |b: &mut Builder, k: u32| {
            let mut args = vec![ptr];
            args.extend(operands.iter().map(|&v| b.lane(v, k)));

            let new = b.func_mut().make(inst.op, one, &args);
            b.push(new.with_sub(inst.sub))
        };

        let zero = self.b.bits(ty, 0);

        // Nobody asks for the old elements.
        if self.users[v.idx()].is_empty() {
            self.guard(pos, |b| {
                for k in 0..pos.lanes {
                    lane(b, k);
                }
            });

            return zero;
        }

        let run = |b: &mut Builder| {
            let old: Vec<Val> = (0..pos.lanes).map(|k| lane(b, k)).collect();

            if ty.is_scalar() {
                old[0]
            } else {
                b.vector(&old)
            }
        };

        match pos.active {
            Some(active) => self.b.branch(active, |b| vec![run(b)], |_| vec![zero])[0],
            None => run(&mut self.b),
        }
    }

    /// Returns a part of a tile whose elements are in the same order.
    fn reshape(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Val {
        let src = self.src;
        let from = src.args(v)[0];
        let old = src.ty(from);
        let ends = last(src.shape(pos.ty));

        if self.same_parts(src.ty(v), old) && pos.along == ends {
            let pos = self.view(pos, old, last(src.shape(old)));
            return self.eval(from, &pos, memo);
        }

        // Neighbors are neighbors in memory, too.
        let near = self.homes[from.idx()].buf.is_some() && pos.along == ends;

        let along = if pos.lanes == 1 || near {
            Some(last(src.shape(old)))
        } else {
            self.plan.turn(src.shape(pos.ty), pos.along, src.shape(old))
        };

        if let Some(along) = along {
            let pos = self.view(pos, old, along);
            return self.far(from, &Pos { part: None, ..pos });
        }

        // They may lie in different rows of the other shape.
        self.each(old.elem(), pos, |s, one| {
            let one = s.view(one, old, last(s.src.shape(old)));

            s.far(from, &one)
        })
    }

    /// Returns a part of a tile whose dimensions are repeated.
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

        let flat = self.ravel(&coords[..rank], &inner.strides());
        let one = self.pos(src.ty(from), flat, coords, 1);

        // One element fills all lanes if their dimension is repeated.
        match pos.along.checked_sub(skip) {
            Some(along) if inner.dims()[along] > 1 => {
                let pos = Pos {
                    lanes: pos.lanes,
                    along,
                    ..one
                };

                self.far(from, &pos)
            }

            _ => {
                let out = self.far(from, &one);
                self.b.splat(out, lanes(src.ty(v).elem(), pos.lanes))
            }
        }
    }

    /// Returns a part of a tile whose dimensions changed places.
    fn permute(&mut self, v: Val, pos: &Pos) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let from = src.args(v)[0];
        let old = *src.shape(src.ty(from));

        let rank = old.dims().len();
        let axis = |k: usize| (inst.imm() >> (4 * k) & 15) as usize;
        let mut coords = pos.coords;

        for k in 0..rank {
            coords[axis(k)] = pos.coords[k];
        }

        let flat = self.ravel(&coords[..rank], &old.strides());

        let pos = Pos {
            along: axis(pos.along),
            ..self.pos(src.ty(from), flat, coords, pos.lanes)
        };

        self.far(from, &pos)
    }

    /// Returns whether vectors along a dimension of a tile are neighbors in memory
    /// wherever they come from.
    fn is_smooth(&self, v: Val, along: usize) -> bool {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);
        let shape = src.shape(inst.ty);

        if !self.lazy.has(v) {
            return inst.op == Op::Const || along == last(shape);
        }

        match inst.op {
            Op::Splat | Op::Iota => true,
            Op::Load | Op::LoadMask => matches!(strides(src, args[1])[along], Some(0 | 1)),
            Op::Permute => self.is_smooth(args[0], (inst.imm() >> (4 * along) & 15) as usize),

            Op::Broadcast => {
                let inner = src.shape(src.ty(args[0])).dims();
                let skip = shape.dims().len() - inner.len();

                along < skip || inner[along - skip] == 1 || self.is_smooth(args[0], along - skip)
            }

            Op::Reshape => {
                let along = self.plan.turn(shape, along, src.shape(src.ty(args[0])));

                along.is_some_and(|k| self.is_smooth(args[0], k))
            }

            _ => args.iter().all(|&a| self.is_smooth(a, along)),
        }
    }

    /// Combines the dimensions of a tile that the result lacks.
    ///
    /// Neighbors of the result are neighbors in memory if the last dimension stays, and
    /// sometimes if another one does. Else neighbors in memory are combined, for one
    /// element of the result.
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

        // The dimension of the operand along which the lanes of the result lie.
        let along = (0..=last).rev().find(|&k| !folds(k)).unwrap_or(last);

        if pos.lanes > 1 && !self.is_smooth(from, along) {
            return self.each(elem, pos, |s, one| s.fold(v, one));
        }

        // The index in the dimensions that stay.
        let (zero, one) = (self.int(0), self.int(1));
        let mut coords = [zero; MAX_RANK];
        let kept = (0..dims.len()).filter(|&k| !folds(k));

        for (k, &c) in kept.zip(&pos.coords) {
            coords[k] = c;
        }

        // For one element, a row that consists of whole vectors is combined by them.
        let run = self.plan.run(dims[last]);
        let wide = pos.lanes == 1 && folds(last) && dims[last].is_multiple_of(run);
        let (width, along) = if wide {
            (run, last)
        } else {
            (pos.lanes, along)
        };

        // Whole vectors of a row go to several sums in turn.
        let count = if wide && width > 1 {
            1 << (dims[last] / width)
                .trailing_zeros()
                .min(INTERLEAVE.ilog2())
        } else {
            1
        };

        // One loop for each of the others.
        let none = self.b.bits(lanes(elem, width), op.identity(elem));
        let mut sums = vec![none; count as usize];
        let mut open = Vec::with_capacity(dims.len());

        for k in (0..dims.len()).filter(|&k| folds(k)) {
            let hi = self.int(dims[k]);
            let step = if wide && k == last {
                self.int(width * count)
            } else {
                one
            };
            let (outer, i, carried) = self.b.open([zero, hi, step], &sums);

            coords[k] = i;
            sums = carried;
            open.push(outer);
        }

        let first = coords[last];

        for (k, sum) in sums.iter_mut().enumerate() {
            if k > 0 {
                let ahead = self.int(k as u32 * width);
                coords[last] = self
                    .b
                    .elem(Op::Add, &[first, ahead], Flags::NSW | Flags::NUW);
            }

            let flat = self.ravel(&coords[..dims.len()], &shape.strides());
            let part = Pos {
                along,
                ..self.pos(src.ty(from), flat, coords, width)
            };

            let x = self.far(from, &part);
            *sum = self.join(inst, *sum, x);
        }

        for outer in open.into_iter().rev() {
            sums = self.b.close(outer, &sums);
        }

        let sum = self.total(inst, &sums);

        if wide { self.across(inst, sum) } else { sum }
    }
}
