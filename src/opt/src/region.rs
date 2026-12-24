//! Code for the parts of a region.

use rustc_hash::FxHashMap;
use yo_ana::strides;
use yo_device::Result;
use yo_yl::{Flags, Inst, MAX_RANK, Op, Shape, Space, Ty, Val};

use crate::{
    split::{Part, lanes},
    tile::{Home, Region, Tiles, unsupported},
};

/// The values of one part that were computed so far.
pub(crate) type Memo = FxHashMap<Val, Val>;

/// A place in a tile.
#[derive(Clone, Debug)]
pub(crate) struct Pos {
    /// The row-major number of the first element.
    flat: Val,
    /// The number of the shape that the index refers to.
    shape: u16,
    /// Its index in each dimension.
    coords: [Val; MAX_RANK],
    /// Neighbors along the last dimension that belong to the part.
    lanes: u32,
    /// The number of the part, if it is known while compiling.
    part: Option<usize>,
    /// Whether this thread has the element for itself. Others repeat it.
    active: Option<Val>,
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

/// The running results of a reduction in a loop.
struct Sum {
    v: Val,
    op: Op,
    /// Several vectors, so that one need not wait for the last.
    wide: Vec<Val>,
    /// What does not fill a vector.
    rest: Val,
}

/// Vectors that a loop with a reduction handles in each iteration.
const INTERLEAVE: u32 = 4;

impl Tiles<'_> {
    /// Returns the index of an element in each dimension.
    fn unravel(&mut self, flat: Val, shape: &Shape) -> [Val; MAX_RANK] {
        let mut out = [flat; MAX_RANK];
        let steps = shape.strides();
        let dims = shape.dims();
        for (k, &d) in dims.iter().enumerate() {
            let mut v = flat;
            if steps[k] > 1 {
                let s = self.int(steps[k]);
                v = self.b.binary(Op::UDiv, v, s);
            }
            if k > 0 {
                let d = self.int(d);
                v = self.b.binary(Op::URem, v, d);
            }
            out[k] = v;
        }

        out
    }

    /// Returns the row-major number of an element.
    fn ravel(&mut self, coords: &[Val], steps: &[u32]) -> Val {
        let mut out = self.int(0);
        for (&c, &s) in coords.iter().zip(steps) {
            let s = self.int(s);
            let flags = Flags::NSW | Flags::NUW;
            let v = self.b.elem(Op::Mul, &[c, s], flags);
            out = self.b.elem(Op::Add, &[out, v], flags);
        }

        out
    }

    /// Returns the places of all parts of a shape.
    pub(crate) fn parts_of(&mut self, ty: Ty) -> Vec<Pos> {
        let shape = *self.src.shape(ty);
        let parts = self.plan.parts(&shape);
        (parts.into_iter().enumerate())
            .map(|(k, part)| {
                let (flat, lanes, active) = match part {
                    Part::Run(start, len) => (self.int(start), len, None),
                    Part::Copy(copy, n) => {
                        let lid = self.lane_id();
                        let base = self.int(copy * self.plan.threads);
                        let flags = Flags::NSW | Flags::NUW;
                        let flat = self.b.elem(Op::Add, &[lid, base], flags);
                        if n >= (copy + 1) * self.plan.threads {
                            (flat, 1, None)
                        } else {
                            // Threads without an element repeat one.
                            let n = self.int(n);
                            let active = self.b.binary(Op::Ult, flat, n);
                            (self.b.binary(Op::URem, flat, n), 1, Some(active))
                        }
                    }
                };
                Pos {
                    flat,
                    shape: ty.shape(),
                    coords: self.unravel(flat, &shape),
                    lanes,
                    part: Some(k),
                    active,
                }
            })
            .collect()
    }

    /// Writes one part of a tile to its memory.
    pub(crate) fn put(&mut self, buf: Val, pos: &Pos, v: Val) {
        self.guarded(pos, |b| b.store(buf, pos.flat, v));
    }

    /// Runs code only in the thread that has the element for itself.
    fn guarded(&mut self, pos: &Pos, f: impl FnOnce(&mut yo_yl::Builder)) {
        match pos.active {
            None => f(&mut self.b),
            Some(active) => {
                self.b.branch(
                    active,
                    |b| {
                        f(b);
                        vec![]
                    },
                    |_| vec![],
                );
            }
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
        if let Some(home) = self.homes.get(&v).cloned() {
            if let (Some(copies), Some(part)) = (&home.copies, pos.part) {
                return copies[part];
            }
            let buf = home.buf.expect("a value that is not computed is stored");
            return self.b.load(ty, buf, pos.flat);
        }

        // Shapes with the same parts share a region, but not the index.
        let far = matches!(inst.op, Op::Broadcast | Op::Permute | Op::Reduce);
        let place;
        let pos = if far && inst.ty.shape() != pos.shape {
            place = Pos {
                shape: inst.ty.shape(),
                coords: self.unravel(pos.flat, src.shape(inst.ty)),
                ..pos.clone()
            };
            &place
        } else {
            pos
        };

        let args = src.args(v);
        let out = match inst.op {
            Op::Splat => {
                let x = self.one(args[0]);
                self.b.splat(x, ty)
            }
            Op::Iota => {
                let base = self.resize(pos.flat, ty);
                self.ramp(base, 1, ty)
            }
            Op::Load | Op::LoadMask => self.load(v, pos, memo),
            Op::Broadcast => self.broadcast(v, pos),
            Op::Permute => self.permute(v, pos),
            Op::Reduce => self.fold_far(v, pos),
            Op::Reshape => self.reshape(v, pos, memo),
            _ => {
                let args: Vec<Val> = args.iter().map(|&a| self.eval(a, pos, memo)).collect();
                self.b.push(
                    Inst::new(inst.op, ty, &args)
                        .with_flags(inst.flags)
                        .with_sub(inst.sub),
                )
            }
        };
        memo.insert(v, out);

        out
    }

    /// Converts a position to the element type of `ty`.
    fn resize(&mut self, flat: Val, ty: Ty) -> Val {
        self.b.resize(flat, false, ty.elem())
    }

    /// Returns `base`, `base + step`, and so on.
    fn ramp(&mut self, base: Val, step: i64, ty: Ty) -> Val {
        if ty.is_scalar() {
            return base;
        }
        let base = self.b.splat(base, ty);
        if step == 0 {
            return base;
        }
        let mut lane = self.b.iota(ty);
        if step != 1 {
            let step = self.b.int(ty, step);
            lane = self.b.binary(Op::Mul, lane, step);
        }

        self.b.binary(Op::Add, base, lane)
    }

    /// Returns how a part of an index addresses memory.
    fn index(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Index {
        if pos.lanes == 1 {
            return Index::Near(self.eval(v, pos, memo));
        }
        let src = self.src;
        let last = src.shape(src.ty(v)).dims().len() - 1;
        let step = strides(src, v).map(|s| s[last]);
        match step {
            Some(1) => Index::Near(self.first(v, pos)),
            Some(0) => Index::Same(self.first(v, pos)),
            _ => Index::Far(self.eval(v, pos, memo)),
        }
    }

    /// Returns the first element of a part.
    fn first(&mut self, v: Val, pos: &Pos) -> Val {
        let pos = Pos {
            lanes: 1,
            part: None,
            ..pos.clone()
        };

        self.eval(v, &pos, &mut Memo::default())
    }

    fn load(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);
        let ptr = self.one(args[0]);
        let ty = lanes(inst.ty.elem(), pos.lanes);
        let index = self.index(args[1], pos, memo);
        let mask = args.get(2).map(|&m| self.eval(m, pos, memo));

        let new = match (index, mask) {
            (Index::Same(at), None) => {
                let one = Inst::new(Op::Load, Ty::scalar(ty.elem()), &[ptr, at]);
                let one = self.b.push(one.with_flags(inst.flags));
                return self.b.splat(one, ty);
            }
            (Index::Near(at) | Index::Far(at), None) => Inst::new(Op::Load, ty, &[ptr, at]),
            (Index::Near(at) | Index::Far(at), Some(m)) => {
                Inst::new(Op::LoadMask, ty, &[ptr, at, m])
            }
            (Index::Same(at), Some(m)) => {
                let at = self.b.splat(at, ty);
                Inst::new(Op::LoadMask, ty, &[ptr, at, m])
            }
        };

        self.b.push(new.with_flags(inst.flags))
    }

    fn store(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Result<()> {
        let src = self.src;
        let args = src.args(v);
        let ptr = self.one(args[0]);
        let data = self.eval(args[2], pos, memo);
        let mask = args.get(3).map(|&m| self.eval(m, pos, memo));
        let at = match self.index(args[1], pos, memo) {
            Index::Near(at) | Index::Far(at) => at,
            Index::Same(_) => {
                return Err(unsupported("several elements go to the same place"));
            }
        };
        self.guarded(pos, |b| match mask {
            Some(mask) => b.store_mask(ptr, at, data, mask),
            None => b.store(ptr, at, data),
        });

        Ok(())
    }

    /// Applies an atomic operation of a tile, one lane after another.
    fn atomic(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);
        let ptr = self.one(args[0]);
        let vals: Vec<Val> = args[1..].iter().map(|&a| self.eval(a, pos, memo)).collect();
        let elem = inst.ty.elem();
        let ty = lanes(elem, pos.lanes);
        let zero = self.b.bits(ty, 0);
        let run = |b: &mut yo_yl::Builder| {
            let mut out = zero;
            for k in 0..pos.lanes {
                let mut one = vec![ptr];
                for &v in &vals {
                    one.push(extract(b, v, k));
                }
                let new = b.func_mut().make(inst.op, Ty::scalar(elem), &one);
                let old = b.push(new.with_sub(inst.sub));
                out = if pos.lanes == 1 {
                    old
                } else {
                    b.push(Inst::new(Op::Insert, ty, &[out, old]).with_imm(k))
                };
            }
            out
        };

        match pos.active {
            None => run(&mut self.b),
            Some(active) => self.b.branch(active, |b| vec![run(b)], |_| vec![zero])[0],
        }
    }

    /// Reads a part of a tile whose elements are in the same order.
    fn reshape(&mut self, v: Val, pos: &Pos, memo: &mut Memo) -> Val {
        let src = self.src;
        let from = src.args(v)[0];
        let inner = *src.shape(src.ty(from));
        let same = self.same_parts(src.ty(v), src.ty(from));
        let stored = self.homes.get(&from).is_some_and(|h| h.buf.is_some());
        if same || stored || pos.lanes == 1 {
            let place = Pos {
                shape: src.ty(from).shape(),
                coords: self.unravel(pos.flat, &inner),
                part: pos.part.filter(|_| same),
                ..pos.clone()
            };
            return if same {
                self.eval(from, &place, memo)
            } else {
                self.eval_far(from, &place)
            };
        }

        // Neighbors may lie in different rows of the other shape.
        let ty = lanes(src.ty(v).elem(), pos.lanes);
        let mut out = self.b.bits(ty, 0);
        for k in 0..pos.lanes {
            let k_val = self.int(k);
            let flat = self.b.binary(Op::Add, pos.flat, k_val);
            let place = Pos {
                flat,
                shape: src.ty(from).shape(),
                coords: self.unravel(flat, &inner),
                lanes: 1,
                part: None,
                active: None,
            };
            let one = self.eval_far(from, &place);
            let new = Inst::new(Op::Insert, ty, &[out, one]).with_imm(k);
            out = self.b.push(new);
        }

        out
    }

    /// Reads a part of a tile whose dimensions are repeated.
    fn broadcast(&mut self, v: Val, pos: &Pos) -> Val {
        let src = self.src;
        let from = src.args(v)[0];
        let (to, inner) = (*src.shape(src.ty(v)), *src.shape(src.ty(from)));
        let skip = to.dims().len() - inner.dims().len();
        let zero = self.int(0);
        let mut coords = [zero; MAX_RANK];
        for (k, &d) in inner.dims().iter().enumerate() {
            coords[k] = if d == 1 { zero } else { pos.coords[k + skip] };
        }
        let row = *inner.dims().last().expect("a tile has dimensions");
        let same = Pos {
            flat: self.ravel(&coords[..inner.dims().len()], &inner.strides()),
            shape: src.ty(from).shape(),
            coords,
            lanes: if row == 1 { 1 } else { pos.lanes },
            part: None,
            active: None,
        };
        let out = self.eval_far(from, &same);

        if same.lanes == pos.lanes {
            out
        } else {
            let ty = lanes(src.ty(v).elem(), pos.lanes);
            self.b.splat(out, ty)
        }
    }

    /// Reads a place of a tile that may belong to another part.
    fn eval_far(&mut self, v: Val, pos: &Pos) -> Val {
        self.eval(v, pos, &mut Memo::default())
    }

    /// Reads a part of a tile whose dimensions changed places.
    fn permute(&mut self, v: Val, pos: &Pos) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let from = src.args(v)[0];
        let inner = *src.shape(src.ty(from));
        let rank = inner.dims().len();
        let axis = |k: usize| (inst.imm() >> (4 * k) & 15) as usize;
        let mut coords = pos.coords;
        for k in 0..rank {
            coords[axis(k)] = pos.coords[k];
        }
        let step = inner.strides()[axis(rank - 1)];
        let flat = self.ravel(&coords[..rank], &inner.strides());
        let ty = lanes(inst.ty.elem(), pos.lanes);
        let place = |lanes: u32, flat: Val, coords: [Val; MAX_RANK]| Pos {
            flat,
            shape: src.ty(from).shape(),
            coords,
            lanes,
            part: None,
            active: None,
        };
        if pos.lanes == 1 || axis(rank - 1) == rank - 1 {
            return self.eval_far(from, &place(pos.lanes, flat, coords));
        }
        if let Some(buf) = self.homes.get(&from).and_then(|h| h.buf) {
            let index = lanes(yo_yl::Scalar::I32, pos.lanes);
            let at = self.ramp(flat, i64::from(step), index);
            return self.b.load(ty, buf, at);
        }

        // The tile follows from the position, so each lane is computed.
        let mut out = self.b.bits(ty, 0);
        for k in 0..pos.lanes {
            let mut coords = coords;
            let k_val = self.int(k);
            let at = axis(rank - 1);
            coords[at] = self.b.binary(Op::Add, coords[at], k_val);
            let flat = self.ravel(&coords[..rank], &inner.strides());
            let one = self.eval_far(from, &place(1, flat, coords));
            out = self
                .b
                .push(Inst::new(Op::Insert, ty, &[out, one]).with_imm(k));
        }

        out
    }

    /// Combines the dimensions of a stored tile that a smaller tile lacks.
    fn fold_far(&mut self, v: Val, pos: &Pos) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let from = src.args(v)[0];
        let shape = *src.shape(src.ty(from));
        let dims = shape.dims();
        let axes: Vec<usize> = (0..dims.len())
            .filter(|k| inst.imm() >> k & 1 == 1)
            .collect();
        let zero = self.int(0);
        let one = self.int(1);
        let mut coords = [zero; MAX_RANK];
        let kept = (0..dims.len()).filter(|k| !axes.contains(k));
        for (n, k) in kept.enumerate() {
            coords[k] = pos.coords[n];
        }

        // Neighbors of the result are neighbors in memory if the last dimension
        // stays. If it does not, neighbors in memory are combined.
        let elem = inst.ty.elem();
        let op = inst.monoid();
        let row_axis = dims.len() - 1;
        let along = axes.contains(&row_axis);
        let wide = if along {
            self.plan.run(dims[row_axis])
        } else {
            pos.lanes
        };
        if along && pos.lanes > 1 {
            let ty = lanes(elem, pos.lanes);
            let mut out = self.b.bits(ty, 0);
            for k in 0..pos.lanes {
                let mut coords = pos.coords;
                let at = src.shape(inst.ty).dims().len() - 1;
                let k_val = self.int(k);
                coords[at] = self.b.binary(Op::Add, coords[at], k_val);
                let single = Pos {
                    coords,
                    lanes: 1,
                    ..pos.clone()
                };
                let one = self.fold_far(v, &single);
                let new = Inst::new(Op::Insert, ty, &[out, one]).with_imm(k);
                out = self.b.push(new);
            }
            return out;
        }

        let ty = lanes(elem, wide);
        let whole = along && dims[row_axis].is_multiple_of(wide);
        let wide = if along && !whole { 1 } else { wide };
        let ty = if along && !whole { lanes(elem, 1) } else { ty };
        let mut acc = self.b.bits(ty, op.identity(elem));
        let mut open = Vec::new();
        for &k in &axes {
            let hi = self.int(dims[k]);
            let step = if k == row_axis { self.int(wide) } else { one };
            let (o, i, c) = self.b.open([zero, hi, step], &[acc]);
            coords[k] = i;
            acc = c[0];
            open.push(o);
        }
        let place = Pos {
            flat: self.ravel(&coords[..dims.len()], &shape.strides()),
            shape: src.ty(from).shape(),
            coords,
            lanes: wide,
            part: None,
            active: None,
        };
        let x = self.eval_far(from, &place);
        acc = self.b.elem(op, &[acc, x], inst.flags_of(op));
        for o in open.into_iter().rev() {
            acc = self.b.close(o, &[acc])[0];
        }

        if along { self.across(op, acc) } else { acc }
    }

    /// Combines the lanes of a vector.
    fn across(&mut self, op: Op, v: Val) -> Val {
        if self.b.ty(v).is_scalar() {
            v
        } else {
            self.b.reduce(op, v, 1)
        }
    }

    /// Ends the region, and emits code for it.
    pub(crate) fn flush(&mut self) -> Result<()> {
        let Some(region) = self.region.take() else {
            return Ok(());
        };
        // Tiles that this region reads from memory have to be there.
        let src = self.src;
        let far = (region.items.iter()).any(|&v| src.args(v).iter().any(|&a| self.is_far(v, a)));
        if far && self.dirty {
            self.barrier();
        }
        let shape = *src.shape(region.ty);

        if self.plan.is_straight(&shape) {
            self.straight(&region)
        } else {
            self.looped(&region, &shape)
        }
    }

    /// Returns whether something outside of the region uses a tile.
    fn escapes(&self, region: &Region, v: Val) -> bool {
        self.src.ty(v).is_tile()
            && self.users[v.idx()]
                .iter()
                .any(|u| !region.items.contains(u))
    }

    /// Emits what one part of the region does. Returns the part of each item.
    fn part(&mut self, region: &Region, pos: &Pos, memo: &mut Memo) -> Result<()> {
        let src = self.src;
        for &v in &region.items {
            match src.inst(v).op {
                Op::Store | Op::StoreMask => self.store(v, pos, memo)?,
                Op::Atomic | Op::Cas => {
                    let out = self.atomic(v, pos, memo);
                    memo.insert(v, out);
                }
                Op::Reduce if src.ty(v).is_scalar() => {
                    let x = self.eval(src.args(v)[0], pos, memo);
                    memo.insert(v, x);
                }
                _ => {
                    self.eval(v, pos, memo);
                }
            }
        }

        Ok(())
    }

    fn straight(&mut self, region: &Region) -> Result<()> {
        let src = self.src;
        let places = self.parts_of(region.ty);
        let mut memos = Vec::with_capacity(places.len());
        for pos in &places {
            let mut memo = Memo::default();
            self.part(region, pos, &mut memo)?;
            memos.push(memo);
        }

        for &v in &region.items {
            let inst = src.inst(v);
            if inst.op == Op::Reduce && inst.ty.is_scalar() {
                let parts: Vec<Val> = memos.iter().map(|m| m[&v]).collect();
                self.map[v.idx()] = self.combine(inst, &places, &parts);
                continue;
            }
            if !self.escapes(region, v) {
                continue;
            }
            let home = Home {
                copies: Some(memos.iter().map(|m| m[&v]).collect()),
                buf: None,
            };
            self.homes.insert(v, home);
            self.buffer_if_far(v);
        }
        let writes = |v: &Val| src.inst(*v).op.has(yo_yl::Class::WRITE);
        self.dirty |= region.items.iter().any(writes);

        Ok(())
    }

    /// Combines the parts of a tile into one number.
    fn combine(&mut self, inst: &Inst, places: &[Pos], parts: &[Val]) -> Val {
        let op = inst.monoid();
        let elem = inst.ty.elem();
        let mut acc: Option<Val> = None;
        let mut rest: Option<Val> = None;
        for (pos, &part) in places.iter().zip(parts) {
            let part = match pos.active {
                // A repeated element does not count.
                Some(active) => {
                    let none = self.b.bits(Ty::scalar(elem), op.identity(elem));
                    self.b.select(active, part, none)
                }
                None => part,
            };
            let full = pos.lanes == places[0].lanes;
            let slot = if full { &mut acc } else { &mut rest };
            let part = if full {
                part
            } else if self.b.ty(part).is_scalar() {
                part
            } else {
                self.b.reduce(op, part, 1)
            };
            *slot = Some(match *slot {
                Some(acc) => self.b.elem(op, &[acc, part], inst.flags_of(op)),
                None => part,
            });
        }
        let acc = acc.expect("a tile has parts");
        let mut out = self.across(op, acc);
        if let Some(rest) = rest {
            out = self.b.elem(op, &[out, rest], inst.flags_of(op));
        }

        self.over_threads(op, out)
    }

    /// Combines the numbers of all threads of a group.
    fn over_threads(&mut self, op: Op, v: Val) -> Val {
        let threads = self.plan.threads;
        if threads == 1 {
            return v;
        }
        let ty = self.b.ty(v);
        let mut out = self
            .b
            .push(Inst::new(Op::SubReduce, ty, &[v]).with_sub(op as u8));
        let groups = threads / self.plan.subgroup;
        if groups > 1 {
            let slots = self.alloc(Space::Shared, ty.elem(), groups);
            let lid = self.lane_id();
            let size = self.int(self.plan.subgroup);
            let zero = self.int(0);
            let lane = self.b.binary(Op::URem, lid, size);
            let first = self.b.binary(Op::Eq, lane, zero);
            let id = self.b.binary(Op::UDiv, lid, size);
            self.b.branch(
                first,
                |b| {
                    b.store(slots, id, out);
                    vec![]
                },
                |_| vec![],
            );
            self.barrier();
            out = self.b.load(ty, slots, zero);
            for k in 1..groups {
                let k = self.int(k);
                let next = self.b.load(ty, slots, k);
                out = self.b.binary(op, out, next);
            }
            // The slots may be written again.
            self.dirty = true;
        }

        out
    }

    /// Emits a nest of loops over the shape.
    fn looped(&mut self, region: &Region, shape: &Shape) -> Result<()> {
        if self.plan.threads > 1 {
            return Err(unsupported(format!(
                "a tile of {} elements is too large for a group",
                shape.len()
            )));
        }
        let src = self.src;
        let mut stored = Vec::new();
        for &v in &region.items {
            if self.escapes(region, v) {
                let ty = src.ty(v);
                stored.push((v, self.alloc(Space::Private, ty.elem(), src.count(ty))));
            }
        }

        let row = *shape.dims().last().expect("a tile has dimensions");
        let width = self.plan.lanes;
        let mut sums: Vec<Sum> = Vec::new();
        for &v in &region.items {
            let inst = src.inst(v);
            if inst.op != Op::Reduce || !inst.ty.is_scalar() {
                continue;
            }
            let op = inst.monoid();
            let elem = inst.ty.elem();
            let none = op.identity(elem);
            let count = (row / width).clamp(1, INTERLEAVE);
            sums.push(Sum {
                v,
                op,
                wide: vec![self.b.bits(lanes(elem, width), none); count as usize],
                rest: self.b.bits(Ty::scalar(elem), none),
            });
        }
        let unroll = if sums.is_empty() {
            1
        } else {
            (row / width).clamp(1, INTERLEAVE)
        };

        let zero = self.int(0);
        let one = self.int(1);
        let mut coords = [zero; MAX_RANK];
        let mut open = Vec::new();
        for (k, &d) in shape.dims().iter().enumerate().take(shape.dims().len() - 1) {
            let hi = self.int(d);
            let (o, i, c) = self.b.open([zero, hi, one], &flat_sums(&sums));
            coords[k] = i;
            set_sums(&mut sums, &c);
            open.push(o);
        }

        let last = shape.dims().len() - 1;
        let step = width * unroll;
        let whole = row / step * step;
        if whole > 0 {
            let bounds = [zero, self.int(whole), self.int(step)];
            let (o, i, c) = self.b.open(bounds, &flat_sums(&sums));
            set_sums(&mut sums, &c);
            for u in 0..unroll {
                let offset = self.int(u * width);
                let flags = Flags::NSW | Flags::NUW;
                coords[last] = self.b.elem(Op::Add, &[i, offset], flags);
                self.step(region, shape, coords, width, u as usize, &mut sums, &stored)?;
            }
            let c = self.b.close(o, &flat_sums(&sums));
            set_sums(&mut sums, &c);
        }
        let mut at = whole;
        while at < row {
            let len = self.plan.run(row - at);
            coords[last] = self.int(at);
            self.step(region, shape, coords, len, 0, &mut sums, &stored)?;
            at += len;
        }
        for o in open.into_iter().rev() {
            let c = self.b.close(o, &flat_sums(&sums));
            set_sums(&mut sums, &c);
        }

        for sum in sums {
            let flags = src.inst(sum.v).flags_of(sum.op);
            let mut acc = sum.wide[0];
            for &w in &sum.wide[1..] {
                acc = self.b.elem(sum.op, &[acc, w], flags);
            }
            let acc = self.across(sum.op, acc);
            self.map[sum.v.idx()] = self.b.elem(sum.op, &[acc, sum.rest], flags);
        }
        for (v, buf) in stored {
            let home = Home {
                copies: None,
                buf: Some(buf),
            };
            self.homes.insert(v, home);
        }

        Ok(())
    }

    /// Emits one part inside of a loop.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        region: &Region,
        shape: &Shape,
        coords: [Val; MAX_RANK],
        len: u32,
        slot: usize,
        sums: &mut [Sum],
        stored: &[(Val, Val)],
    ) -> Result<()> {
        let pos = Pos {
            flat: self.ravel(&coords[..shape.dims().len()], &shape.strides()),
            shape: region.ty.shape(),
            coords,
            lanes: len,
            part: None,
            active: None,
        };
        let mut memo = Memo::default();
        self.part(region, &pos, &mut memo)?;
        for &(v, buf) in stored {
            self.b.store(buf, pos.flat, memo[&v]);
        }
        for sum in sums {
            let x = memo[&sum.v];
            let flags = self.src.inst(sum.v).flags_of(sum.op);
            if len == self.plan.lanes {
                sum.wide[slot] = self.b.elem(sum.op, &[sum.wide[slot], x], flags);
            } else {
                let x = self.across(sum.op, x);
                sum.rest = self.b.elem(sum.op, &[sum.rest, x], flags);
            }
        }

        Ok(())
    }

    /// Combines each element with those before it in its row.
    pub(crate) fn scan(&mut self, v: Val) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);
        let from = src.args(v)[0];
        let ty = inst.ty;
        let shape = *src.shape(ty);
        let (n, op) = (shape.len(), inst.monoid());
        let row = *shape.dims().last().expect("a tile has dimensions");
        let one_ty = Ty::scalar(ty.elem());
        let buf = self.alloc(Space::Shared, ty.elem(), n);
        if self.dirty {
            self.barrier();
        }

        if self.plan.threads == 1 {
            let [zero, one] = [0, 1].map(|k| self.int(k));
            let (hi, step) = (self.int(n), self.int(row));
            let (rows, start, _) = self.b.open([zero, hi, step], &[]);
            let end = self.b.binary(Op::Add, start, step);
            let none = self.b.bits(one_ty, op.identity(ty.elem()));
            let (cols, i, c) = self.b.open([start, end, one], &[none]);
            let pos = Pos {
                flat: i,
                shape: ty.shape(),
                coords: self.unravel(i, &shape),
                lanes: 1,
                part: None,
                active: None,
            };
            let x = if let Some(home) = self.homes.get(&from).cloned() {
                match home.buf {
                    Some(buf) => self.b.load(one_ty, buf, i),
                    None => return Err(unsupported("a scan of a tile without memory")),
                }
            } else {
                self.eval_far(from, &pos)
            };
            let acc = self.b.elem(op, &[c[0], x], inst.flags_of(op));
            self.b.store(buf, i, acc);
            self.b.close(cols, &[acc]);
            self.b.close(rows, &[]);
        } else {
            // Each step doubles how many elements a place covers.
            let places = self.parts_of(ty);
            let mut vals = self.copies(from);
            let mut reach = 1;
            while reach < row {
                for (pos, &x) in places.iter().zip(&vals) {
                    self.put(buf, pos, x);
                }
                self.barrier();
                let far = self.int(reach);
                let last = shape.dims().len() - 1;
                for (pos, x) in places.iter().zip(&mut vals) {
                    let has = self.b.binary(Op::Ule, far, pos.coords[last]);
                    let at = self.b.binary(Op::Sub, pos.flat, far);
                    let load = Inst::new(Op::LoadMask, one_ty, &[buf, at, has]);
                    let before = self.b.push(load);
                    let sum = self.b.elem(op, &[before, *x], inst.flags_of(op));
                    *x = self.b.select(has, sum, *x);
                }
                self.barrier();
                reach *= 2;
            }
            let home = Home {
                copies: Some(vals),
                buf: None,
            };
            self.homes.insert(v, home);
            self.buffer_if_far(v);
            return Ok(());
        }
        let home = Home {
            copies: None,
            buf: Some(buf),
        };
        self.homes.insert(v, home);

        // Loops and conditions carry parts, not memory.
        if self.plan.is_straight(&shape) {
            let copies: Vec<Val> = (self.parts_of(ty).iter())
                .map(|pos| self.eval(v, pos, &mut Memo::default()))
                .collect();
            self.homes.entry(v).or_default().copies = Some(copies);
        }

        Ok(())
    }
}

fn flat_sums(sums: &[Sum]) -> Vec<Val> {
    (sums.iter())
        .flat_map(|s| s.wide.iter().copied().chain([s.rest]))
        .collect()
}

fn set_sums(sums: &mut [Sum], vals: &[Val]) {
    let mut vals = vals.iter().copied();
    for s in sums {
        for w in &mut s.wide {
            *w = vals.next().expect("as many as before");
        }
        s.rest = vals.next().expect("as many as before");
    }
}

/// Returns one lane of a value.
fn extract(b: &mut yo_yl::Builder, v: Val, k: u32) -> Val {
    let ty = b.ty(v);
    if ty.is_scalar() {
        return v;
    }

    b.push(Inst::new(Op::Extract, Ty::scalar(ty.elem()), &[v]).with_imm(k))
}

/// The flags that a reduction gives to its operations.
trait FlagsOf {
    fn flags_of(&self, op: Op) -> Flags;
}

impl FlagsOf for Inst {
    fn flags_of(&self, op: Op) -> Flags {
        if op.has(yo_yl::Class::FLOAT) {
            self.flags
        } else {
            Flags::NONE
        }
    }
}
