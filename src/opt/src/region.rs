//! Code for regions: straight for few parts, else a nest of loops.
//!
//! The innermost loop runs over whole vectors of a row. What remains of the row follows
//! it in smaller and smaller parts. A loop that computes sums handles several vectors in
//! each iteration, so that an addition need not wait for the last one.
//!
//! A scan is a region of its own, as each element needs those before it.

use yo_device::Result;
use yo_yl::{Class, Flags, Inst, MAX_RANK, Op, Shape, Space, Ty, Val};

use crate::{
    place::{Memo, Pos},
    split::lanes,
    tile::{Home, Region, Tiles, unsupported},
};

/// The most vectors that a loop with a sum handles in each iteration.
const INTERLEAVE: u32 = 4;

/// The loops of a region.
struct Nest<'r> {
    region: &'r Region,

    shape: Shape,

    /// The index in each dimension.
    coords: [Val; MAX_RANK],

    /// The reductions to one number.
    sums: Vec<Sum>,

    /// Tiles that are needed after the region, and their memory.
    stored: Vec<(Val, Val)>,
}

/// The running results of a reduction in a loop.
struct Sum {
    /// The reduction.
    v: Val,

    /// One vector for each that an iteration handles.
    wide: Vec<Val>,

    /// The combination of what does not fill a vector.
    rest: Val,
}

impl Tiles<'_> {
    /// Ends the region, and emits code for it.
    pub(crate) fn flush(&mut self) -> Result<()> {
        let Some(region) = self.region.take() else {
            return Ok(());
        };
        let src = self.src;

        // Tiles that this region reads from memory have to be there.
        let is_far = |&v: &Val| src.args(v).iter().any(|&a| self.is_far(v, a));

        if self.seen.written && region.items.iter().any(is_far) {
            self.barrier();
        }

        if self.plan.is_straight(src.shape(region.ty)) {
            self.straight(&region)
        } else {
            self.looped(&region)
        }
    }

    /// Emits all parts one after another.
    fn straight(&mut self, region: &Region) -> Result<()> {
        let src = self.src;
        let places = self.places(region.ty);

        // The items of the first part, then those of the next. Stores have no value.
        let mut parts = Vec::with_capacity(places.len() * region.items.len());
        let mut memo = Memo::default();

        for pos in &places {
            memo.clear();
            self.part(region, pos, &mut memo)?;

            let part = |v| memo.get(v).copied().unwrap_or(Val::NONE);
            parts.extend(region.items.iter().map(part));
        }

        for (k, &v) in region.items.iter().enumerate() {
            let own = parts.iter().skip(k).step_by(region.items.len()).copied();

            if self.is_sum(v) {
                self.map[v.idx()] = self.combine(src.inst(v), &places, own);
            } else if self.escapes(v) {
                self.keep(v, own.collect());
            }
        }

        for &v in &region.items {
            let op = src.inst(v).op;

            self.seen.read |= op.has(Class::READ);
            self.seen.written |= op.has(Class::WRITE);
        }

        Ok(())
    }

    /// Emits a nest of loops over the parts.
    fn looped(&mut self, region: &Region) -> Result<()> {
        let src = self.src;
        let shape = *src.shape(region.ty);
        let last = shape.dims().len() - 1;
        let row = shape.dims()[last];

        if self.plan.threads > 1 {
            return Err(unsupported(format!(
                "a tile of {} elements is too large for a group",
                shape.len()
            )));
        }

        // Memory for the results.
        let mut stored = Vec::new();

        for &v in &region.items {
            if self.escapes(v) {
                let ty = src.ty(v);
                stored.push((v, self.alloc(Space::Private, ty.elem(), src.count(ty))));
            }
        }

        // The sums start with nothing.
        let width = self.plan.lanes;
        let count = (row / width).clamp(1, INTERLEAVE);
        let mut sums = Vec::new();

        for &v in &region.items {
            if self.is_sum(v) {
                let elem = src.ty(v).elem();
                let none = src.inst(v).monoid().identity(elem);

                sums.push(Sum {
                    v,
                    wide: vec![self.b.bits(lanes(elem, width), none); count as usize],
                    rest: self.b.bits(Ty::scalar(elem), none),
                });
            }
        }

        let unroll = if sums.is_empty() { 1 } else { count };
        let zero = self.int(0);
        let mut nest = Nest {
            region,
            shape,
            coords: [zero; MAX_RANK],
            sums,
            stored,
        };

        // One loop for each outer dimension.
        let one = self.int(1);
        let mut open = Vec::with_capacity(last);

        for (k, &d) in shape.dims()[..last].iter().enumerate() {
            let hi = self.int(d);
            let (outer, i, sums) = self.b.open([zero, hi, one], &nest.carried());

            nest.coords[k] = i;
            nest.set(&sums);
            open.push(outer);
        }

        // The vectors of a row.
        let step = width * unroll;
        let whole = row / step * step;

        if whole > 0 {
            let bounds = [zero, self.int(whole), self.int(step)];
            let (inner, i, sums) = self.b.open(bounds, &nest.carried());
            nest.set(&sums);

            for k in 0..unroll {
                let ahead = self.int(k * width);
                nest.coords[last] = self.offset(i, ahead);
                self.step(&mut nest, width, k as usize)?;
            }

            let sums = self.b.close(inner, &nest.carried());
            nest.set(&sums);
        }

        // The rest of the row.
        let mut at = whole;

        while at < row {
            let len = self.plan.run(row - at);
            nest.coords[last] = self.int(at);
            self.step(&mut nest, len, 0)?;

            at += len;
        }

        for outer in open.into_iter().rev() {
            let sums = self.b.close(outer, &nest.carried());
            nest.set(&sums);
        }

        // The results.
        for sum in &nest.sums {
            let inst = src.inst(sum.v);
            let mut all = sum.wide[0];

            for &wide in &sum.wide[1..] {
                all = self.join(inst, all, wide);
            }

            let all = self.across(inst.monoid(), all);
            self.map[sum.v.idx()] = self.join(inst, all, sum.rest);
        }

        for (v, buf) in nest.stored {
            self.homes[v.idx()] = Home {
                copies: None,
                buf: Some(buf),
            };
        }

        Ok(())
    }

    /// Emits the part of `len` lanes at the index of the loops, and adds it to the sums.
    /// Whole vectors go to the one with the number `slot`.
    fn step(&mut self, nest: &mut Nest, len: u32, slot: usize) -> Result<()> {
        let rank = nest.shape.dims().len();
        let flat = self.ravel(&nest.coords[..rank], &nest.shape.strides());
        let pos = Pos::new(nest.region.ty, flat, nest.coords, len);

        let mut memo = Memo::default();
        self.part(nest.region, &pos, &mut memo)?;

        for &(v, buf) in &nest.stored {
            self.b.store(buf, flat, memo[&v]);
        }

        for sum in &mut nest.sums {
            let inst = self.src.inst(sum.v);
            let part = memo[&sum.v];

            if len == self.plan.lanes {
                sum.wide[slot] = self.join(inst, sum.wide[slot], part);
            } else {
                let part = self.across(inst.monoid(), part);
                sum.rest = self.join(inst, sum.rest, part);
            }
        }

        Ok(())
    }

    /// Emits what one part of the region does. The memo gets the values of the items,
    /// and for a sum what it adds.
    fn part(&mut self, region: &Region, pos: &Pos, memo: &mut Memo) -> Result<()> {
        let src = self.src;

        for &v in &region.items {
            match src.inst(v).op {
                Op::Store | Op::StoreMask => self.store(v, pos, memo)?,

                Op::Atomic | Op::Cas => {
                    let old = self.atomic(v, pos, memo);
                    memo.insert(v, old);
                }

                Op::Reduce if self.is_sum(v) => {
                    let part = self.eval(src.args(v)[0], pos, memo);
                    memo.insert(v, part);
                }

                _ => {
                    self.eval(v, pos, memo);
                }
            }
        }

        Ok(())
    }

    /// Returns whether a value is a reduction to one number.
    fn is_sum(&self, v: Val) -> bool {
        let inst = self.src.inst(v);

        inst.op == Op::Reduce && inst.ty.is_scalar()
    }

    /// Returns whether something outside of the last region uses its tile `v`.
    fn escapes(&self, v: Val) -> bool {
        let outside = |u: &Val| self.after[u.idx()] != self.regions;

        self.src.ty(v).is_tile() && self.users[v.idx()].iter().any(outside)
    }

    /// Combines the parts of a tile into one number for the group.
    fn combine(&mut self, inst: &Inst, places: &[Pos], parts: impl Iterator<Item = Val>) -> Val {
        let op = inst.monoid();
        let elem = inst.ty.elem();
        let (mut wide, mut rest) = (None, None);

        for (pos, mut part) in places.iter().zip(parts) {
            // An element that this thread repeats does not count.
            if let Some(active) = pos.active {
                let none = self.b.bits(Ty::scalar(elem), op.identity(elem));
                part = self.b.select(active, part, none);
            }

            // Shorter parts are combined apart, as single numbers.
            let sum = if pos.lanes == places[0].lanes {
                &mut wide
            } else {
                part = self.across(op, part);
                &mut rest
            };

            *sum = Some(match *sum {
                Some(sum) => self.join(inst, sum, part),
                None => part,
            });
        }

        let mut out = self.across(op, wide.expect("a tile has parts"));

        if let Some(rest) = rest {
            out = self.join(inst, out, rest);
        }

        // The plan makes a group one subgroup if there are sums.
        if self.plan.threads > 1 {
            let ty = self.b.ty(out);
            out = self
                .b
                .push(Inst::new(Op::SubReduce, ty, &[out]).with_sub(op as u8));
        }

        out
    }

    /// Combines the lanes of a vector.
    pub(crate) fn across(&mut self, op: Op, v: Val) -> Val {
        if self.b.ty(v).is_scalar() {
            v
        } else {
            self.b.reduce(op, v, 1)
        }
    }

    /// Combines two values by the operation of a reduction or scan.
    pub(crate) fn join(&mut self, inst: &Inst, a: Val, b: Val) -> Val {
        let op = inst.monoid();

        // The flags of integers mean something else.
        let flags = if op.has(Class::FLOAT) {
            inst.flags
        } else {
            Flags::NONE
        };

        self.b.elem(op, &[a, b], flags)
    }

    /// Combines each element with those before it in its row.
    pub(crate) fn scan(&mut self, v: Val) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);
        let ty = inst.ty;
        let shape = *src.shape(ty);
        let last = shape.dims().len() - 1;
        let row = shape.dims()[last];

        let one = Ty::scalar(ty.elem());
        let from = src.args(v)[0];

        if self.plan.threads > 1 {
            self.reuse();
            let buf = self.alloc(Space::Shared, ty.elem(), shape.len());
            let places = self.places(ty);
            let mut parts = self.copies(from);

            // Each step doubles how many elements a part covers.
            let mut reach = 1;

            while reach < row {
                for (pos, &part) in places.iter().zip(&parts) {
                    self.put(buf, pos, part);
                }

                self.barrier();
                let far = self.int(reach);

                for (pos, part) in places.iter().zip(&mut parts) {
                    let has = self.b.binary(Op::Ule, far, pos.coords[last]);
                    let at = self.b.binary(Op::Sub, pos.flat, far);
                    let before = self.b.load_mask(one, buf, at, has);

                    let sum = self.join(inst, before, *part);
                    *part = self.b.select(has, sum, *part);
                }

                // The next step writes the memory again.
                self.barrier();
                reach *= 2;
            }

            self.keep(v, parts);

            return Ok(());
        }

        let buf = self.alloc(Space::Private, ty.elem(), shape.len());
        let (zero, next) = (self.int(0), self.int(1));
        let (hi, step) = (self.int(shape.len()), self.int(row));

        let (rows, start, _) = self.b.open([zero, hi, step], &[]);
        let end = self.b.binary(Op::Add, start, step);
        let none = self.b.bits(one, inst.monoid().identity(ty.elem()));
        let (cols, i, sum) = self.b.open([start, end, next], &[none]);

        let coords = self.unravel(i, &shape);
        let x = self.far(from, &Pos::new(ty, i, coords, 1));
        let sum = self.join(inst, sum[0], x);
        self.b.store(buf, i, sum);

        self.b.close(cols, &[sum]);
        self.b.close(rows, &[]);
        self.homes[v.idx()].buf = Some(buf);

        // Loops and conditions carry parts, not memory.
        if self.plan.is_straight(&shape) {
            self.homes[v.idx()].copies = Some(self.copies(v));
        }

        Ok(())
    }
}

impl Nest<'_> {
    /// Returns all running results, which the loops carry.
    fn carried(&self) -> Vec<Val> {
        self.sums
            .iter()
            .flat_map(|s| s.wide.iter().copied().chain([s.rest]))
            .collect()
    }

    /// Replaces all running results, in the order of [`carried`](Self::carried).
    fn set(&mut self, vals: &[Val]) {
        let slots = self
            .sums
            .iter_mut()
            .flat_map(|s| s.wide.iter_mut().chain([&mut s.rest]));

        for (slot, &v) in slots.zip(vals) {
            *slot = v;
        }
    }
}
