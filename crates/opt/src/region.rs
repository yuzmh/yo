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
    split::{Fold, lanes, last},
    tile::{Home, Region, Tiles, unsupported},
    wait::How,
};

/// How many running sums a reduction has at most. An addition waits for the one before, so
/// a single sum would leave the processor idle.
pub(crate) const INTERLEAVE: u32 = 4;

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

        // Memory of the kernel, and tiles that this region reads from memory.
        let mut touches = region.touches.clone();

        for &v in &region.items {
            self.far_reads(v, &mut touches);
        }

        self.before(&touches);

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
            } else if self.is_total(v) {
                self.folded(v, own.collect());
            } else if self.escapes(v) {
                self.keep(v, own.collect());
            }
        }

        Ok(())
    }

    /// Combines the copies of a tile into the elements of a reduction that needs no
    /// memory.
    fn folded(&mut self, v: Val, parts: Vec<Val>) {
        let inst = self.src.inst(v);

        match self.fold_of(v).expect("a reduction of whole parts") {
            Fold::Rows(count) => {
                let rows = parts.chunks(count).map(|row| {
                    let sum = self.total(inst, row);

                    self.over_group(Op::SubReduce, inst, sum)
                });

                self.homes[v.idx()].elems = Some(rows.collect());
            }

            Fold::Cols(count) => {
                let cols = (0..count).map(|k| {
                    let col: Vec<Val> = parts.iter().skip(k).step_by(count).copied().collect();

                    self.total(inst, &col)
                });

                let cols = cols.collect();
                self.keep(v, cols);
            }
        }
    }

    /// Combines a value of all threads, which are one subgroup.
    fn over_group(&mut self, op: Op, inst: &Inst, v: Val) -> Val {
        let new = Inst::new(op, self.b.ty(v), &[v])
            .with_sub(inst.sub)
            .with_flags(real_flags(inst));

        self.b.push(new)
    }

    /// Emits a nest of loops over the parts.
    fn looped(&mut self, region: &Region) -> Result<()> {
        let src = self.src;
        let shape = *src.shape(region.ty);
        let last = last(&shape);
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
            let all = self.total(inst, &sum.wide);
            let all = self.across(inst, all);
            self.map[sum.v.idx()] = self.join(inst, all, sum.rest);
        }

        for (v, buf) in nest.stored {
            self.homes[v.idx()] = Home {
                buf: Some(buf),
                ..Home::default()
            };
        }

        Ok(())
    }

    /// Emits the part of `len` lanes at the index of the loops, and adds it to the sums.
    /// Whole vectors go to the one with the number `slot`.
    fn step(&mut self, nest: &mut Nest, len: u32, slot: usize) -> Result<()> {
        let rank = nest.shape.dims().len();
        let flat = self.ravel(&nest.coords[..rank], &nest.shape.strides());
        let pos = self.pos(nest.region.ty, flat, nest.coords, len);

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
                let part = self.across(inst, part);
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

                Op::Reduce if self.is_total(v) => {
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
        // Who computes a tile again does so later, too.
        let outside = |u: &Val| self.after[u.idx()] != self.regions || self.lazy.has(*u);

        self.src.ty(v).is_tile() && self.users[v.idx()].iter().any(outside)
    }

    /// Combines the parts of a tile into one number for the group.
    fn combine(&mut self, inst: &Inst, places: &[Pos], parts: impl Iterator<Item = Val>) -> Val {
        let op = inst.monoid();
        let elem = inst.ty.elem();
        let (mut wide, mut rest) = (Vec::new(), Vec::new());

        for (pos, mut part) in places.iter().zip(parts) {
            // An element that this thread repeats does not count.
            if let Some(active) = pos.active {
                let none = self.b.bits(Ty::scalar(elem), op.identity(elem));
                part = self.b.select(active, part, none);
            }

            // Shorter parts are combined apart, as single numbers.
            if pos.lanes == places[0].lanes {
                wide.push(part);
            } else {
                rest.push(self.across(inst, part));
            }
        }

        let wide = self.total(inst, &wide);
        let mut out = self.across(inst, wide);

        for part in rest {
            out = self.join(inst, out, part);
        }

        // The plan makes a group one subgroup if there are sums.
        if self.plan.threads > 1 {
            out = self.over_group(Op::SubReduce, inst, out);
        }

        out
    }

    /// Combines the lanes of a vector by the operation of a reduction.
    pub(crate) fn across(&mut self, inst: &Inst, v: Val) -> Val {
        if self.b.ty(v).is_scalar() {
            return v;
        }

        let out = self.b.reduce(inst.monoid(), v, 1);
        self.b.func_mut().inst_mut(out).flags = real_flags(inst);

        out
    }

    /// Combines one or more values by the operation of a reduction, with several running
    /// sums.
    pub(crate) fn total(&mut self, inst: &Inst, parts: &[Val]) -> Val {
        let (first, more) = parts.split_at(parts.len().min(INTERLEAVE as usize));
        let mut sums = first.to_vec();

        for (k, &part) in more.iter().enumerate() {
            let slot = k % sums.len();
            sums[slot] = self.join(inst, sums[slot], part);
        }

        while sums.len() > 1 {
            let pairs = sums.chunks(2).map(|pair| match *pair {
                [a, b] => self.join(inst, a, b),
                _ => pair[0],
            });

            sums = pairs.collect();
        }

        sums[0]
    }

    /// Combines two values by the operation of a reduction or scan.
    pub(crate) fn join(&mut self, inst: &Inst, a: Val, b: Val) -> Val {
        let op = inst.monoid();

        self.b.elem(op, &[a, b], real_flags(inst))
    }

    /// Combines each element with those before it in its row.
    pub(crate) fn scan(&mut self, v: Val) {
        let src = self.src;
        let inst = src.inst(v);
        let from = src.args(v)[0];
        self.await_far(&[from]);

        let threads = self.plan.threads;

        if threads == 1 {
            self.scan_loop(v, from);
            return;
        }

        let shape = src.shape(inst.ty);
        let row = shape.dims()[last(shape)];
        let mut parts = self.copies(from);

        if row.is_multiple_of(threads) && self.plan.subgroup == threads {
            self.scan_rows(inst, &mut parts, (row / threads) as usize);
        } else {
            self.scan_steps(inst, &mut parts);
        }

        self.keep(v, parts);
    }

    /// Scans a tile with a loop over each row. The result goes to memory.
    fn scan_loop(&mut self, v: Val, from: Val) {
        let src = self.src;
        let inst = src.inst(v);
        let elem = inst.ty.elem();
        let shape = *src.shape(inst.ty);
        let row = shape.dims()[last(&shape)];

        let buf = self.alloc(Space::Private, elem, shape.len());
        let (zero, next) = (self.int(0), self.int(1));
        let (hi, step) = (self.int(shape.len()), self.int(row));

        let (rows, start, _) = self.b.open([zero, hi, step], &[]);
        let end = self.b.binary(Op::Add, start, step);
        let none = self.b.bits(Ty::scalar(elem), inst.monoid().identity(elem));
        let (cols, i, sum) = self.b.open([start, end, next], &[none]);

        let coords = self.unravel(i, &shape);
        let pos = self.pos(inst.ty, i, coords, 1);
        let x = self.far(from, &pos);
        let sum = self.join(inst, sum[0], x);
        self.b.store(buf, i, sum);

        self.b.close(cols, &[sum]);
        self.b.close(rows, &[]);
        self.homes[v.idx()].buf = Some(buf);

        // Loops and conditions carry parts, not memory.
        if self.plan.is_straight(&shape) {
            self.homes[v.idx()].copies = Some(self.copies(v));
        }
    }

    /// Scans rows through memory of the group. Each step doubles how many elements a part
    /// covers.
    fn scan_steps(&mut self, inst: &Inst, parts: &mut [Val]) {
        let elem = inst.ty.elem();
        let shape = *self.src.shape(inst.ty);
        let last = last(&shape);

        let buf = self.alloc(Space::Shared, elem, shape.len());
        let places = self.places(inst.ty);
        self.own(buf, How::Write);

        let mut reach = 1;

        while reach < shape.dims()[last] {
            for (pos, &part) in places.iter().zip(&*parts) {
                self.put(buf, pos, part);
            }

            self.barrier();
            let far = self.int(reach);

            for (pos, part) in places.iter().zip(&mut *parts) {
                let has = self.b.binary(Op::Ule, far, pos.coords[last]);
                let at = self.b.binary(Op::Sub, pos.flat, far);
                let before = self.b.load_mask(Ty::scalar(elem), buf, at, has);

                let sum = self.join(inst, before, *part);
                *part = self.b.select(has, sum, *part);
            }

            // The next step writes the memory again.
            self.barrier();
            reach *= 2;
        }
    }

    /// Scans rows of `count` copies each, where the threads of a copy are a subgroup.
    fn scan_rows(&mut self, inst: &Inst, parts: &mut [Val], count: usize) {
        for row in parts.chunks_mut(count) {
            // The sum of all copies before.
            let mut before = None;

            for (k, part) in row.iter_mut().enumerate() {
                let own = *part;
                *part = self.over_group(Op::SubScan, inst, own);

                if let Some(before) = before {
                    *part = self.join(inst, before, *part);
                }

                if k + 1 < count {
                    let sum = self.over_group(Op::SubReduce, inst, own);
                    before = Some(match before {
                        Some(before) => self.join(inst, before, sum),
                        None => sum,
                    });
                }
            }
        }
    }
}

/// Returns the flags for the operation that a reduction repeats. Those of integers mean
/// something else.
fn real_flags(inst: &Inst) -> Flags {
    if inst.monoid().has(Class::FLOAT) {
        inst.flags
    } else {
        Flags::NONE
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
