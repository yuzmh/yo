//! Distribution of tiles.
//!
//! A kernel computes with whole tiles. A CPU has vector registers of a few lanes, a
//! GPU has threads with one element each. This pass turns the first into the
//! second:
//!
//! - The elements of a tile are split into parts: runs of lanes on a CPU, and on a
//!   GPU the elements of one thread, `lane = thread + threads * copy`.
//! - Consecutive operations on tiles of one shape form a region, which becomes one
//!   loop over the parts, or straight code if there are few. So a chain of
//!   operations needs no memory for its intermediate tiles.
//! - A value that another part needs, as in a transposition, goes through memory:
//!   that of the thread on a CPU, that of the group on a GPU.
//! - Reductions keep sums in registers, and combine them over lanes and threads.
//!
//! Tiles that follow from the position alone, as indices do, or cheaply from memory that
//! does not change, are computed again wherever they are needed.
//!
//! This file walks over the kernel, groups the operations into regions, and handles
//! loops, conditions and memory. `lazy` finds what is computed again, `split` chooses the
//! parts, `region` emits the code of a region, `place` that of one part of a tile, and
//! `wait` tells where threads need a barrier.

use yo_ana::strides;
use yo_device::{Caps, Error, Result};
use yo_yl::{Blk, Builder, Class, Func, Inst, Op, Scalar, Space, Ty, Val};

use crate::{
    lazy::Lazy,
    place::Memo,
    split::{Fold, Plan},
    wait::{How, Touch, Wait},
};

/// The most values that a loop may carry after tiles are split.
const CARRIED: usize = 120;

/// The state of the pass.
pub(crate) struct Tiles<'f> {
    /// The kernel with tiles.
    pub(crate) src: &'f Func,

    pub(crate) plan: Plan,

    /// The new kernel.
    pub(crate) b: Builder,

    /// The new names of scalars.
    pub(crate) map: Vec<Val>,

    /// Where the elements of each tile are.
    pub(crate) homes: Vec<Home>,

    /// The tiles that every user computes again.
    pub(crate) lazy: Lazy,

    /// Who reads each value.
    pub(crate) users: Vec<Vec<Val>>,

    /// The operations that have no code yet.
    pub(crate) region: Option<Region>,

    /// How many regions there were, with the current one. This is its number.
    pub(crate) regions: u32,

    /// The number of the region that a value is ready after, or 0.
    pub(crate) after: Vec<u32>,

    /// What the group did with memory.
    pub(crate) wait: Wait,
}

/// Where the elements of a tile are. A tile without code yet has none of these.
#[derive(Clone, Default)]
pub(crate) struct Home {
    /// One value for each part.
    pub(crate) copies: Option<Vec<Val>>,

    /// Memory with all elements in row-major order.
    pub(crate) buf: Option<Val>,

    /// All elements in this order, which every thread of the group has.
    pub(crate) elems: Option<Vec<Val>>,
}

/// Operations on tiles that have the same parts.
pub(crate) struct Region {
    /// The type of a tile with the shape that the region runs over.
    pub(crate) ty: Ty,

    /// The operations in the order of the program.
    pub(crate) items: Vec<Val>,

    /// Their accesses to memory of the kernel.
    pub(crate) touches: Vec<Touch>,
}

/// Returns a kernel without tiles that computes the same.
pub fn distribute(f: &Func, caps: &Caps) -> Result<Func> {
    if f.threads > 1 {
        return Err(unsupported("tiles in a kernel that counts its threads"));
    }

    let users = users(f);
    let mut plan = Plan::new(f, caps);
    let mut lazy = Lazy::new(f, &plan, &users);
    plan.share(f, caps, &lazy)?;

    // Sums of rows by subgroups let more tiles follow from what every thread has.
    if plan.subgroup > 0 {
        lazy = Lazy::new(f, &plan, &users);
    }

    let mut dst = f.like();
    dst.threads = plan.threads;
    dst.subgroup = plan.subgroup;

    // Parameters keep their numbers.
    let mut map = vec![Val::NONE; f.len()];

    for (k, new) in map.iter_mut().enumerate().take(f.params.len()) {
        *new = Val(k as u32);
    }

    let mut pass = Tiles {
        src: f,
        plan,
        b: Builder::on(dst, Blk::ENTRY),
        map,
        homes: vec![Home::default(); f.len()],
        lazy,
        users,
        region: None,
        regions: 0,
        after: vec![0; f.len()],
        wait: Wait::default(),
    };
    pass.block(Blk::ENTRY)?;

    let out = pass.b.finish();
    let bytes = shared_bytes(&out);

    if bytes > u64::from(caps.shared_bytes) {
        return Err(unsupported(format!(
            "a group needs {bytes} bytes of shared memory, and the device has {}",
            caps.shared_bytes
        )));
    }

    Ok(out)
}

/// Returns how much memory each group shares.
fn shared_bytes(f: &Func) -> u64 {
    let mut out = 0;

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);

        if inst.op == Op::Alloc && inst.ty.elem().space() == Some(Space::Shared) {
            let bytes = Scalar::from_code(inst.sub).bits().div_ceil(8);
            out += u64::from(bytes) * u64::from(inst.imm());
        }
    });

    out
}

/// Returns the instructions that read each value.
fn users(f: &Func) -> Vec<Vec<Val>> {
    let mut out = vec![Vec::new(); f.len()];

    f.walk(Blk::ENTRY, &mut |v| {
        for a in f.args(v) {
            out[a.idx()].push(v);
        }
    });

    out
}

impl Tiles<'_> {
    /// Emits code for a block, up to what it gives.
    fn block(&mut self, b: Blk) -> Result<()> {
        let src = self.src;

        for &v in &src.block(b).insts {
            let inst = src.inst(v);

            if inst.op == Op::Yield {
                break;
            }

            if inst.op.has(Class::FLOW) {
                self.flush()?;
                self.flow(v)?;
            } else if inst.ty.is_tile() || src.args(v).iter().any(|&a| src.ty(a).is_tile()) {
                self.tile(v)?;
            } else {
                self.scalar(v)?;
            }
        }

        self.flush()
    }

    /// Copies an instruction on scalars or vectors, which the whole group shares.
    fn scalar(&mut self, v: Val) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);

        if src.args(v).iter().any(|&a| self.is_pending(a)) {
            self.flush()?;
        }

        // A barrier of the program orders everything.
        if inst.op == Op::Barrier {
            self.flush()?;
            self.barrier();

            return Ok(());
        }

        let touch = self.touch(v);

        if let Some(touch) = touch {
            if self.conflicts(&touch) {
                self.flush()?;
            }

            self.before(&[touch]);
        }

        let args: Vec<Val> = src.args(v).iter().map(|&a| self.one(a)).collect();
        let mut new = self.b.func_mut().make(inst.op, inst.ty, &args);
        (new.flags, new.sub) = (inst.flags, inst.sub);

        // More operands take the place of the immediate.
        if args.len() <= 2 {
            new = new.with_imm(inst.imm());
        }

        // What belonged to the only thread now belongs to all threads of the group.
        if inst.op == Op::Alloc && self.plan.threads > 1 {
            new.ty = Ty::scalar(Scalar::ptr(Space::Shared));
        }

        let writes = touch.is_some_and(|t| t.how != How::Read);

        if writes && self.plan.threads > 1 {
            self.once(v, new);
        } else {
            self.map[v.idx()] = self.b.push(new);
        }

        Ok(())
    }

    /// Lets one thread write for the group, and gives the others its result.
    fn once(&mut self, v: Val, new: Inst) {
        let thread = self.thread();
        let zero = self.int(0);
        let first = self.b.binary(Op::Eq, thread, zero);

        if self.users[v.idx()].is_empty() {
            when(&mut self.b, first, |b| {
                b.push(new);
            });

            return;
        }

        let slot = self.alloc(Space::Shared, new.ty.elem(), 1);

        when(&mut self.b, first, |b| {
            let old = b.push(new);
            b.store(slot, zero, old);
        });
        self.own(slot, How::Write);

        self.before(&[reads(slot, new.ty.elem())]);
        self.map[v.idx()] = self.b.load(new.ty, slot, zero);
    }

    /// Adds an operation on tiles to the region, or to a new one if it does not fit.
    fn tile(&mut self, v: Val) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);

        if self.lazy.has(v) {
            // It is ready when its scalars and the tiles in memory are.
            let after = args.iter().map(|a| self.after[a.idx()]).max();
            self.after[v.idx()] = after.unwrap_or(0);

            return self.early(v);
        }

        // The shape that the operation runs over.
        let ty = match inst.op {
            Op::Reduce if self.is_total(v) => src.ty(args[0]),
            Op::Store | Op::StoreMask => src.ty(args[2]),
            _ => inst.ty,
        };
        let touch = self.touch(v);

        if inst.op == Op::Scan || !self.fits(v, ty, touch.as_ref()) {
            self.flush()?;
        }

        if inst.op == Op::Scan {
            self.scan(v);
            return Ok(());
        }

        if self.region.is_none() {
            self.regions += 1;
        }

        let region = self.region.get_or_insert_with(|| Region {
            ty,
            items: Vec::new(),
            touches: Vec::new(),
        });
        region.items.push(v);
        region.touches.extend(touch);
        self.after[v.idx()] = self.regions;

        Ok(())
    }

    /// Computes the parts of a tile that users in a loop would compute in each iteration,
    /// if the parts have registers.
    fn early(&mut self, v: Val) -> Result<()> {
        let src = self.src;

        let pays = self.lazy.cost[v.idx()] > Some(0)
            && self.plan.is_straight(src.shape(src.ty(v)))
            && self.lazy.is_inner(v, &self.users[v.idx()]);

        if !pays {
            return Ok(());
        }

        if self.is_pending(v) {
            self.flush()?;
        }

        self.await_far(&[v]);
        self.homes[v.idx()].copies = Some(self.copies(v));

        Ok(())
    }

    /// Returns whether an operation over the shape of `ty` can run in the region.
    fn fits(&self, v: Val, ty: Ty, touch: Option<&Touch>) -> bool {
        let src = self.src;
        let Some(region) = &self.region else {
            return true;
        };

        if !self.same_parts(region.ty, ty) {
            return false;
        }

        // A sum is ready at the end of the region, and so is what follows from it. Other
        // parts of a tile are, too.
        let waits = |a: Val| {
            let late = self.is_total(a) || self.lazy.has(a) || !src.ty(a).is_tile();
            self.is_pending(a) && (late || self.is_far(v, a))
        };

        !src.args(v).iter().any(|&a| waits(a)) && !touch.is_some_and(|t| self.conflicts(t))
    }

    /// Returns whether a value depends on the region, which has no code yet.
    fn is_pending(&self, v: Val) -> bool {
        self.region.is_some() && self.after[v.idx()] == self.regions
    }

    /// Returns whether a value is a reduction that sees whole parts of its operand, and is
    /// ready after the last one.
    pub(crate) fn is_total(&self, v: Val) -> bool {
        let inst = self.src.inst(v);

        inst.op == Op::Reduce && (inst.ty.is_scalar() || self.fold_of(v).is_some())
    }

    /// Returns how threads compute a reduction to a tile without memory.
    pub(crate) fn fold_of(&self, v: Val) -> Option<Fold> {
        let src = self.src;
        let from = src.shape(src.ty(src.args(v)[0]));

        self.plan.fold(from, src.inst(v).imm())
    }

    /// Returns whether `user` reads other elements of `v` than its own.
    pub(crate) fn is_far(&self, user: Val, v: Val) -> bool {
        let src = self.src;

        if !src.ty(v).is_tile() || self.lazy.has(v) || src.inst(v).op == Op::Const {
            return false;
        }

        // Every thread has all sums of rows.
        if self.is_total(v) && matches!(self.fold_of(v), Some(Fold::Rows(_))) {
            return false;
        }

        match src.inst(user).op {
            Op::Broadcast | Op::Permute => true,
            Op::Scan => self.plan.threads == 1,
            Op::Reduce => !self.is_total(user),
            Op::Reshape => !self.same_parts(src.ty(user), src.ty(v)),
            _ => false,
        }
    }

    /// Returns whether two shapes have their elements in the same parts.
    pub(crate) fn same_parts(&self, a: Ty, b: Ty) -> bool {
        a.shape() == b.shape() || self.plan.same(self.src.shape(a), self.src.shape(b))
    }

    /// Returns what an instruction does with memory of the kernel.
    fn touch(&mut self, v: Val) -> Option<Touch> {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);

        let (how, data) = match inst.op {
            Op::Load | Op::LoadMask => (How::Read, inst.ty),
            Op::Store | Op::StoreMask => (How::Write, src.ty(args[2])),

            Op::Atomic if self.users[v.idx()].is_empty() && inst.monoid() != Op::Select => {
                (How::Blend(inst.monoid()), inst.ty)
            }

            Op::Atomic | Op::Cas => (How::Write, inst.ty),
            _ => return None,
        };

        // Atomics return what other threads left, so no thread has their elements alone.
        let own = matches!(how, How::Read) || !inst.op.has(Class::READ);

        Some(Touch {
            ptr: self.one(args[0]),
            own: (own && src.ty(args[1]).is_tile() && self.is_distinct(args[1])).then_some(args[1]),
            elem: data.elem(),
            how,
        })
    }

    /// Returns whether an access has to wait for the accesses of the region.
    fn conflicts(&self, touch: &Touch) -> bool {
        let f = self.b.func();

        self.region
            .as_ref()
            .is_some_and(|r| r.touches.iter().any(|t| t.meets(touch, f)))
    }

    /// Returns whether no two threads or parts share an element of an index.
    fn is_distinct(&self, index: Val) -> bool {
        let src = self.src;

        // Threads without an element repeat that of another.
        if !src.count(src.ty(index)).is_multiple_of(self.plan.threads) {
            return false;
        }

        // Each dimension has to step over all that the inner ones reach.
        let dims = src.shape(src.ty(index)).dims();
        let steps = strides(src, index);
        let mut reach = 0;

        for (&d, step) in dims.iter().zip(steps).rev().filter(|(d, _)| **d > 1) {
            let Some(step) = step else {
                return false;
            };

            if step.abs() <= reach {
                return false;
            }

            reach += step.abs() * i64::from(d - 1);
        }

        true
    }

    /// Emits a loop or condition with everything in it.
    fn flow(&mut self, v: Val) -> Result<()> {
        let out = match self.src.inst(v).op {
            Op::Loop => self.counted(v)?,
            Op::Repeat => self.repeat(v)?,
            _ => self.condition(v)?,
        };

        self.gather(self.src.results(v), &out);

        Ok(())
    }

    /// Emits a counted loop, and returns the parts of its results.
    fn counted(&mut self, v: Val) -> Result<Vec<Val>> {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);

        let bounds = [0, 1, 2].map(|k| self.one(args[k]));
        let init = self.spread(&args[3..])?;
        let outer = self.b.block();
        let (open, i, carried) = self.b.open(bounds, &init);

        let mut params = src.block(inst.body()).params();
        let counter = params.next().expect("a loop has a counter");
        self.map[counter.idx()] = i;

        let next = self.iteration(outer, inst.body(), params, &carried)?;
        let out = self.b.close(open, &next);

        let block = self.b.block();
        let f = self.b.func_mut();
        let new = *f.block(block).insts.last().expect("the loop was added");
        f.inst_mut(new).flags = inst.flags;

        Ok(out)
    }

    /// Emits a loop that ends by a condition, and returns the parts of its results.
    fn repeat(&mut self, v: Val) -> Result<Vec<Val>> {
        let src = self.src;
        let body = src.inst(v).body();

        let init = self.spread(src.args(v))?;
        let types: Vec<Ty> = init.iter().map(|&v| self.b.ty(v)).collect();
        let inner = self.b.func_mut().add_block(&types);
        let carried: Vec<Val> = self.b.func().block(inner).params().collect();

        let outer = self.b.enter(inner);
        let next = self.iteration(outer, body, src.block(body).params(), &carried)?;
        self.b.ret(&next);
        self.b.enter(outer);

        let f = self.b.func_mut();
        let new = f.push_flow(outer, Op::Repeat, &init, &[inner], &types);

        Ok(f.results(new).collect())
    }

    /// Emits the body of a loop, and returns the parts of what it gives. `outer` is the
    /// block that the loop will stand in.
    fn iteration(
        &mut self,
        outer: Blk,
        body: Blk,
        params: impl Iterator<Item = Val>,
        carried: &[Val],
    ) -> Result<Vec<Val>> {
        let src = self.src;
        let before = std::mem::take(&mut self.wait);

        self.gather(params, carried);
        self.block(body)?;
        let next = self.ends(body)?;

        // An index from inside of the loop has other elements in the next iteration.
        let varies = |index: Val| {
            let mut found = false;
            src.walk(body, &mut |v| found |= v == index);

            found
        };

        if self.wait.needs_again(self.b.func(), varies) {
            self.barrier();
        }

        let inner = std::mem::replace(&mut self.wait, before);

        if self.wait.needs_before(&inner, self.b.func()) {
            let at = self.b.enter(outer);
            self.barrier();
            self.b.enter(at);
        }

        self.wait.follow(&inner);

        Ok(next)
    }

    /// Emits a condition, and returns the parts of its results.
    fn condition(&mut self, v: Val) -> Result<Vec<Val>> {
        let src = self.src;

        let cond = self.one(src.args(v)[0]);
        let f = self.b.func_mut();
        let arms = [f.add_block(&[]), f.add_block(&[])];

        let outer = self.b.block();
        let before = self.wait.clone();
        let mut after: Option<Wait> = None;
        let mut types = Vec::new();

        for (new, old) in arms.into_iter().zip(src.inst(v).arms()) {
            self.b.enter(new);
            self.wait = before.clone();

            self.block(old)?;
            let ends = self.ends(old)?;
            self.b.ret(&ends);

            types = ends.iter().map(|&v| self.b.ty(v)).collect();

            let end = std::mem::take(&mut self.wait);
            after = Some(match after {
                Some(other) => other.either(&end),
                None => end,
            });
        }

        self.b.enter(outer);
        self.wait = after.expect("a condition has arms");

        let f = self.b.func_mut();
        let new = f.push_flow(outer, Op::If, &[cond], &arms, &types);

        Ok(f.results(new).collect())
    }

    /// Returns the parts of what a block gives.
    fn ends(&mut self, b: Blk) -> Result<Vec<Val>> {
        let src = self.src;
        let end = src.terminator(b).expect("the block of a loop or condition");

        self.spread(src.args(end))
    }

    /// Sets the parts of a tile, and writes them to memory if a user needs others than
    /// its own.
    pub(crate) fn keep(&mut self, v: Val, copies: Vec<Val>) {
        let far = self.users[v.idx()].iter().any(|&u| self.is_far(u, v));
        let buf = far.then(|| self.spill(v, &copies));

        self.homes[v.idx()] = Home {
            copies: Some(copies),
            buf,
            elems: None,
        };
    }

    /// Writes all parts of a tile to memory of the group, and returns that.
    fn spill(&mut self, v: Val, copies: &[Val]) -> Val {
        let ty = self.src.ty(v);

        let buf = self.alloc(Space::Shared, ty.elem(), self.src.count(ty));

        for (pos, &part) in self.places(ty).iter().zip(copies) {
            self.put(buf, pos, part);
        }

        self.own(buf, How::Write);

        buf
    }

    /// Returns one value for each part of a tile, or the one of a scalar.
    pub(crate) fn copies(&mut self, v: Val) -> Vec<Val> {
        let ty = self.src.ty(v);

        if !ty.is_tile() {
            return vec![self.one(v)];
        }
        if let Some(copies) = &self.homes[v.idx()].copies {
            return copies.clone();
        }

        self.places(ty)
            .iter()
            .map(|pos| self.eval(v, pos, &mut Memo::default()))
            .collect()
    }

    /// Returns the parts of all values, which a loop or condition carries.
    fn spread(&mut self, vals: &[Val]) -> Result<Vec<Val>> {
        self.await_far(vals);
        let out: Vec<Val> = vals.iter().flat_map(|&v| self.copies(v)).collect();

        if out.len() > CARRIED {
            return Err(unsupported(
                "a loop or condition carries tiles that are too large together",
            ));
        }

        Ok(out)
    }

    /// Notes the parts of values that a block takes or an instruction gives. This is the
    /// opposite of [`spread`](Self::spread).
    fn gather(&mut self, vals: impl Iterator<Item = Val>, parts: &[Val]) {
        let mut rest = parts;

        for v in vals {
            let ty = self.src.ty(v);

            if ty.is_tile() {
                let count = self.plan.parts(self.src.shape(ty)).len();
                let (own, others) = rest.split_at(count);

                self.keep(v, own.to_vec());
                rest = others;
            } else {
                self.map[v.idx()] = rest[0];
                rest = &rest[1..];
            }
        }
    }

    /// Returns the new name of a scalar.
    pub(crate) fn one(&mut self, v: Val) -> Val {
        if let Some(bits) = self.src.bits(v) {
            return self.b.bits(self.src.ty(v), bits);
        }

        debug_assert!(self.map[v.idx()] != Val::NONE, "%{} has no copy", v.0);

        self.map[v.idx()]
    }

    /// Returns a constant for positions.
    pub(crate) fn int(&mut self, v: u32) -> Val {
        self.b.int(Ty::I32, i64::from(v))
    }

    /// Returns the number of this thread in its group.
    pub(crate) fn thread(&mut self) -> Val {
        self.b.push(Inst::new(Op::LocalId, Ty::I32, &[]))
    }

    /// Reserves memory at the start of the kernel, so that loops reserve it once.
    pub(crate) fn alloc(&mut self, space: Space, elem: Scalar, count: u32) -> Val {
        let space = if self.plan.threads == 1 {
            Space::Private
        } else {
            space
        };

        let at = self.b.enter(Blk::ENTRY);
        let ptr = self.b.alloc(space, elem, count);
        self.b.enter(at);

        ptr
    }

    /// Waits for the group, and makes its writes visible to it.
    pub(crate) fn barrier(&mut self) {
        if self.plan.threads > 1 {
            self.b.push(Inst::new(Op::Barrier, Ty::VOID, &[]));
        }

        self.wait.seal();
    }

    /// Orders accesses after those that other threads made before, and notes them.
    pub(crate) fn before(&mut self, touches: &[Touch]) {
        if self.plan.threads == 1 {
            return;
        }

        let f = self.b.func();

        if touches.iter().any(|t| self.wait.needs(t, f)) {
            self.barrier();
        }

        touches.iter().for_each(|&t| self.wait.add(t));
    }

    /// Notes an access to memory that this pass reserved.
    pub(crate) fn own(&mut self, buf: Val, how: How) {
        let elem = Scalar::from_code(self.b.func().inst(buf).sub);

        self.wait.add(Touch {
            how,
            ..reads(buf, elem)
        });
    }

    /// Waits until the memory is ready that the computation of values reads.
    pub(crate) fn await_far(&mut self, vals: &[Val]) {
        let mut touches = Vec::new();

        for &v in vals {
            if self.lazy.has(v) && self.homes[v.idx()].copies.is_none() {
                self.far_reads(v, &mut touches);
            }
        }

        self.before(&touches);
    }

    /// Collects the memory that the computation of a value reads other parts from.
    pub(crate) fn far_reads(&self, v: Val, out: &mut Vec<Touch>) {
        let src = self.src;

        for &a in src.args(v).iter().filter(|a| src.ty(**a).is_tile()) {
            if let Some(buf) = self.homes[a.idx()].buf {
                if self.is_far(v, a) {
                    out.push(reads(buf, src.ty(a).elem()));
                }
            } else if self.lazy.cost[a.idx()] > Some(0) {
                self.far_reads(a, out);
            }
        }
    }
}

/// Returns a read of any elements of a buffer.
fn reads(ptr: Val, elem: Scalar) -> Touch {
    Touch {
        ptr,
        own: None,
        elem,
        how: How::Read,
    }
}

/// Runs code only in threads where a condition holds.
pub(crate) fn when(b: &mut Builder, cond: Val, then: impl FnOnce(&mut Builder)) {
    b.branch(
        cond,
        |b| {
            then(b);
            vec![]
        },
        |_| vec![],
    );
}

/// Returns whether an operation reads, writes or orders memory.
pub(crate) fn touches_memory(op: Op) -> bool {
    op.has(Class::READ) || op.has(Class::WRITE)
}

/// Returns an error that names what a device cannot do.
pub(crate) fn unsupported(what: impl std::fmt::Display) -> Error {
    Error::new(format!("unsupported: {what}"))
}
