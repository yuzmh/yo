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
//! Tiles that follow from the position alone, as indices do, are computed again in
//! every region that uses them.
//!
//! This file walks over the kernel, groups the operations into regions, and handles
//! loops, conditions and memory. `split` chooses the parts, `region` emits the code of
//! a region, and `place` that of one part of a tile.

use yo_ana::{Alias, alias, strides};
use yo_device::{Caps, Error, Kind, Result};
use yo_yl::{Blk, Builder, Class, Func, Inst, Op, Scalar, Space, Ty, Val};

use crate::{place::Memo, split::Plan};

/// The most values that a loop may carry after tiles are split.
const CARRIED: usize = 120;

/// The highest cost of an operation that every region computes again.
const CHEAP: u32 = 3;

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

    /// Whether a tile follows from the position alone.
    remat: Vec<bool>,

    /// Who reads each value.
    pub(crate) users: Vec<Vec<Val>>,

    /// The operations that have no code yet.
    pub(crate) region: Option<Region>,

    /// How many regions there were, with the current one. This is its number.
    pub(crate) regions: u32,

    /// The number of the region that a value is ready after, or 0.
    pub(crate) after: Vec<u32>,

    /// What the group did with memory.
    pub(crate) seen: Seen,
}

/// What the threads of a group may have done with memory since the last barrier.
#[derive(Clone, Copy, Default)]
pub(crate) struct Seen {
    /// They read memory of the kernel.
    pub(crate) read: bool,

    /// They wrote any memory.
    pub(crate) written: bool,

    /// They still read what the last iteration of a loop left in memory of the group.
    pub(crate) stale: bool,
}

/// Where the elements of a tile are. A tile without code yet has neither.
#[derive(Clone, Default)]
pub(crate) struct Home {
    /// One value for each part.
    pub(crate) copies: Option<Vec<Val>>,

    /// Memory with all elements in row-major order.
    pub(crate) buf: Option<Val>,
}

/// Operations on tiles that have the same parts.
pub(crate) struct Region {
    /// The type of a tile with the shape that the region runs over.
    pub(crate) ty: Ty,

    /// The operations in the order of the program.
    pub(crate) items: Vec<Val>,
}

/// Returns a kernel without tiles that computes the same.
pub fn distribute(f: &Func, caps: &Caps) -> Result<Func> {
    if f.threads > 1 {
        return Err(unsupported("tiles in a kernel that counts its threads"));
    }

    let plan = Plan::new(f, caps)?;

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
        remat: vec![false; f.len()],
        users: users(f),
        region: None,
        regions: 0,
        after: vec![0; f.len()],
        seen: Seen::default(),
    };
    pass.block(Blk::ENTRY)?;

    let out = pass.b.finish();
    let bytes = shared_bytes(&out);

    // On a CPU, a group is one thread, and what it shares is memory like any other.
    if caps.kind == Kind::Gpu && bytes > u64::from(caps.shared_bytes) {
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

        let waits = src.args(v).iter().any(|&a| self.is_pending(a));

        if waits || touches_memory(inst.op) && self.conflicts(v) {
            self.flush()?;
        }

        self.settle(inst.op);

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

        let writes = inst.op.has(Class::WRITE) && !matches!(inst.op, Op::Barrier | Op::Assume);

        if writes && self.plan.threads > 1 {
            self.once(v, new);
        } else {
            self.map[v.idx()] = self.b.push(new);
            self.seen.read |= inst.op.has(Class::READ);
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
            self.seen.written = true;

            return;
        }

        self.reuse();
        let slot = self.alloc(Space::Shared, new.ty.elem(), 1);

        when(&mut self.b, first, |b| {
            let old = b.push(new);
            b.store(slot, zero, old);
        });

        self.barrier();
        self.map[v.idx()] = self.b.load(new.ty, slot, zero);
    }

    /// Adds an operation on tiles to the region, or to a new one if it does not fit.
    fn tile(&mut self, v: Val) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);

        if inst.op.has(Class::PURE) && self.is_remat(v) {
            // It is ready when its scalars are.
            let after = args.iter().map(|a| self.after[a.idx()]).max();
            self.after[v.idx()] = after.unwrap_or(0);
            self.remat[v.idx()] = true;

            return Ok(());
        }

        // The shape that the operation runs over.
        let ty = match inst.op {
            Op::Reduce if inst.ty.is_scalar() => src.ty(args[0]),
            Op::Store | Op::StoreMask => src.ty(args[2]),
            _ => inst.ty,
        };

        if inst.op == Op::Scan || !self.fits(v, ty) {
            self.flush()?;
        }

        self.settle(inst.op);

        if inst.op == Op::Scan {
            return self.scan(v);
        }

        if self.region.is_none() {
            self.regions += 1;
        }

        let region = self.region.get_or_insert_with(|| Region {
            ty,
            items: Vec::new(),
        });
        region.items.push(v);
        self.after[v.idx()] = self.regions;

        Ok(())
    }

    /// Returns whether an operation over the shape of `ty` can run in the region.
    fn fits(&self, v: Val, ty: Ty) -> bool {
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
            let sum = !src.ty(a).is_tile() || self.remat[a.idx()];
            self.is_pending(a) && (sum || self.is_far(v, a))
        };

        if src.args(v).iter().any(|&a| waits(a)) {
            return false;
        }

        !touches_memory(src.inst(v).op) || !self.conflicts(v)
    }

    /// Returns whether a value depends on the region, which has no code yet.
    fn is_pending(&self, v: Val) -> bool {
        self.region.is_some() && self.after[v.idx()] == self.regions
    }

    /// Returns whether a tile costs little to compute again from scalars.
    fn is_remat(&self, v: Val) -> bool {
        let src = self.src;

        let cheap = match src.inst(v).op {
            Op::Splat | Op::Iota | Op::Broadcast | Op::Permute => true,
            op => op.has(Class::ELEM) && crate::cost(op) <= CHEAP,
        };
        let ready =
            |a: Val| !src.ty(a).is_tile() || self.remat[a.idx()] || src.inst(a).op == Op::Const;

        cheap && src.args(v).iter().all(|&a| ready(a))
    }

    /// Returns whether `user` reads other elements of `v` than its own.
    pub(crate) fn is_far(&self, user: Val, v: Val) -> bool {
        let src = self.src;

        if !src.ty(v).is_tile() || self.remat[v.idx()] || src.inst(v).op == Op::Const {
            return false;
        }

        match src.inst(user).op {
            Op::Broadcast | Op::Permute | Op::Scan => true,
            Op::Reduce => src.ty(user).is_tile(),
            Op::Reshape => !self.same_parts(src.ty(user), src.ty(v)),
            _ => false,
        }
    }

    /// Returns whether two shapes have their elements in the same parts.
    pub(crate) fn same_parts(&self, a: Ty, b: Ty) -> bool {
        a.shape() == b.shape() || self.plan.same(self.src.shape(a), self.src.shape(b))
    }

    /// Returns whether an access has to wait for the accesses of the region.
    fn conflicts(&self, v: Val) -> bool {
        let src = self.src;
        let Some(region) = &self.region else {
            return false;
        };

        match src.inst(v).op {
            Op::Barrier => true,
            Op::Assume => false,
            _ => region.items.iter().any(|&old| self.collides(old, v)),
        }
    }

    /// Returns whether two accesses may be to the same element from different parts, and
    /// one of them writes it.
    fn collides(&self, old: Val, new: Val) -> bool {
        let src = self.src;
        let (a, b) = (src.inst(old).op, src.inst(new).op);

        if !touches_memory(a) || !a.has(Class::WRITE) && !b.has(Class::WRITE) {
            return false;
        }

        let (a, b) = (src.args(old), src.args(new));

        match alias(src, a[0], b[0]) {
            Alias::No => false,
            // Each part touches its own elements, in the order of the program.
            Alias::Must => a[1] != b[1] || !self.is_distinct(a[1]),
            Alias::May => true,
        }
    }

    /// Returns whether no two threads or parts share an element of an index.
    fn is_distinct(&self, index: Val) -> bool {
        let src = self.src;

        // Threads without an element repeat that of another.
        if !src.count(src.ty(index)).is_multiple_of(self.plan.threads) {
            return false;
        }

        let Some(steps) = strides(src, index) else {
            return false;
        };

        // Each dimension has to step over all that the inner ones reach.
        let dims = src.shape(src.ty(index)).dims();
        let mut reach = 0;

        for (&d, step) in dims.iter().zip(steps).rev().filter(|(d, _)| **d > 1) {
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
        let (open, i, carried) = self.b.open(bounds, &init);

        let mut params = src.block(inst.body()).params();
        let counter = params.next().expect("a loop has a counter");
        self.map[counter.idx()] = i;

        let next = self.iteration(inst.body(), params, &carried)?;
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
        let next = self.iteration(body, src.block(body).params(), &carried)?;
        self.b.ret(&next);
        self.b.enter(outer);

        let f = self.b.func_mut();
        let new = f.push_flow(outer, Op::Repeat, &init, &[inner], &types);

        Ok(f.results(new).collect())
    }

    /// Emits the body of a loop, and returns the parts of what it gives.
    fn iteration(
        &mut self,
        body: Blk,
        params: impl Iterator<Item = Val>,
        carried: &[Val],
    ) -> Result<Vec<Val>> {
        let mut writes = false;
        self.src.walk(body, &mut |v| {
            let op = self.src.inst(v).op;
            writes |= op.has(Class::WRITE) && op != Op::Assume;
        });

        // Other threads may still be in the last iteration. What it left in memory of the
        // group is never read, only written again.
        let many = self.plan.threads > 1;
        let before = self.seen;
        self.seen = Seen {
            read: many,
            written: many && writes || before.written,
            stale: many,
        };

        self.gather(params, carried);
        self.block(body)?;
        let next = self.ends(body)?;

        // The loop may not run at all.
        self.seen.read |= before.read;
        self.seen.written |= before.written;
        self.seen.stale = before.stale;

        Ok(next)
    }

    /// Emits a condition, and returns the parts of its results.
    fn condition(&mut self, v: Val) -> Result<Vec<Val>> {
        let src = self.src;

        let cond = self.one(src.args(v)[0]);
        let f = self.b.func_mut();
        let arms = [f.add_block(&[]), f.add_block(&[])];

        let outer = self.b.block();
        let before = self.seen;
        let mut after = Seen::default();
        let mut types = Vec::new();

        for (new, old) in arms.into_iter().zip(src.inst(v).arms()) {
            self.b.enter(new);
            self.seen = before;

            self.block(old)?;
            let ends = self.ends(old)?;
            self.b.ret(&ends);

            types = ends.iter().map(|&v| self.b.ty(v)).collect();
            after.read |= self.seen.read;
            after.written |= self.seen.written;
            after.stale |= self.seen.stale;
        }

        self.b.enter(outer);
        self.seen = after;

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
        };
    }

    /// Writes all parts of a tile to memory of the group, and returns that.
    fn spill(&mut self, v: Val, copies: &[Val]) -> Val {
        let ty = self.src.ty(v);

        self.reuse();
        let buf = self.alloc(Space::Shared, ty.elem(), self.src.count(ty));

        for (pos, &part) in self.places(ty).iter().zip(copies) {
            self.put(buf, pos, part);
        }

        self.seen.written = true;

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

        self.seen = Seen::default();
    }

    /// Orders an access after those that other threads may have made before.
    fn settle(&mut self, op: Op) {
        if !touches_memory(op) || matches!(op, Op::Assume | Op::Barrier) {
            return;
        }

        if self.seen.written || self.seen.read && op.has(Class::WRITE) {
            self.barrier();
        }
    }

    /// Waits until memory of the group may be written, which this code writes in each
    /// iteration of a loop.
    pub(crate) fn reuse(&mut self) {
        if self.seen.stale {
            self.barrier();
        }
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
