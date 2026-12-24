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
//! - Reductions keep sums in registers, and combine them over lanes, subgroups and
//!   groups.
//!
//! Tiles that follow from the position alone, as indices do, are computed again in
//! every region that uses them.

use rustc_hash::FxHashMap;
use yo_ana::{Alias, alias, strides};
use yo_device::{Caps, Error, Result};
use yo_yl::{Blk, Builder, Class, Func, Inst, Op, Scalar, Space, Ty, Val};

use crate::split::Plan;

/// The most values that a loop may carry after tiles are split.
const CARRIED: usize = 120;

/// Where the elements of a tile are.
#[derive(Clone, Default)]
pub(crate) struct Home {
    /// One value for each part.
    pub(crate) copies: Option<Vec<Val>>,
    /// Memory with all elements in row-major order.
    pub(crate) buf: Option<Val>,
}

/// Operations on tiles of one shape that run together.
pub(crate) struct Region {
    /// The type of a tile with the shape.
    pub(crate) ty: Ty,
    pub(crate) items: Vec<Val>,
}

/// The state of the pass.
pub(crate) struct Tiles<'f> {
    pub(crate) src: &'f Func,
    pub(crate) plan: Plan,
    pub(crate) b: Builder,
    /// New names of scalars.
    pub(crate) map: Vec<Val>,
    pub(crate) homes: FxHashMap<Val, Home>,
    /// Whether a tile follows from the position alone.
    pub(crate) remat: Vec<bool>,
    pub(crate) users: Vec<Vec<Val>>,
    pub(crate) region: Option<Region>,
    /// Whether memory of the group was written since the last barrier.
    pub(crate) dirty: bool,
}

/// Returns a kernel without tiles that computes the same.
pub fn distribute(f: &Func, caps: &Caps) -> Result<Func> {
    let plan = Plan::new(f, caps)?;
    let mut dst = f.like();
    dst.threads = plan.threads;
    dst.subgroup = plan.subgroup;

    let mut users = vec![Vec::new(); f.len()];
    f.walk(Blk::ENTRY, &mut |v| {
        for a in f.args(v) {
            users[a.idx()].push(v);
        }
    });
    let mut pass = Tiles {
        src: f,
        plan,
        b: Builder::on(dst, Blk::ENTRY),
        map: vec![Val::NONE; f.len()],
        homes: FxHashMap::default(),
        remat: vec![false; f.len()],
        users,
        region: None,
        dirty: false,
    };
    for k in 0..f.params.len() {
        pass.map[k] = Val(k as u32);
    }
    pass.block(Blk::ENTRY)?;
    pass.flush()?;

    Ok(pass.b.finish())
}

impl Tiles<'_> {
    /// Returns the new name of a scalar.
    pub(crate) fn one(&mut self, v: Val) -> Val {
        if let Some(bits) = self.src.bits(v) {
            return self.b.bits(self.src.ty(v), bits);
        }
        debug_assert!(self.map[v.idx()] != Val::NONE, "%{} has no copy", v.0);

        self.map[v.idx()]
    }

    pub(crate) fn int(&mut self, v: u32) -> Val {
        self.b.int(Ty::I32, i64::from(v))
    }

    pub(crate) fn block(&mut self, b: Blk) -> Result<()> {
        let src = self.src;
        for &v in &src.block(b).insts {
            let inst = src.inst(v);
            if inst.op == Op::Yield {
                break;
            }
            let tiled = inst.ty.is_tile() || src.args(v).iter().any(|&a| src.ty(a).is_tile());
            if inst.op.has(Class::FLOW) {
                self.flush()?;
                self.flow(v)?;
            } else if tiled {
                self.tile(v)?;
            } else {
                self.scalar(v)?;
            }
        }

        self.flush()
    }

    /// Copies an instruction on scalars or vectors, which the whole group shares.
    pub(crate) fn scalar(&mut self, v: Val) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);
        let pending = |r: &Region, a: &Val| r.items.contains(a);
        let waits =
            (self.region.as_ref()).is_some_and(|r| src.args(v).iter().any(|a| pending(r, a)));
        let memory = inst.op.has(Class::READ) || inst.op.has(Class::WRITE);
        if waits || memory && self.conflicts(v) {
            self.flush()?;
        }
        if memory {
            self.settle(v);
        }

        let args: Vec<Val> = src.args(v).iter().map(|&a| self.one(a)).collect();
        let mut new = self.b.func_mut().make(inst.op, inst.ty, &args);
        (new.flags, new.sub) = (inst.flags, inst.sub);
        if args.len() <= 2 {
            new = new.with_imm(inst.imm());
        }
        let once = inst.op.has(Class::WRITE) && !matches!(inst.op, Op::Barrier | Op::Assume);
        if self.plan.threads == 1 || !once {
            self.map[v.idx()] = self.b.push(new);
            return Ok(());
        }

        // One thread acts for the group.
        let lid = self.lane_id();
        let zero = self.int(0);
        let first = self.b.binary(Op::Eq, lid, zero);
        let used = !self.users[v.idx()].is_empty();
        if !used {
            self.b.branch(
                first,
                |b| {
                    b.push(new);
                    vec![]
                },
                |_| vec![],
            );
        } else {
            let elem = inst.ty.elem();
            let slot = self.alloc(Space::Shared, elem, 1);
            self.b.branch(
                first,
                |b| {
                    let old = b.push(new);
                    b.store(slot, zero, old);
                    vec![]
                },
                |_| vec![],
            );
            self.barrier();
            self.map[v.idx()] = self.b.load(inst.ty, slot, zero);
        }
        self.dirty = true;

        Ok(())
    }

    /// Adds an operation on tiles to the region that it fits in.
    pub(crate) fn tile(&mut self, v: Val) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);
        if inst.op.has(Class::PURE) && self.is_remat(v) {
            self.remat[v.idx()] = true;
            return Ok(());
        }

        // The shape that the operation runs over.
        let ty = match inst.op {
            Op::Reduce if inst.ty.is_scalar() => src.ty(args[0]),
            Op::Store | Op::StoreMask => src.ty(args[2]),
            _ => inst.ty,
        };
        let far = (args.iter()).any(|&a| self.is_far(v, a) && self.in_region(a));
        let other = (self.region.as_ref()).is_some_and(|r| !self.same_parts(r.ty, ty));
        let memory = inst.op.has(Class::READ) || inst.op.has(Class::WRITE);
        // A sum that this region computes is ready at its end.
        let waits = args
            .iter()
            .any(|&a| !src.ty(a).is_tile() && self.in_region(a));
        let nested = args.iter().any(|&a| self.remat_waits(a));
        if far || other || waits || nested || inst.op == Op::Scan || memory && self.conflicts(v) {
            self.flush()?;
        }
        if memory {
            self.settle(v);
        }
        if inst.op == Op::Scan {
            return self.scan(v);
        }
        self.region
            .get_or_insert_with(|| Region {
                ty,
                items: Vec::new(),
            })
            .items
            .push(v);

        Ok(())
    }

    pub(crate) fn in_region(&self, v: Val) -> bool {
        self.region.as_ref().is_some_and(|r| r.items.contains(&v))
    }

    /// Returns whether a tile that is computed again needs a sum of the region.
    pub(crate) fn remat_waits(&self, v: Val) -> bool {
        if self.region.is_none() || !self.remat[v.idx()] {
            return false;
        }
        let src = self.src;
        src.args(v)
            .iter()
            .any(|&a| !src.ty(a).is_tile() && self.in_region(a) || self.remat_waits(a))
    }

    /// Returns whether a tile costs little to compute again from scalars.
    pub(crate) fn is_remat(&self, v: Val) -> bool {
        let src = self.src;
        let inst = src.inst(v);
        let cheap = match inst.op {
            Op::Splat | Op::Iota | Op::Broadcast | Op::Permute => true,
            op => op.has(Class::ELEM) && crate::cost(op) <= 3,
        };

        cheap
            && src.args(v).iter().all(|&a| {
                !src.ty(a).is_tile() || self.remat[a.idx()] || src.inst(a).op == Op::Const
            })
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
        self.plan.parts(self.src.shape(a)) == self.plan.parts(self.src.shape(b))
    }

    /// Returns whether an access has to wait for the accesses of the region.
    pub(crate) fn conflicts(&self, v: Val) -> bool {
        let Some(region) = &self.region else {
            return false;
        };
        let src = self.src;
        let new = src.inst(v);
        if new.op == Op::Barrier {
            return true;
        }
        if new.op == Op::Assume {
            return false;
        }
        region.items.iter().any(|&old| {
            let op = src.inst(old).op;
            let memory = op.has(Class::READ) || op.has(Class::WRITE);
            if !memory || !op.has(Class::WRITE) && !new.op.has(Class::WRITE) {
                return false;
            }
            let (a, b) = (src.args(old), src.args(v));
            match alias(src, a[0], b[0]) {
                Alias::No => false,
                // Each part touches its own elements, in the order of the program.
                Alias::Must => a[1] != b[1] || !self.is_distinct(a[1]),
                Alias::May => true,
            }
        })
    }

    /// Makes earlier writes of the group visible, if this access may need them.
    pub(crate) fn settle(&mut self, v: Val) {
        let global = !matches!(self.src.inst(v).op, Op::Assume | Op::Barrier);
        if global && self.dirty && self.src.inst(v).op.has(Class::READ) {
            self.barrier();
        }
    }

    pub(crate) fn is_distinct(&self, index: Val) -> bool {
        let src = self.src;
        let Some(s) = strides(src, index) else {
            return false;
        };
        let dims = src.shape(src.ty(index)).dims();
        let mut reach = 0;
        for (k, &d) in dims.iter().enumerate().rev().filter(|(_, d)| **d > 1) {
            if s[k].abs() <= reach {
                return false;
            }
            reach += s[k].abs() * i64::from(d - 1);
        }

        true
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

    pub(crate) fn barrier(&mut self) {
        if self.plan.threads > 1 {
            self.b.push(Inst::new(Op::Barrier, Ty::VOID, &[]));
        }
        self.dirty = false;
    }

    pub(crate) fn lane_id(&mut self) -> Val {
        self.b.push(Inst::new(Op::LocalId, Ty::I32, &[]))
    }

    /// Returns one value for each part of a tile, or the one of a scalar.
    pub(crate) fn copies(&mut self, v: Val) -> Vec<Val> {
        let ty = self.src.ty(v);
        if !ty.is_tile() {
            return vec![self.one(v)];
        }
        if let Some(copies) = self.homes.get(&v).and_then(|h| h.copies.clone()) {
            return copies;
        }

        self.parts_of(ty)
            .iter()
            .map(|pos| self.eval(v, pos, &mut FxHashMap::default()))
            .collect()
    }

    /// Returns the parts of all values, which a loop or condition carries.
    pub(crate) fn spread(&mut self, vals: &[Val]) -> Result<Vec<Val>> {
        let out: Vec<Val> = vals.iter().flat_map(|&v| self.copies(v)).collect();
        if out.len() > CARRIED {
            return Err(unsupported(
                "a loop or condition carries tiles that are too large together",
            ));
        }

        Ok(out)
    }

    /// Notes the parts of values that a block takes or an instruction gives.
    pub(crate) fn gather(&mut self, old: impl Iterator<Item = Val>, new: &[Val]) {
        let mut at = 0;
        for v in old {
            let ty = self.src.ty(v);
            if ty.is_tile() {
                let n = self.plan.parts(self.src.shape(ty)).len();
                let home = Home {
                    copies: Some(new[at..at + n].to_vec()),
                    buf: None,
                };
                self.homes.insert(v, home);
                at += n;
                self.buffer_if_far(v);
            } else {
                self.map[v.idx()] = new[at];
                at += 1;
            }
        }
    }

    /// Writes a tile that only has copies to memory, if a user needs it there.
    pub(crate) fn buffer_if_far(&mut self, v: Val) {
        if !self.users[v.idx()].iter().any(|&u| self.is_far(u, v)) {
            return;
        }
        let ty = self.src.ty(v);
        let copies = self.copies(v);
        let buf = self.alloc(Space::Shared, ty.elem(), self.src.count(ty));
        for (pos, c) in self.parts_of(ty).iter().zip(copies) {
            self.put(buf, pos, c);
        }
        self.dirty = true;
        self.homes.entry(v).or_default().buf = Some(buf);
    }

    /// Returns what a block gives, with tiles in parts.
    pub(crate) fn ends(&mut self, b: Blk) -> Result<Vec<Val>> {
        let src = self.src;
        let end = src.terminator(b).expect("verified");

        self.spread(src.args(end))
    }

    pub(crate) fn flow(&mut self, v: Val) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);
        let args = src.args(v);
        let out = match inst.op {
            Op::Loop => {
                let bounds = [0, 1, 2].map(|k| self.one(args[k]));
                let init = self.spread(&args[3..])?;
                let mut params = src.block(inst.body()).params();
                let counter = params.next().expect("a loop has a counter");
                let (open, i, carried) = self.b.open(bounds, &init);
                self.map[counter.idx()] = i;
                // Memory of the last iteration may still be on its way.
                let dirty = std::mem::replace(&mut self.dirty, self.plan.threads > 1);
                self.gather(params, &carried);
                self.block(inst.body())?;
                self.dirty |= dirty;
                let ends = self.ends(inst.body())?;
                let out = self.b.close(open, &ends);
                let owner = self.last();
                self.b.func_mut().inst_mut(owner).flags = inst.flags;
                out
            }
            Op::Repeat => {
                let init = self.spread(args)?;
                let types: Vec<Ty> = init.iter().map(|&v| self.b.ty(v)).collect();
                let inner = self.b.func_mut().add_block(&types);
                let carried: Vec<Val> = self.b.func().block(inner).params().collect();
                let outer = self.b.enter(inner);
                self.dirty = self.plan.threads > 1;
                self.gather(src.block(inst.body()).params(), &carried);
                self.block(inst.body())?;
                let ends = self.ends(inst.body())?;
                self.b.ret(&ends);
                self.b.enter(outer);
                let f = self.b.func_mut();
                let new = f.push_flow(outer, Op::Repeat, &init, &[inner], &types);
                f.results(new).collect()
            }
            _ => {
                let cond = self.one(args[0]);
                let f = self.b.func_mut();
                let arms = [f.add_block(&[]), f.add_block(&[])];
                let mut types = Vec::new();
                let outer = self.b.block();
                let before = self.dirty;
                let mut after = before;
                for (new, old) in arms.into_iter().zip(inst.arms()) {
                    self.b.enter(new);
                    self.dirty = before;
                    self.block(old)?;
                    let ends = self.ends(old)?;
                    types = ends.iter().map(|&v| self.b.ty(v)).collect();
                    self.b.ret(&ends);
                    after |= self.dirty;
                }
                self.dirty = after;
                self.b.enter(outer);
                let f = self.b.func_mut();
                let new = f.push_flow(outer, Op::If, &[cond], &arms, &types);
                f.results(new).collect()
            }
        };
        self.gather(src.results(v), &out);

        Ok(())
    }

    /// Returns the last instruction of the current block.
    pub(crate) fn last(&self) -> Val {
        let block = self.b.func().block(self.b.block());
        *block.insts.last().expect("something was added")
    }
}

/// Returns an error that names what a device cannot do.
pub(crate) fn unsupported(what: impl std::fmt::Display) -> Error {
    Error::new(format!("unsupported: {what}"))
}
