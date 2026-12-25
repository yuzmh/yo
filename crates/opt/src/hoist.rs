//! Places in memory that a loop returns to in every iteration.
//!
//! If a loop only reads such a place, one load before the loop is enough. If the loop also
//! writes it, the value stays in a register, which the loop carries, and one store follows
//! the loop.
//!
//! Only accesses that every iteration makes count, so a loop that runs at all makes the
//! same ones. For a loop that may not run, both the load and the store are masked by its
//! first comparison. Other grid points cannot see the difference: touching memory that
//! another one writes would be a race. Threads of the group may write it before a barrier,
//! so a barrier in the loop allows this only for memory of the thread, or memory that is
//! never written.

use std::cell::LazyCell;

use rustc_hash::FxHashSet;
use yo_yl::{Blk, Func, Inst, Op, Scalar, Space, Ty, Val};

use crate::{
    access::{access, data, is_apart},
    simp::Rewriter,
};

/// The most places that a loop keeps in registers.
const SLOTS: usize = 8;

/// The most values that a loop carries.
const CARRIED: usize = 64;

/// A place that a loop keeps in a register.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slot {
    /// The pointer and the index in the old kernel.
    pub(crate) ptr: Val,
    pub(crate) index: Val,

    /// The type of the value.
    pub(crate) ty: Ty,

    /// Whether the loop needs what the place held before.
    pub(crate) reads: bool,

    /// What the place holds now.
    pub(crate) now: Val,
}

/// What a loop does in the same place in each iteration.
#[derive(Default)]
pub(crate) struct Still {
    /// Loads of memory that the loop does not write.
    loads: Vec<Val>,

    /// Places that it writes.
    pub(crate) slots: Vec<Slot>,
}

impl Still {
    /// Returns whether the loop has no such place.
    pub(crate) fn is_empty(&self) -> bool {
        self.loads.is_empty() && self.slots.is_empty()
    }
}

/// An access in a loop, and whether every iteration makes it.
type Access = (Val, bool);

impl Rewriter<'_> {
    /// Finds the places that a loop of the old kernel returns to.
    pub(crate) fn still(&self, v: Val) -> Still {
        let src = self.src;
        let body = src.inst(v).body();
        let mut out = Still::default();

        let (mut all, mut writes) = (Vec::new(), Vec::new());
        let mut waits = false;

        for &at in &src.block(body).insts {
            let mut add = |v: Val, top: bool| {
                waits |= src.inst(v).op == Op::Barrier;

                let Some((_, is_write)) = access(src, v) else {
                    return;
                };

                all.push((v, top));

                if is_write {
                    writes.push(v);
                }
            };
            add(at, true);

            for b in src.inst(at).blocks() {
                src.walk(b, &mut |v| add(v, false));
            }
        }

        // Few loops have an access that asks for these.
        let inside = LazyCell::new(|| inside(src, body));

        // Tiles stay where they are, as a loop cannot carry large ones.
        let fits = |v: Val| !data(src, v).is_tile() && self.live[v.idx()];

        for &(at, _) in all.iter().filter(|(at, top)| *top && fits(*at)) {
            let args = src.args(at);
            let steady = !waits || self.is_steady(args[0]);

            if !steady || args[..2].iter().any(|a| inside.contains(a)) {
                continue;
            }

            match src.inst(at).op {
                Op::Load | Op::LoadMask => {
                    let mask = args.get(2).is_none_or(|m| !inside.contains(m));

                    if mask && writes.iter().all(|&w| is_apart(src, w, at)) {
                        out.loads.push(at);
                    }
                }

                Op::Store if out.slots.len() < SLOTS => {
                    // Several stores may go to one place.
                    let is_known = |s: &Slot| [s.ptr, s.index] == args[..2];

                    if !out.slots.iter().any(is_known) {
                        out.slots.extend(slot(src, &all, at));
                    }
                }

                _ => {}
            }
        }

        if src.args(v).len() + out.slots.len() > CARRIED {
            out.slots.clear();
        }

        out
    }

    /// Reads all places before a loop that runs if `runs` is true. Returns the loads and
    /// what they give, for [`expect`](Self::expect).
    pub(crate) fn fetch(&mut self, still: &mut Still, runs: Val) -> Vec<(Inst, Val)> {
        let loads = still.loads.iter().map(|&v| {
            let inst = self.copy(v);

            (inst, self.fetch_one(inst, runs))
        });
        let loads = loads.collect();

        for slot in &mut still.slots {
            slot.now = if slot.reads {
                let (ptr, index) = (self.get(slot.ptr), self.get(slot.index));

                self.fetch_one(Inst::new(Op::Load, slot.ty, &[ptr, index]), runs)
            } else {
                self.constant(slot.ty, 0)
            };
        }

        loads
    }

    /// Emits a load, or one that gives zero if `runs` is false.
    fn fetch_one(&mut self, inst: Inst, runs: Val) -> Val {
        if let Some(known) = self.known(&inst) {
            return known;
        }

        if self.dst.bits(runs) == Some(1) {
            return self.read(inst);
        }

        let args = self.dst.inst_args(&inst);
        let (ptr, index, mask) = (args[0], args[1], args.get(2).copied());
        let mut runs = self.spread(runs, inst.ty);

        if let Some(mask) = mask {
            runs = self.emit(Inst::new(Op::And, self.dst.ty(mask), &[mask, runs]), 0);
        }

        self.read(Inst::new(Op::LoadMask, inst.ty, &[ptr, index, runs]).with_flags(inst.flags))
    }

    /// Tells the body of a loop, which is open, what its loads give.
    pub(crate) fn expect(&mut self, loads: &[(Inst, Val)]) {
        for &(inst, v) in loads {
            let ptr = self.dst.inst_args(&inst)[0];
            let state = self.state(ptr);

            self.note(self.depth(), (inst, state), v);
        }
    }

    /// Writes the final value of a place after a loop that ran if `runs` is true.
    pub(crate) fn put(&mut self, slot: &Slot, value: Val, runs: Val) {
        let (ptr, index) = (self.get(slot.ptr), self.get(slot.index));
        let mask = self.spread(runs, slot.ty);
        let args = [ptr, index, value, mask];
        let inst = self.dst.make(Op::StoreMask, Ty::VOID, &args);

        self.uses[value.idx()] += 1;
        self.store(inst);
    }

    /// Returns the open place that an access of the old kernel leads to.
    pub(crate) fn slot(&mut self, v: Val) -> Option<&mut Slot> {
        let src = self.src;
        let args = src.args(v);

        if !matches!(src.inst(v).op, Op::Load | Op::Store) {
            return None;
        }

        (self.memory.slots.iter_mut()).find(|s| (s.ptr, s.index) == (args[0], args[1]))
    }

    /// Returns a Boolean for each lane of a type.
    fn spread(&mut self, cond: Val, ty: Ty) -> Val {
        if ty.is_scalar() {
            return cond;
        }

        self.emit(Inst::new(Op::Splat, ty.with(Scalar::BOOL), &[cond]), 0)
    }

    /// Returns whether a barrier changes nothing in the memory behind an old pointer.
    fn is_steady(&self, ptr: Val) -> bool {
        let is_private = self.src.ty(ptr).elem().space() == Some(Space::Private);

        is_private || self.memory.is_fixed(ptr)
    }
}

/// Returns the place that a store of a loop writes, if everything else in the loop uses it
/// in the same way or leads elsewhere.
fn slot(f: &Func, all: &[Access], store: Val) -> Option<Slot> {
    let place = f.args(store);
    let ty = data(f, store);
    let mut first = None;

    for &(at, top) in all {
        let args = f.args(at);
        let plain = matches!(f.inst(at).op, Op::Load | Op::Store);

        if plain && args[..2] == place[..2] {
            if !top || data(f, at) != ty {
                return None;
            }

            first.get_or_insert(f.inst(at).op);
        } else if !is_apart(f, at, store) {
            return None;
        }
    }

    Some(Slot {
        ptr: place[0],
        index: place[1],
        ty,
        reads: first == Some(Op::Load),
        now: Val::NONE,
    })
}

/// Returns the values that a block gives in each run: those of its instructions, and the
/// parameters and results of the blocks inside.
fn inside(f: &Func, body: Blk) -> FxHashSet<Val> {
    let mut out: FxHashSet<Val> = f.block(body).params().collect();

    f.walk(body, &mut |v| {
        out.insert(v);
        out.extend(f.results(v));

        for b in f.inst(v).blocks() {
            out.extend(f.block(b).params());
        }
    });

    out
}
