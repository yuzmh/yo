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

use yo_ana::{Alias, alias};
use yo_yl::{Blk, Class, Flags, Func, Inst, Op, Scalar, Space, Ty, Val};

use crate::simp::Rewriter;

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

        let mut all = Vec::new();
        let mut waits = false;

        for &at in &src.block(body).insts {
            let mut add = |v: Val, top: bool| match src.inst(v).op {
                Op::Barrier => waits = true,
                Op::Assume => {}
                op if op.has(Class::READ) || op.has(Class::WRITE) => all.push((v, top)),
                _ => {}
            };
            add(at, true);

            for b in src.inst(at).blocks() {
                src.walk(b, &mut |v| add(v, false));
            }
        }

        // Tiles stay where they are, as a loop cannot carry large ones.
        let fits = |v: Val| !data(src, v).is_tile() && self.live[v.idx()];

        for &(at, _) in all.iter().filter(|(at, top)| *top && fits(*at)) {
            let args = src.args(at);
            let steady = !waits || self.is_steady(args[0]);

            if !steady || !args.iter().take(2).all(|&a| is_outside(src, body, a)) {
                continue;
            }

            match src.inst(at).op {
                Op::Load | Op::LoadMask => {
                    let mask = args.get(2).is_none_or(|&m| is_outside(src, body, m));
                    let writes = |a: &&Access| src.inst(a.0).op.has(Class::WRITE);

                    if mask && all.iter().filter(writes).all(|a| is_apart(src, a.0, at)) {
                        out.loads.push(at);
                    }
                }

                Op::Store if out.slots.len() < SLOTS => out.slots.extend(slot(src, &all, at)),
                _ => {}
            }
        }

        // A place with several stores was found several times.
        let mut k = 0;

        while k < out.slots.len() {
            let is_same = |s: &Slot| (s.ptr, s.index) == (out.slots[k].ptr, out.slots[k].index);

            if out.slots[..k].iter().any(is_same) {
                out.slots.remove(k);
            } else {
                k += 1;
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

/// Returns whether two accesses of a kernel certainly lead to different elements.
fn is_apart(f: &Func, a: Val, b: Val) -> bool {
    let (p, q) = (f.args(a), f.args(b));

    match alias(f, p[0], q[0]) {
        Alias::No => true,
        Alias::May => false,
        Alias::Must => are_apart(f, (p[1], data(f, a)), (q[1], data(f, b)), |_| None),
    }
}

/// Returns whether two accesses through one pointer lead to different elements. Each is
/// an index and the type of the data. `range` tells the least and greatest value of an
/// index, if it is known.
///
/// Indices that differ by a constant lead to different places even if their sums wrap,
/// since an index that is used is not negative, and the constants are small.
pub(crate) fn are_apart(
    f: &Func,
    a: (Val, Ty),
    b: (Val, Ty),
    range: impl Fn(Val) -> Option<(i64, i64)>,
) -> bool {
    if a.1.elem().bits() != b.1.elem().bits() || a.1.is_scalable() || b.1.is_scalable() {
        return false;
    }

    // How many elements follow the index.
    let more = |(index, ty): (Val, Ty)| {
        if f.ty(index).is_scalar() {
            i64::from(ty.lanes()) - 1
        } else {
            0
        }
    };
    let (more_a, more_b) = (more(a), more(b));

    let (base_a, at_a) = split(f, a.0);
    let (base_b, at_b) = split(f, b.0);
    let scalar = f.ty(a.0).is_scalar() && f.ty(b.0).is_scalar();

    if scalar && base_a == base_b {
        let gap = at_a.saturating_sub(at_b);

        return gap.abs() < 1 << 30 && (gap > more_b || -gap > more_a);
    }

    match (range(a.0), range(b.0)) {
        (Some(a), Some(b)) => a.1 + more_a < b.0 || b.1 + more_b < a.0,
        _ => false,
    }
}

/// Splits an index into a value and a constant that is added to it.
fn split(f: &Func, mut v: Val) -> (Val, i64) {
    let elem = f.ty(v).elem();
    let shift = 64 - elem.bits();
    let signed = |bits: u64| (bits as i64) << shift >> shift;
    let mut sum = 0i64;

    loop {
        if let Some(bits) = f.bits(v) {
            return (Val::NONE, sum.wrapping_add(signed(bits)));
        }

        let inst = f.inst(v);
        let adds = inst.op == Op::Add || inst.op == Op::Or && inst.flags.has(Flags::DISJOINT);

        let Some(bits) = adds.then(|| f.bits(f.args(v)[1])).flatten() else {
            return (v, sum);
        };

        sum = sum.wrapping_add(signed(bits));
        v = f.args(v)[0];
    }
}

/// Returns the type of what an access reads or writes.
fn data(f: &Func, v: Val) -> Ty {
    match f.inst(v).op {
        Op::Load | Op::LoadMask => f.ty(v),
        _ => f.ty(f.args(v)[2]),
    }
}

/// Returns whether a value is known before the loop with this body starts.
fn is_outside(f: &Func, body: Blk, v: Val) -> bool {
    let mut inside = false;

    let takes = |b: Blk| f.block(b).params().any(|p| p == v);

    f.walk(body, &mut |at| {
        inside |= at == v || f.results(at).any(|r| r == v);
        inside |= f.inst(at).blocks().any(takes);
    });

    !inside && !takes(body)
}
