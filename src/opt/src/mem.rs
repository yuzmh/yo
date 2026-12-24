//! Reads and writes in a sweep.
//!
//! The memory behind each pointer has a state, which is a number. A write gives a
//! new state to every pointer that may lead to the same memory. Loads are numbered
//! with the state that they read, so an equal load in the same state has the same
//! value, and a store tells what a load after it would give. A store remembers the state
//! before, so that a load of another element finds what is known from there.
//!
//! A store that nothing reads before another one to the same place is removed. `hoist`
//! moves accesses out of loops.

use rustc_hash::FxHashMap;
use yo_ana::{Alias, alias, strides};
use yo_yl::{Blk, Class, Func, Inst, Op, Space, Ty, Val};

use crate::{
    hoist::{Slot, are_apart},
    simp::Rewriter,
};

/// How many writes to other elements a load looks past.
const PAST: usize = 32;

/// What a sweep knows about memory besides the states.
pub(crate) struct Memory {
    /// Whether nothing in the kernel writes the memory behind each parameter. Then other
    /// grid points do not either, as that would be a race.
    fixed: Vec<bool>,

    /// Pointers that the group may have written through since the last barrier.
    pub(crate) dirty: Vec<Val>,

    /// For the state that a write left, the state before it, and what it wrote through
    /// the same pointer, as an index and the type of the data.
    past: FxHashMap<u32, (u32, (Val, Ty))>,

    /// The places that open loops keep in registers.
    pub(crate) slots: Vec<Slot>,

    /// The stores of the current block that nothing read yet: the store, the pointer, the
    /// index and the type of the data.
    pub(crate) unread: Vec<(Val, Val, Val, Ty)>,
}

impl Memory {
    /// Looks at the memory of a kernel.
    pub(crate) fn new(f: &Func) -> Self {
        let mut fixed = vec![true; f.params.len()];

        f.walk(Blk::ENTRY, &mut |v| {
            if !writes(f, v) {
                return;
            }

            for (k, fixed) in fixed.iter_mut().enumerate() {
                *fixed &= alias(f, Val(k as u32), f.args(v)[0]) == Alias::No;
            }
        });

        Self {
            fixed,
            dirty: Vec::new(),
            past: FxHashMap::default(),
            slots: Vec::new(),
            unread: Vec::new(),
        }
    }

    /// Returns whether the memory behind a pointer never changes. Parameters have the same
    /// name in both kernels.
    pub(crate) fn is_fixed(&self, ptr: Val) -> bool {
        self.fixed.get(ptr.idx()) == Some(&true)
    }
}

/// Returns whether an instruction writes through a pointer.
fn writes(f: &Func, v: Val) -> bool {
    let op = f.inst(v).op;

    op.has(Class::WRITE) && !matches!(op, Op::Assume | Op::Barrier)
}

impl Rewriter<'_> {
    /// Copies an instruction that reads or writes.
    pub(crate) fn memory(&mut self, v: Val) {
        let src = self.src;

        // A loop keeps this place in a register.
        if let Some(now) = self.slot(v).map(|s| s.now) {
            if src.inst(v).op == Op::Load {
                self.set(v, now);
            } else {
                let value = self.get(src.args(v)[2]);
                self.slot(v).expect("it was there").now = value;
            }

            self.stats.loads += 1;
            return;
        }

        let inst = self.copy(v);

        match inst.op {
            Op::Assume => self.promise(inst),
            Op::Load | Op::LoadMask => self.load(v, inst),
            Op::Store | Op::StoreMask => self.store(inst),

            Op::Barrier => {
                let f = &self.dst;
                let space = |p: Val| f.ty(p).elem().space();
                self.memory
                    .unread
                    .retain(|s| space(s.1) == Some(Space::Private));

                self.fence();
                self.memory.dirty.clear();
                self.keep(inst);
            }

            _ => {
                let args = self.dst.inst_args(&inst);
                let (ptr, index) = (args[0], args[1]);
                let ty = self.dst.ty(args[2]);

                self.reads(ptr, index, ty);
                self.written(ptr, None);

                let new = self.keep(inst);
                self.set(v, new);
            }
        }
    }

    /// Appends an `Assume`, unless it says nothing.
    fn promise(&mut self, inst: Inst) {
        let cond = self.dst.inst_args(&inst)[0];

        if self.dst.bits(cond) == Some(1) {
            return;
        }

        // What moves out of a loop must not rely on facts from inside.
        if !self.frames[self.depth()].is_loop {
            self.assume(cond, true);
        }

        self.keep(inst);
    }

    /// Finds what a load gives, or appends it.
    fn load(&mut self, v: Val, mut inst: Inst) {
        let args = self.dst.inst_args(&inst);
        let (ptr, index) = (args[0], args[1]);
        let mask = args.get(2).and_then(|&m| self.dst.bits(m));

        if mask == Some(0) {
            let zero = self.constant(inst.ty, 0);
            return self.set(v, zero);
        }

        if mask == Some(1) {
            inst = Inst::new(Op::Load, inst.ty, &[ptr, index]).with_flags(inst.flags);
        }

        if let Some(old) = self.known(&inst) {
            self.stats.loads += 1;
            return self.set(v, old);
        }

        let new = self.read(inst);
        self.set(v, new);
    }

    /// Appends a load.
    pub(crate) fn read(&mut self, inst: Inst) -> Val {
        let args = self.dst.inst_args(&inst);
        let (ptr, index) = (args[0], args[1]);

        self.reads(ptr, index, inst.ty);
        let key = (inst, self.state(ptr));
        let new = self.keep(inst);
        self.note(self.depth(), key, new);

        new
    }

    /// Returns what a load gives, if that is known. It looks past writes to other elements.
    pub(crate) fn known(&mut self, inst: &Inst) -> Option<Val> {
        let args = self.dst.inst_args(inst);
        let (ptr, index) = (args[0], args[1]);
        let mut state = self.state(ptr);

        for _ in 0..PAST {
            if let Some(&old) = self.numbers.get(&(*inst, state)) {
                return Some(old);
            }

            let &(before, wrote) = self.memory.past.get(&state)?;

            if !self.are_apart(wrote, (index, inst.ty)) {
                return None;
            }

            state = before;
        }

        None
    }

    /// Returns whether two accesses through one pointer lead to different elements. Each
    /// is an index and the type of the data.
    fn are_apart(&self, a: (Val, Ty), b: (Val, Ty)) -> bool {
        are_apart(&self.dst, a, b, |v| {
            let fact = &self.facts[v.idx()];

            Some((fact.smin, fact.smax))
        })
    }

    /// Notes that something may read elements, so that earlier stores to them have to stay.
    fn reads(&mut self, ptr: Val, index: Val, ty: Ty) {
        let mut unread = std::mem::take(&mut self.memory.unread);

        unread.retain(|&(_, p, at, wrote)| match alias(&self.dst, p, ptr) {
            Alias::No => true,
            Alias::Must => self.are_apart((at, wrote), (index, ty)),
            Alias::May => false,
        });

        self.memory.unread = unread;
    }

    /// Appends a store, unless it changes nothing.
    pub(crate) fn store(&mut self, mut inst: Inst) {
        let args = self.dst.inst_args(&inst);
        let (ptr, index, value) = (args[0], args[1], args[2]);
        let mask = args.get(3).and_then(|&m| self.dst.bits(m));

        if mask == Some(0) {
            return;
        }

        // Writing back what was read changes nothing.
        let ty = self.dst.ty(value);
        let read = Inst::new(Op::Load, ty, &[ptr, index]);

        if self.known(&read) == Some(value) {
            self.stats.loads += 1;
            return;
        }

        let is_full = inst.op == Op::Store || mask == Some(1);

        if is_full {
            inst = Inst::new(Op::Store, Ty::VOID, &[ptr, index, value]);
            self.overwrite(ptr, index, ty);
        }

        self.written(ptr, Some((index, ty)));
        let new = self.keep(inst);
        self.memory.unread.push((new, ptr, index, ty));

        if is_full && self.is_distinct(index) {
            let key = (read, self.state(ptr));
            self.note(self.depth(), key, value);
        }
    }

    /// Removes stores to a place that is written again before anything reads it.
    fn overwrite(&mut self, ptr: Val, index: Val, ty: Ty) {
        let block = self.here();

        for k in (0..self.memory.unread.len()).rev() {
            let (old, p, at, wrote) = self.memory.unread[k];

            if (p, at, wrote) != (ptr, index, ty) {
                continue;
            }

            let list = self.dst.block_mut(block);

            if let Some(place) = list.iter().rposition(|&v| v == old) {
                list.remove(place);
                self.stats.loads += 1;
            }

            self.memory.unread.remove(k);
        }
    }

    /// Forgets memory that a loop or condition of the old kernel writes.
    pub(crate) fn clobber(&mut self, flow: Val) {
        let src = self.src;
        let mut waits = false;

        for b in src.inst(flow).blocks() {
            src.walk(b, &mut |v| {
                waits |= src.inst(v).op == Op::Barrier;

                if !writes(src, v) {
                    return;
                }

                let ptr = src.args(v)[0];
                let new = self.map[ptr.idx()];

                // Memory that is reserved inside of the loop has no copy yet.
                if new != Val::NONE || src.inst(ptr).op != Op::Alloc {
                    self.written(new, None);
                }
            });
        }

        if waits {
            self.fence();
        }
    }

    /// Returns the state of the memory behind a pointer.
    pub(crate) fn state(&mut self, ptr: Val) -> u32 {
        *self.epochs.entry(ptr).or_insert_with(|| {
            self.epoch += 1;
            self.epoch
        })
    }

    /// Notes that memory behind a pointer changed, or any if it is `NONE`. `what` tells the
    /// index and the type of the data, if only that place changed.
    fn written(&mut self, ptr: Val, what: Option<(Val, Ty)>) {
        if ptr != Val::NONE {
            self.state(ptr);

            if !self.memory.dirty.contains(&ptr) {
                self.memory.dirty.push(ptr);
            }
        }

        let (other, own) = (self.epoch + 1, self.epoch + 2);
        self.epoch = own;

        for (&p, state) in &mut self.epochs {
            let how = if ptr == Val::NONE {
                Alias::May
            } else {
                alias(&self.dst, p, ptr)
            };

            match (how, what) {
                (Alias::No, _) => {}

                (Alias::Must, Some(what)) => {
                    self.memory.past.insert(own, (*state, what));
                    *state = own;
                }

                _ => *state = other,
            }
        }
    }

    /// Notes that other threads may have written memory, which a barrier shows. This is
    /// memory of the group that all of them wrote, or any of the kernel that changes.
    fn fence(&mut self) {
        self.epoch += 1;

        for (&p, state) in &mut self.epochs {
            let changes = match self.dst.ty(p).elem().space() {
                Some(Space::Private) => false,
                Some(Space::Shared) => {
                    let mut dirty = self.memory.dirty.iter();
                    dirty.any(|&q| alias(&self.dst, p, q) != Alias::No)
                }
                _ => !self.memory.is_fixed(p),
            };

            if changes {
                *state = self.epoch;
            }
        }
    }

    /// Returns whether no two elements of an index are equal.
    fn is_distinct(&self, index: Val) -> bool {
        let ty = self.dst.ty(index);

        if ty.is_scalar() {
            return true;
        }

        let strides = strides(&self.dst, index);
        let lanes = [ty.lanes()];
        let dims = if ty.is_tile() {
            self.dst.shape(ty).dims()
        } else {
            &lanes
        };

        // Each dimension steps over everything that the inner ones reach.
        let mut reach = 0;

        for (&d, s) in dims.iter().zip(strides).rev().filter(|(d, _)| **d > 1) {
            let Some(step) = s.map(i64::abs).filter(|&s| s > reach) else {
                return false;
            };

            reach += step * i64::from(d - 1);
        }

        true
    }

    /// Appends an instruction with an effect to the current block.
    fn keep(&mut self, inst: Inst) -> Val {
        let v = self.dst.push(self.here(), inst);
        self.sync();
        self.home[v.idx()] = self.depth() as u16;

        v
    }
}
