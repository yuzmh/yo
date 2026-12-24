//! Reads and writes in a sweep.
//!
//! The memory behind each pointer has a state, which is a number. A write gives a
//! new state to every pointer that may lead to the same memory. Loads are numbered
//! with the state that they read, so an equal load in the same state has the same
//! value, and a store tells what a load after it would give.

use yo_ana::{Alias, alias, strides};
use yo_yl::{Class, Inst, Op, Ty, Val};

use crate::simplify::Rewriter;

impl Rewriter<'_> {
    /// Copies an instruction that reads or writes.
    pub(crate) fn memory(&mut self, v: Val) {
        let inst = self.copy(v);

        match inst.op {
            Op::Assume => self.promise(inst),
            Op::Load | Op::LoadMask => self.load(v, inst),
            Op::Store | Op::StoreMask => self.store(inst),

            _ => {
                let args = self.dst.inst_args(&inst);
                let ptr = args.first().copied().unwrap_or(Val::NONE);

                self.written(ptr);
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

        let key = (inst, self.state(ptr));

        if let Some(&old) = self.numbers.get(&key) {
            self.stats.loads += 1;
            return self.set(v, old);
        }

        let new = self.keep(inst);
        self.note(self.depth(), key, new);
        self.set(v, new);
    }

    /// Appends a store, unless it changes nothing.
    fn store(&mut self, mut inst: Inst) {
        let args = self.dst.inst_args(&inst);
        let (ptr, index, value) = (args[0], args[1], args[2]);
        let mask = args.get(3).and_then(|&m| self.dst.bits(m));

        if mask == Some(0) {
            return;
        }

        // Writing back what was read changes nothing.
        let read = Inst::new(Op::Load, self.dst.ty(value), &[ptr, index]);
        let key = (read, self.state(ptr));

        if self.numbers.get(&key) == Some(&value) {
            self.stats.loads += 1;
            return;
        }

        let is_full = inst.op == Op::Store || mask == Some(1);

        if is_full {
            inst = Inst::new(Op::Store, Ty::VOID, &[ptr, index, value]);
        }

        self.written(ptr);
        self.keep(inst);

        if is_full && self.is_distinct(index) {
            let key = (read, self.state(ptr));
            self.note(self.depth(), key, value);
        }
    }

    /// Forgets memory that a loop or condition of the old kernel writes.
    pub(crate) fn clobber(&mut self, flow: Val) {
        let src = self.src;

        for b in src.inst(flow).blocks() {
            src.walk(b, &mut |v| {
                if !src.inst(v).op.has(Class::WRITE) {
                    return;
                }

                // A barrier has no pointer, and memory that is reserved inside of
                // the loop has no copy yet.
                let ptr = src.args(v).first();
                let new = ptr.map_or(Val::NONE, |p| self.map[p.idx()]);

                self.written(new);
            });
        }
    }

    /// Returns the state of the memory behind a pointer.
    fn state(&mut self, ptr: Val) -> u32 {
        *self.epochs.entry(ptr).or_insert_with(|| {
            self.epoch += 1;
            self.epoch
        })
    }

    /// Notes that memory behind a pointer changed, or any if it is `NONE`.
    fn written(&mut self, ptr: Val) {
        self.epoch += 1;

        for (&p, state) in &mut self.epochs {
            if ptr == Val::NONE || alias(&self.dst, p, ptr) != Alias::No {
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

        let Some(strides) = strides(&self.dst, index) else {
            return false;
        };

        let lanes = [ty.lanes()];
        let dims = if ty.is_tile() {
            self.dst.shape(ty).dims()
        } else {
            &lanes
        };

        // Each dimension steps over everything that the inner ones reach.
        let mut reach = 0;

        for (&d, s) in dims.iter().zip(strides).rev().filter(|(d, _)| **d > 1) {
            let step = s.abs();

            if step <= reach {
                return false;
            }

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
