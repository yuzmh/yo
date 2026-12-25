//! Copies of kernels with some instructions replaced.
//!
//! A pass that changes few instructions calls [`rebuild`]. One that also adds code
//! around the copy, or copies a block twice, drives a [`Copier`] itself.

use yo_yl::{Blk, Builder, Class, Func, Inst, Op, Ty, Val};

/// Returns a copy of an instruction with other operands, for the function `f`. It must own
/// no block.
pub(crate) fn remake(f: &mut Func, inst: &Inst, args: &[Val]) -> Inst {
    let new = f.make(inst.op, inst.ty, args);
    let new = new.with_flags(inst.flags).with_sub(inst.sub);

    // Longer lists take the place of the immediate.
    if args.len() > 2 {
        return new;
    }

    new.with_imm(inst.imm())
}

/// Copies a kernel while a pass replaces instructions.
pub(crate) struct Copier<'f> {
    /// The kernel that is copied.
    pub src: &'f Func,

    /// The copy so far.
    pub b: Builder,

    /// The new name of each value that has a copy.
    map: Vec<Val>,

    /// Space for the operands of one instruction.
    args: Vec<Val>,
}

/// Decides about each instruction. Returns the value that takes its place, or `None` to
/// copy it. An instruction without a result is dropped with [`Val::NONE`]. A loop or
/// condition is, too, after its results got their names with [`Copier::set`].
pub(crate) type Replace<'a> = &'a mut dyn FnMut(&mut Copier<'_>, Val) -> Option<Val>;

/// Copies a kernel.
pub(crate) fn rebuild(f: &Func, replace: Replace<'_>) -> Func {
    let mut c = Copier::new(f);
    c.block(Blk::ENTRY, replace);

    c.b.finish()
}

impl<'f> Copier<'f> {
    /// Starts a copy that has the parameters and no instructions.
    pub fn new(f: &'f Func) -> Self {
        let mut map = vec![Val::NONE; f.len()];

        for (k, slot) in map.iter_mut().enumerate().take(f.params.len()) {
            *slot = Val(k as u32);
        }

        Self {
            src: f,
            b: Builder::on(f.like(), Blk::ENTRY),
            map,
            args: Vec::new(),
        }
    }

    /// Returns the new name of a value.
    pub fn get(&mut self, v: Val) -> Val {
        match self.src.bits(v) {
            Some(bits) => self.b.bits(self.src.ty(v), bits),
            None => self.map[v.idx()],
        }
    }

    /// Names the copy of a value.
    pub fn set(&mut self, old: Val, new: Val) {
        self.map[old.idx()] = new;
    }

    /// Returns the new names of the operands of an instruction.
    pub fn args(&mut self, v: Val) -> Vec<Val> {
        let src = self.src;

        src.args(v).iter().map(|&a| self.get(a)).collect()
    }

    /// Appends the copy of an instruction with the given operands.
    fn copy(&mut self, v: Val, args: &[Val]) -> Val {
        let new = remake(self.b.func_mut(), self.src.inst(v), args);

        self.b.push(new)
    }

    /// Copies the instructions of a block to the end of the current one. A block may
    /// be copied again, which gives its values other names from then on.
    pub fn block(&mut self, from: Blk, replace: Replace<'_>) {
        let src = self.src;

        for &v in &src.block(from).insts {
            let op = src.inst(v).op;

            if op.has(Class::FLOW) && op != Op::Yield {
                if replace(self, v).is_none() {
                    let args = self.args(v);
                    self.flow(v, &args, replace);
                }

                continue;
            }

            let new = match replace(self, v) {
                Some(new) => new,

                None => {
                    // The list is reused, as most instructions come through here.
                    let mut args = std::mem::take(&mut self.args);
                    args.clear();
                    args.extend(src.args(v).iter().map(|&a| self.get(a)));

                    let new = self.copy(v, &args);
                    self.args = args;

                    new
                }
            };

            self.map[v.idx()] = new;
        }
    }

    /// Copies a loop or condition with its blocks, and gives it other operands.
    pub fn flow(&mut self, v: Val, args: &[Val], replace: Replace<'_>) {
        let src = self.src;
        let inst = src.inst(v);

        let mut blocks = Vec::new();

        for from in inst.blocks() {
            let old = src.block(from).params();
            let types: Vec<Ty> = src.block(from).params().map(|p| src.ty(p)).collect();

            let to = self.b.func_mut().add_block(&types);
            let new = self.b.func().block(to).params();

            for (old, new) in old.zip(new) {
                self.map[old.idx()] = new;
            }

            let outer = self.b.enter(to);
            self.block(from, replace);
            self.b.enter(outer);

            blocks.push(to);
        }

        let types: Vec<Ty> = src.results(v).map(|r| src.ty(r)).collect();
        let at = self.b.block();
        let f = self.b.func_mut();
        let new = f.push_flow(at, inst.op, args, &blocks, &types);
        f.inst_mut(new).flags = inst.flags;

        for (old, new) in src.results(v).zip(f.results(new)) {
            self.map[old.idx()] = new;
        }
    }

    /// Returns the first element of a tile that is affine in the position, computed
    /// with scalars. Those without a copy yet get one, so they have to be pure.
    pub fn first(&mut self, v: Val) -> Val {
        let src = self.src;
        let inst = src.inst(v);
        let ty = Ty::scalar(inst.ty.elem());

        if let Some(bits) = inst.bits() {
            return self.b.bits(ty, bits);
        }

        if inst.ty.is_scalar() {
            return self.scalar(v);
        }

        let args = src.args(v);

        match inst.op {
            Op::Iota => self.b.bits(ty, 0),
            Op::Splat => self.scalar(args[0]),
            Op::Broadcast | Op::Permute | Op::Reshape => self.first(args[0]),

            op if op.has(Class::CAST) => {
                let x = self.first(args[0]);

                self.b.cast(op, x, ty.elem())
            }

            op => {
                let args: Vec<Val> = args.iter().map(|&a| self.first(a)).collect();

                self.b.elem(op, &args, inst.flags)
            }
        }
    }

    /// Returns the new name of a scalar. If it has none, copies it and what it needs.
    fn scalar(&mut self, v: Val) -> Val {
        let src = self.src;
        let known = self.get(v);

        if known != Val::NONE {
            return known;
        }

        let args: Vec<Val> = src.args(v).iter().map(|&a| self.scalar(a)).collect();
        let new = self.copy(v, &args);
        self.map[v.idx()] = new;

        new
    }
}
