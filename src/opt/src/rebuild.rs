//! Copies of kernels with some instructions replaced.

use yo_yl::{Blk, Builder, Class, Func, Inst, Op, Ty, Val};

/// Copies a kernel while a pass replaces instructions.
pub(crate) struct Copier<'f> {
    pub src: &'f Func,
    pub b: Builder,
    pub map: Vec<Val>,
}

/// Decides about each instruction that is no loop or condition. Returns the value
/// that takes its place, or `None` to copy it. An instruction without a result is
/// dropped with [`Val::NONE`].
pub(crate) type Replace<'a> = &'a mut dyn FnMut(&mut Copier<'_>, Val) -> Option<Val>;

/// Copies a kernel.
pub(crate) fn rebuild(f: &Func, replace: Replace<'_>) -> Func {
    let mut c = Copier::new(f);
    c.block(Blk::ENTRY, replace);

    c.b.finish()
}

impl<'f> Copier<'f> {
    pub fn new(f: &'f Func) -> Self {
        let mut map = vec![Val::NONE; f.len()];
        for (k, slot) in map.iter_mut().enumerate().take(f.params.len()) {
            *slot = Val(k as u32);
        }

        Self {
            src: f,
            b: Builder::on(f.like(), Blk::ENTRY),
            map,
        }
    }

    /// Returns the new name of a value.
    pub fn get(&mut self, v: Val) -> Val {
        match self.src.bits(v) {
            Some(bits) => self.b.bits(self.src.ty(v), bits),
            None => self.map[v.idx()],
        }
    }

    pub fn args(&mut self, v: Val) -> Vec<Val> {
        let src = self.src;
        src.args(v).iter().map(|&a| self.get(a)).collect()
    }

    /// Copies one instruction with the given operands.
    pub fn copy(&mut self, v: Val, args: &[Val]) -> Val {
        let inst = self.src.inst(v);
        let mut new = self.b.func_mut().make(inst.op, inst.ty, args);
        (new.flags, new.sub) = (inst.flags, inst.sub);
        if args.len() <= 2 {
            new = new.with_imm(inst.imm());
        }

        self.b.push(new)
    }

    pub fn block(&mut self, from: Blk, replace: Replace<'_>) {
        let src = self.src;
        for &v in &src.block(from).insts {
            let inst = src.inst(v);
            if inst.op.has(Class::FLOW) && inst.op != Op::Yield {
                self.flow(v, replace);
                continue;
            }
            let new = match replace(self, v) {
                Some(new) => new,
                None => {
                    let args = self.args(v);
                    self.copy(v, &args)
                }
            };
            self.map[v.idx()] = new;
        }
    }

    fn flow(&mut self, v: Val, replace: Replace<'_>) {
        let src = self.src;
        let inst: &Inst = src.inst(v);
        let args = self.args(v);
        let mut blocks = Vec::new();
        for b in inst.blocks() {
            let params: Vec<Val> = src.block(b).params().collect();
            let types: Vec<Ty> = params.iter().map(|&p| src.ty(p)).collect();
            let new = self.b.func_mut().add_block(&types);
            let names: Vec<Val> = self.b.func().block(new).params().collect();
            for (p, n) in params.into_iter().zip(names) {
                self.map[p.idx()] = n;
            }
            let outer = self.b.enter(new);
            self.block(b, replace);
            self.b.enter(outer);
            blocks.push(new);
        }
        let types: Vec<Ty> = src.results(v).map(|r| src.ty(r)).collect();
        let at = self.b.block();
        let f = self.b.func_mut();
        let new = f.push_flow(at, inst.op, &args, &blocks, &types);
        f.inst_mut(new).flags = inst.flags;
        let names: Vec<Val> = f.results(new).collect();
        for (r, n) in src.results(v).zip(names) {
            self.map[r.idx()] = n;
        }
    }
}
