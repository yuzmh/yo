//! The code of a kernel.
//!
//! Every value of the kernel becomes one LLVM value, and structured control flow becomes
//! blocks with phis. What LLVM leaves undefined where Yolang gives poison, division
//! above all, gets operands that are always defined.
//!
//! Grid points must not race, and neither may iterations of a parallel loop. LLVM learns
//! this from access groups: each access to a buffer names the grid and the parallel loops
//! around it.

use llvr::{
    Block, Builder, Context, FastMath, FloatPred, Function, Instruction, IntPred, Metadata, Module,
    TempMetadata, Type, Value, intrinsic as intr,
};
use yo_ana::Facts;
use yo_device::{Error, Result};
use yo_yl::{Blk, Class, Flags, Func, Inst, Op, Scalar, Ty, Val};

use crate::{
    mem::Place,
    unit::{failed, type_of},
};

/// The state of a translation.
pub(crate) struct Body<'m, 'f> {
    pub(crate) ctx: &'m Context,
    pub(crate) module: &'m Module<'m>,
    /// What the processor has, as LLVM writes it: `+avx2,-sse4a`.
    features: &'f str,
    pub(crate) f: &'f Func,
    pub(crate) facts: &'f Facts,
    pub(crate) kernel: Function<'m>,
    pub(crate) b: Builder<'m>,
    pub(crate) vals: Vec<Option<Value<'m>>>,
    /// Whether this is code for a graphics processor, whose memory has several spaces.
    pub(crate) gpu: bool,
    /// The index of the grid point.
    pub(crate) point: [Value<'m>; 3],
    /// The extents of the grid.
    pub(crate) grid: [Value<'m>; 3],
    pub(crate) places: Vec<(Val, Place)>,
    /// Memory for operations on lanes that need some.
    pub(crate) room: Option<Value<'m>>,
    /// The access groups of parallel loops that no instruction has yet.
    groups: std::vec::IntoIter<Metadata<'m>>,
    /// The groups of the grid and the parallel loops around the current place.
    pub(crate) around: Vec<Metadata<'m>>,
}

impl<'m, 'f> Body<'m, 'f> {
    pub fn new(
        ctx: &'m Context,
        module: &'m Module<'m>,
        features: &'f str,
        f: &'f Func,
        facts: &'f Facts,
        kernel: Function<'m>,
    ) -> Self {
        let mut vals = vec![None; f.len()];
        for (slot, v) in vals.iter_mut().zip(kernel.params().take(f.params.len())) {
            *slot = Some(v);
        }

        let groups = module.named_meta("yo.groups").map(|m| m.nodes());

        Self {
            ctx,
            module,
            features,
            f,
            facts,
            kernel,
            b: Builder::new(module),
            vals,
            gpu: false,
            point: [ctx.i32().val(0); 3],
            grid: [ctx.i32().val(0); 3],
            places: Vec::new(),
            room: None,
            groups: groups.unwrap_or_default().into_iter(),
            around: Vec::new(),
        }
    }

    /// Generates the loop over the points of a row.
    pub fn run(mut self) -> Result<()> {
        let i32 = self.ctx.i32();
        let [first, last, y, z] = [0, 1, 2, 3].map(|k| self.extra(k));
        self.grid = [4, 5, 6].map(|k| self.extra(k));

        let entry = self.kernel.append_block("");
        let body = self.kernel.append_block("");
        let exit = self.kernel.append_block("");

        self.b.at_end(entry);
        self.allocate()?;
        let any = self.b.icmp(IntPred::Ult, first, last, "");
        self.call(intr::ASSUME, &[], &[any])?;
        self.b.br(body);

        self.b.at_end(body);
        let x = self.b.phi(i32, "");
        self.point = [*x, y, z];
        let group = self.next_group();
        self.around.push(group);

        self.block(Blk::ENTRY)?;

        let next = self.b.add(*x, i32.val(1), "");
        self.wraps(next, &[*x], Flags::NSW | Flags::NUW);
        let more = self.b.icmp(IntPred::Slt, next, last, "");
        let latch = self.here();
        x.add_incoming(&[(first, entry), (next, latch)]);
        let jump = self.b.cond_br(more, body, exit);
        self.describe_loop(jump, Some(group));

        self.b.at_end(exit);
        self.b.ret_void();

        Ok(())
    }

    /// Returns whether the processor has a feature, which starts with a `+`.
    pub(crate) fn has(&self, feature: &str) -> bool {
        self.features.split(',').any(|f| f == feature)
    }

    /// Returns a parameter of the function that the kernel does not have.
    pub(crate) fn extra(&self, k: u32) -> Value<'m> {
        let at = self.f.params.len() as u32 + k;

        self.kernel.param(at).expect("the function has it")
    }

    pub(crate) fn next_group(&mut self) -> Metadata<'m> {
        self.groups.next().expect("each parallel loop has a group")
    }

    pub(crate) fn here(&self) -> Block<'m> {
        self.b.block().expect("the builder has a place")
    }

    pub(crate) fn ty(&self, ty: Ty) -> Type<'m> {
        type_of(self.ctx, ty, self.gpu)
    }

    /// Returns the LLVM value of a value.
    pub(crate) fn get(&self, v: Val) -> Value<'m> {
        match self.f.bits(v) {
            Some(bits) => self.constant(self.f.ty(v), bits),
            None => self.vals[v.idx()].expect("the kernel is verified"),
        }
    }

    fn constant(&self, ty: Ty, bits: u64) -> Value<'m> {
        let to = self.ty(ty);
        if to.scalar().is_int() {
            return repeat(to, bits);
        }

        same(to, to.scalar().from_bits(&[bits]))
    }

    pub(crate) fn index(&self, k: u32) -> Value<'m> {
        self.ctx.i64().val(k.into())
    }

    /// Calls an intrinsic of LLVM.
    pub(crate) fn call(
        &self,
        name: &str,
        types: &[Type<'m>],
        args: &[Value<'m>],
    ) -> Result<Value<'m>> {
        self.b.intrinsic(name, types, args, "").map_err(failed)
    }

    /// Returns a new instruction to set its flags. The builder gives a constant or an
    /// operand instead if the operation does nothing.
    pub(crate) fn fresh(&self, v: Value<'m>, args: &[Value<'m>]) -> Option<Instruction<'m>> {
        if args.contains(&v) {
            return None;
        }

        v.as_inst()
    }

    fn wraps(&self, v: Value<'m>, args: &[Value<'m>], flags: Flags) {
        if let Some(inst) = self.fresh(v, args) {
            inst.set_nsw(flags.has(Flags::NSW));
            inst.set_nuw(flags.has(Flags::NUW));
        }
    }

    pub(crate) fn block(&mut self, b: Blk) -> Result<()> {
        let f = self.f;
        for &v in &f.block(b).insts {
            let op = f.inst(v).op;

            match op {
                Op::Yield => {}
                Op::Loop => self.count(v)?,
                Op::Repeat => self.repeat(v)?,
                Op::If => self.branch(v)?,
                _ => {
                    let out = self.inst(v)?;
                    self.vals[v.idx()] = out;
                }
            }
        }

        Ok(())
    }

    /// Returns what the end of a block gives.
    fn given(&self, b: Blk) -> Vec<Value<'m>> {
        let end = self.f.terminator(b).expect("the kernel is verified");

        self.f.args(end).iter().map(|&a| self.get(a)).collect()
    }

    /// Starts the parameters of a block as phis, with their values on entry.
    fn phis(&mut self, params: &[Val], init: &[Val], from: Block<'m>) -> Vec<Instruction<'m>> {
        let mut out = Vec::with_capacity(params.len());
        for (&p, &v) in params.iter().zip(init) {
            let phi = self.b.phi(self.ty(self.f.ty(p)), "");
            phi.add_incoming(&[(self.get(v), from)]);

            self.vals[p.idx()] = Some(*phi);
            out.push(phi);
        }

        out
    }

    /// Generates a counted loop with the test at its end, so that LLVM sees at once that
    /// the body runs whenever the loop is reached.
    fn count(&mut self, v: Val) -> Result<()> {
        let f = self.f;
        let inst = f.inst(v);
        let args = f.args(v);
        let params: Vec<Val> = f.block(inst.body()).params().collect();
        let [lo, hi, step] = [args[0], args[1], args[2]].map(|a| self.get(a));

        let before = self.here();
        let body = self.kernel.append_block("");
        let exit = self.kernel.append_block("");
        let any = self.b.icmp(IntPred::Slt, lo, hi, "");
        self.b.cond_br(any, body, exit);

        self.b.at_end(body);
        let mut init = vec![args[0]];
        init.extend(&args[3..]);
        let phis = self.phis(&params, &init, before);
        let group = inst.flags.has(Flags::PARALLEL).then(|| self.next_group());
        self.around.extend(group);
        self.block(inst.body())?;
        if group.is_some() {
            self.around.pop();
        }

        let (next, more) = self.advance(params[0], args, hi, step);
        let mut nexts = vec![next];
        nexts.extend(self.given(inst.body()));
        let latch = self.here();
        for (phi, &next) in phis.iter().zip(&nexts) {
            phi.add_incoming(&[(next, latch)]);
        }
        let jump = self.b.cond_br(more, body, exit);
        self.describe_loop(jump, group);

        self.b.at_end(exit);
        for ((r, &init), &next) in f.results(v).zip(&args[3..]).zip(&nexts[1..]) {
            let phi = self.b.phi(self.ty(f.ty(r)), "");
            phi.add_incoming(&[(self.get(init), before), (next, latch)]);
            self.vals[r.idx()] = Some(*phi);
        }

        Ok(())
    }

    /// Returns the next value of the counter, and whether the loop goes on.
    fn advance(
        &self,
        counter: Val,
        args: &[Val],
        hi: Value<'m>,
        step: Value<'m>,
    ) -> (Value<'m>, Value<'m>) {
        let i = self.get(counter);
        let next = self.b.add(i, step, "");
        let [last, most] = [args[1], args[2]].map(|a| self.facts.get(a).smax);
        let greatest = (self.f.ty(counter).elem().mask() >> 1) as i64;

        // The counter is less than the end, so one more does not pass the greatest number.
        let fits = last.checked_add(most - 1).is_some_and(|n| n <= greatest);
        if fits {
            let mut flags = Flags::NSW;
            if self.facts.get(args[0]).smin >= 0 {
                flags = flags | Flags::NUW;
            }
            self.wraps(next, &[i], flags);

            return (next, self.b.icmp(IntPred::Slt, next, hi, ""));
        }

        let rest = self.b.sub(hi, i, "");
        self.wraps(rest, &[hi], Flags::NONE);

        (next, self.b.icmp(IntPred::Ult, step, rest, ""))
    }

    fn repeat(&mut self, v: Val) -> Result<()> {
        let f = self.f;
        let inner = f.inst(v).body();
        let params: Vec<Val> = f.block(inner).params().collect();

        let before = self.here();
        let body = self.kernel.append_block("");
        let exit = self.kernel.append_block("");
        self.b.br(body);

        self.b.at_end(body);
        let phis = self.phis(&params, f.args(v), before);
        self.block(inner)?;

        let given = self.given(inner);
        let latch = self.here();
        for (phi, &next) in phis.iter().zip(&given[1..]) {
            phi.add_incoming(&[(next, latch)]);
        }
        self.b.cond_br(given[0], body, exit);

        self.b.at_end(exit);
        for (r, &out) in f.results(v).zip(&given[1..]) {
            self.vals[r.idx()] = Some(out);
        }

        Ok(())
    }

    fn branch(&mut self, v: Val) -> Result<()> {
        let f = self.f;
        let cond = self.get(f.args(v)[0]);
        let arms = f.inst(v).arms();

        let blocks = arms.map(|_| self.kernel.append_block(""));
        let exit = self.kernel.append_block("");
        self.b.cond_br(cond, blocks[0], blocks[1]);

        let mut ends = Vec::with_capacity(2);
        for (arm, block) in arms.into_iter().zip(blocks) {
            self.b.at_end(block);
            self.block(arm)?;
            ends.push((self.given(arm), self.here()));
            self.b.br(exit);
        }

        self.b.at_end(exit);
        for (k, r) in f.results(v).enumerate() {
            let phi = self.b.phi(self.ty(f.ty(r)), "");
            for (given, end) in &ends {
                phi.add_incoming(&[(given[k], *end)]);
            }
            self.vals[r.idx()] = Some(*phi);
        }

        Ok(())
    }

    /// Tells LLVM that a loop ends, and whether its iterations are independent.
    ///
    /// A thread of a GPU is one lane already. LLVM would still make vectors there, and take
    /// them apart again after it repeated the body for them.
    fn describe_loop(&self, jump: Instruction<'m>, group: Option<Metadata<'m>>) {
        let ctx = self.ctx;
        let ends = Metadata::node(ctx, &[Some(Metadata::str(ctx, "llvm.loop.mustprogress"))]);
        let parallel = group.map(|group| {
            let name = Metadata::str(ctx, "llvm.loop.parallel_accesses");
            Metadata::node(ctx, &[Some(name), Some(group)])
        });

        // The first operand is the node itself, which keeps loops apart.
        let own = TempMetadata::new(ctx, &[]);
        let mut ops = vec![Some(own.md()), Some(ends)];
        ops.extend(parallel.map(Some));

        if self.gpu {
            let name = Metadata::str(ctx, "llvm.loop.vectorize.enable");
            let no = ctx.int(1).val(0).md();
            ops.push(Some(Metadata::node(ctx, &[Some(name), Some(no)])));
        }

        let node = Metadata::node(ctx, &ops);
        own.replace(node);

        jump.set_meta(ctx.meta_kind("llvm.loop"), Some(node));
    }

    /// Generates an operation that owns no blocks.
    fn inst(&mut self, v: Val) -> Result<Option<Value<'m>>> {
        let f = self.f;
        let inst = f.inst(v);
        let args = f.args(v);
        let ty = self.ty(inst.ty);

        if inst.op.has(Class::CAST) {
            return Ok(Some(self.cast(inst, args[0])?));
        }
        if inst.op.has(Class::ELEM) {
            let args: Vec<Value> = args.iter().map(|&a| self.get(a)).collect();

            let out = match inst.op {
                op if op.has(Class::FLOAT) => self.float(inst, &args)?,
                op if op.is_dot() => {
                    // Whether each byte of the first operand has seven bits.
                    let short = self.facts.get(f.args(v)[0]).zero & 0x8080_8080 == 0x8080_8080;
                    self.dot(op, short, [args[0], args[1], args[2]])?
                }
                Op::Select => self.b.select(args[0], args[1], args[2], ""),
                _ => self.integer(inst, &args)?,
            };
            return Ok(Some(out));
        }

        let out = match inst.op {
            Op::Splat => self.splat(self.get(args[0]), ty),
            Op::Iota if inst.ty.is_scalar() => ty.val(0),
            Op::Iota => self.lanes(ty.scalar(), 0..inst.ty.lanes()),
            Op::Extract => self.lane(self.get(args[0]), inst.imm()),
            Op::Insert if inst.ty.is_scalar() => self.get(args[1]),
            Op::Insert => {
                let (to, v) = (self.get(args[0]), self.get(args[1]));
                self.b.insert_elem(to, v, self.index(inst.imm()), "")
            }
            Op::Lookup => self.lookup(self.get(args[0]), self.get(args[1]))?,
            Op::Compress => self.compress(self.get(args[0]), self.get(args[1]))?,
            Op::Reduce => self.reduce(inst, self.get(args[0]))?,

            Op::GroupId => self.point[inst.sub as usize],
            Op::Grid => self.grid[inst.sub as usize],
            Op::LocalId | Op::SubId | Op::SubReduce | Op::SubScan | Op::Barrier if self.gpu => {
                return self.group_op(inst, args);
            }
            // A group is one thread, which is also a subgroup.
            Op::LocalId | Op::SubId => ty.val(0),
            Op::SubReduce | Op::SubScan => self.get(args[0]),
            Op::Barrier => return Ok(None),

            Op::Alloc => return self.alloc(v).map(Some),
            Op::Load | Op::LoadMask => self.load(inst, args)?,
            Op::Store | Op::StoreMask => {
                self.store(inst, args)?;
                return Ok(None);
            }
            Op::Atomic | Op::Cas => self.atomic(inst, args)?,
            Op::Assume => {
                self.call(intr::ASSUME, &[], &[self.get(args[0])])?;
                return Ok(None);
            }

            op => return Err(Error::new(format!("%{}: {op:?} has no LLVM code", v.0))),
        };

        Ok(Some(out))
    }

    pub(crate) fn lanes(&self, elem: Type<'m>, of: impl Iterator<Item = u32>) -> Value<'m> {
        let vals: Vec<Value> = of.map(|k| elem.val(k.into())).collect();

        Value::const_vector(&vals)
    }

    /// Returns a type with other elements and the same lanes.
    pub(crate) fn like(&self, ty: Type<'m>, elem: Type<'m>) -> Type<'m> {
        if ty.is_vector() {
            elem.vector(ty.len() as u32)
        } else {
            elem
        }
    }

    /// Returns a scalar in every lane of a type, or itself if that is a scalar too.
    pub(crate) fn splat(&self, v: Value<'m>, to: Type<'m>) -> Value<'m> {
        if !to.is_vector() {
            return v;
        }

        let none = to.poison();
        let one = self.b.insert_elem(none, v, self.index(0), "");
        let mask = repeat(self.like(to, self.ctx.i32()), 0);

        self.b.shuffle(one, none, mask, "")
    }

    /// Returns a lane, or a scalar itself.
    pub(crate) fn lane(&self, v: Value<'m>, k: u32) -> Value<'m> {
        if v.ty().is_vector() {
            self.b.extract_elem(v, self.index(k), "")
        } else {
            v
        }
    }

    pub(crate) fn integer(&self, inst: &Inst, args: &[Value<'m>]) -> Result<Value<'m>> {
        let b = &self.b;
        let (x, y) = (args[0], args.get(1).copied().unwrap_or(args[0]));
        let ty = [x.ty()];
        let bits = ty[0].scalar().bits();
        let flags = inst.flags;
        let no = self.ctx.i1().val(0);

        let out = match inst.op {
            Op::Add | Op::Sub | Op::Mul | Op::Shl => {
                let out = match inst.op {
                    Op::Add => b.add(x, y, ""),
                    Op::Sub => b.sub(x, y, ""),
                    Op::Mul => b.mul(x, y, ""),
                    _ => b.shl(x, y, ""),
                };
                self.wraps(out, args, flags);
                out
            }

            Op::UDiv | Op::SDiv | Op::URem | Op::SRem => self.divide(inst, x, y),
            Op::MulHiU | Op::MulHiS | Op::ClMulHi => self.upper(inst.op, x, y)?,
            Op::And => b.and(x, y, ""),
            Op::Xor => b.xor(x, y, ""),

            Op::Or => {
                let out = b.or(x, y, "");
                if let Some(new) = self.fresh(out, args) {
                    new.set_disjoint(flags.has(Flags::DISJOINT));
                }
                out
            }

            Op::LShr | Op::AShr => {
                let out = self.shr(x, y, inst.op == Op::AShr);
                if let Some(new) = self.fresh(out, args) {
                    new.set_exact(flags.has(Flags::EXACT));
                }
                out
            }

            Op::UMin => self.call(intr::UMIN, &ty, &[x, y])?,
            Op::UMax => self.call(intr::UMAX, &ty, &[x, y])?,
            Op::SMin => self.call(intr::SMIN, &ty, &[x, y])?,
            Op::SMax => self.call(intr::SMAX, &ty, &[x, y])?,
            Op::UAddSat => self.call(intr::UADD_SAT, &ty, &[x, y])?,
            Op::USubSat => self.call(intr::USUB_SAT, &ty, &[x, y])?,
            Op::SAddSat => self.call(intr::SADD_SAT, &ty, &[x, y])?,
            Op::SSubSat => self.call(intr::SSUB_SAT, &ty, &[x, y])?,
            Op::Popcnt => self.call(intr::CTPOP, &ty, &[x])?,
            Op::Clz => self.call(intr::CTLZ, &ty, &[x, no])?,
            Op::Ctz => self.call(intr::CTTZ, &ty, &[x, no])?,
            Op::BitRev if bits == 1 => x,
            Op::BitRev => self.call(intr::BITREVERSE, &ty, &[x])?,
            Op::Fshl => self.call(intr::FSHL, &ty, &[x, y, args[2]])?,
            Op::Pdep => self.call(intr::PDEP, &ty, &[x, y])?,
            Op::Pext => self.call(intr::PEXT, &ty, &[x, y])?,
            Op::ClMul => self.call(intr::CLMUL, &ty, &[x, y])?,

            Op::Eq => b.icmp(IntPred::Eq, x, y, ""),
            Op::Ne => b.icmp(IntPred::Ne, x, y, ""),
            Op::Ult => b.icmp(IntPred::Ult, x, y, ""),
            Op::Ule => b.icmp(IntPred::Ule, x, y, ""),
            Op::Slt => b.icmp(IntPred::Slt, x, y, ""),
            Op::Sle => b.icmp(IntPred::Sle, x, y, ""),

            op => return Err(Error::new(format!("{op:?} has no LLVM code"))),
        };

        Ok(out)
    }

    /// Divides. In Yolang a lane without a result is poison, but in LLVM it makes the
    /// whole program undefined, and the processor stops. Such lanes divide by one.
    fn divide(&self, inst: &Inst, x: Value<'m>, y: Value<'m>) -> Value<'m> {
        let b = &self.b;
        let ty = x.ty();
        let bits = ty.scalar().bits();
        let signed = matches!(inst.op, Op::SDiv | Op::SRem);
        if bits == 1 {
            // The only divisor is one, or -1 if there is a sign. The latter divides 0 only.
            return if inst.op == Op::UDiv {
                x
            } else {
                repeat(ty, 0)
            };
        }

        let (x, y) = (b.freeze(x, ""), b.freeze(y, ""));
        let mut wrong = b.icmp(IntPred::Eq, y, repeat(ty, 0), "");
        if signed {
            let least = b.icmp(IntPred::Eq, x, repeat(ty, 1 << (bits - 1)), "");
            let minus = b.icmp(IntPred::Eq, y, ty.ones(), "");
            wrong = b.or(wrong, b.and(least, minus, ""), "");
        }
        let y = b.select(wrong, repeat(ty, 1), y, "");

        let out = match inst.op {
            Op::UDiv => b.udiv(x, y, ""),
            Op::SDiv => b.sdiv(x, y, ""),
            Op::URem => b.urem(x, y, ""),
            _ => b.srem(x, y, ""),
        };
        if matches!(inst.op, Op::UDiv | Op::SDiv)
            && let Some(new) = self.fresh(out, &[x, y])
        {
            new.set_exact(inst.flags.has(Flags::EXACT));
        }

        out
    }

    /// Shifts to the right, and fills up with the sign or with zeros.
    pub(crate) fn shr(&self, v: Value<'m>, by: Value<'m>, signed: bool) -> Value<'m> {
        if signed {
            self.b.ashr(v, by, "")
        } else {
            self.b.lshr(v, by, "")
        }
    }

    /// Returns the upper half of a product, which may have a sign or be one without
    /// carries.
    fn upper(&self, op: Op, x: Value<'m>, y: Value<'m>) -> Result<Value<'m>> {
        let b = &self.b;
        let ty = x.ty();
        let bits = ty.scalar().bits();
        let wide = self.like(ty, self.ctx.int(bits * 2));

        let [x, y] = [x, y].map(|v| b.int_cast(v, wide, op == Op::MulHiS, ""));
        let all = if op == Op::ClMulHi {
            self.call(intr::CLMUL, &[wide], &[x, y])?
        } else {
            b.mul(x, y, "")
        };
        let up = b.lshr(all, repeat(wide, bits.into()), "");

        Ok(b.trunc(up, ty, ""))
    }

    pub(crate) fn float(&self, inst: &Inst, args: &[Value<'m>]) -> Result<Value<'m>> {
        let b = &self.b;
        let (x, y) = (args[0], args.get(1).copied().unwrap_or(args[0]));
        let ty = [x.ty()];
        if ty[0].scalar().is_int() {
            return Err(Error::new("arithmetic of bf16 has to be lowered"));
        }
        if self.gpu && has_no_gpu_code(inst.op, ty[0].scalar() == self.ctx.f64()) {
            // LLVM would end the process.
            return Err(Error::new(format!(
                "GPUs have no code for {:?} of {}",
                inst.op, ty[0]
            )));
        }

        let out = match inst.op {
            Op::FAdd => b.fadd(x, y, ""),
            Op::FSub => b.fsub(x, y, ""),
            Op::FMul => b.fmul(x, y, ""),
            Op::FDiv => b.fdiv(x, y, ""),
            Op::FNeg => b.fneg(x, ""),
            Op::FEq => b.fcmp(FloatPred::Oeq, x, y, ""),
            Op::FNe => b.fcmp(FloatPred::Une, x, y, ""),
            Op::FLt => b.fcmp(FloatPred::Olt, x, y, ""),
            Op::FLe => b.fcmp(FloatPred::Ole, x, y, ""),
            op => {
                let name = match op {
                    Op::FMin => intr::MINIMUMNUM,
                    Op::FMax => intr::MAXIMUMNUM,
                    Op::Fma => intr::FMA,
                    Op::FAbs => intr::FABS,
                    Op::CopySign => intr::COPYSIGN,
                    Op::Sqrt => intr::SQRT,
                    Op::Floor => intr::FLOOR,
                    Op::Ceil => intr::CEIL,
                    Op::Round => intr::ROUNDEVEN,
                    Op::FTrunc => intr::TRUNC,
                    Op::Exp => intr::EXP,
                    Op::Exp2 => intr::EXP2,
                    Op::Log => intr::LOG,
                    Op::Log2 => intr::LOG2,
                    Op::Sin => intr::SIN,
                    Op::Cos => intr::COS,
                    Op::Tanh => intr::TANH,
                    Op::Pow => intr::POW,
                    _ => return Err(Error::new(format!("{op:?} has no LLVM code"))),
                };

                self.call(name, &ty, args)?
            }
        };
        self.relax(out, args, inst.flags);

        Ok(out)
    }

    /// Gives a floating-point operation the flags of Yolang.
    fn relax(&self, v: Value<'m>, args: &[Value<'m>], flags: Flags) {
        let pairs = [
            (Flags::NNAN, FastMath::NO_NANS),
            (Flags::NINF, FastMath::NO_INFS),
            (Flags::NSZ, FastMath::NO_SIGNED_ZEROS),
            (Flags::ARCP, FastMath::RECIPROCAL),
            (Flags::CONTRACT, FastMath::CONTRACT),
            (Flags::REASSOC, FastMath::REASSOC),
            (Flags::AFN, FastMath::APPROX),
        ];

        // Operations on vectors are in a good order already. LLVM would join sums that Yo
        // keeps apart, and each addition would wait for the one before.
        let is_vector = v.ty().is_vector();

        let math = (pairs.into_iter())
            .filter(|(from, _)| flags.has(*from) && !(is_vector && *from == Flags::REASSOC))
            .fold(FastMath::NONE, |all, (_, to)| all | to);

        if math != FastMath::NONE
            && let Some(new) = self.fresh(v, args)
        {
            new.set_fast_math(math);
        }
    }

    fn cast(&self, inst: &Inst, arg: Val) -> Result<Value<'m>> {
        let b = &self.b;
        let v = self.get(arg);
        let (from, to) = (self.f.ty(arg).elem(), inst.ty.elem());
        let ty = self.ty(inst.ty);
        let fact = self.facts.get(arg);
        let moves = matches!(inst.op, Op::Bitcast | Op::Zext | Op::Sext | Op::Trunc);
        if !moves && (from == Scalar::BF16 || to == Scalar::BF16) {
            return Err(Error::new("conversions of bf16 have to be lowered"));
        }

        let out = match inst.op {
            Op::Zext => b.zext(v, ty, ""),
            Op::Sext => b.sext(v, ty, ""),
            Op::Trunc => b.trunc(v, ty, ""),
            Op::SToF => b.si_to_fp(v, ty, ""),
            Op::UToF => b.ui_to_fp(v, ty, ""),
            Op::FToS | Op::FToU if ty.is_vector() && self.has("+sse2") => {
                self.saturate(v, ty, inst.op == Op::FToS)
            }
            Op::FToS if self.gpu && to == Scalar::I16 && from != Scalar::F16 => {
                // LLVM 23 clamps 16 bits between 32,768, without its sign, and 32,767.
                let wide = self.like(ty, self.ctx.i32());
                let out = self.call(intr::FPTOSI_SAT, &[wide, v.ty()], &[v])?;
                let least = same(wide, self.ctx.i32().sval(i16::MIN.into()));
                let out = self.call(intr::SMAX, &[wide], &[out, least])?;
                let most = repeat(wide, i16::MAX as u64);

                b.trunc(self.call(intr::SMIN, &[wide], &[out, most])?, ty, "")
            }
            Op::FToS => self.call(intr::FPTOSI_SAT, &[ty, v.ty()], &[v])?,
            Op::FToU => self.call(intr::FPTOUI_SAT, &[ty, v.ty()], &[v])?,
            Op::FCast if from.bits() < to.bits() => b.fp_ext(v, ty, ""),
            Op::FCast => b.fp_trunc(v, ty, ""),
            _ => b.bitcast(v, ty, ""),
        };

        let Some(new) = self.fresh(out, &[v]) else {
            return Ok(out);
        };
        match inst.op {
            Op::Zext | Op::UToF => new.set_nneg(fact.smin >= 0),

            Op::Trunc => {
                let half = 1i64 << (to.bits() - 1);
                new.set_nuw(fact.max <= to.mask());
                new.set_nsw(fact.smin >= -half && fact.smax < half);
            }

            _ => {}
        }

        Ok(out)
    }

    /// Converts numbers to integers, with the nearest one for those that are too large. LLVM
    /// does this lane by lane on x86, whose instructions convert only what fits.
    fn saturate(&self, v: Value<'m>, to: Type<'m>, signed: bool) -> Value<'m> {
        let b = &self.b;
        let bits = to.scalar().bits();
        let real = |x: f64| same(v.ty(), v.ty().scalar().real(x));

        // What does not fit is replaced below.
        let out = if signed {
            b.fp_to_si(v, to, "")
        } else {
            b.fp_to_ui(v, to, "")
        };
        let out = b.freeze(out, "");

        let (end, start) = if signed {
            (2f64.powi(bits as i32 - 1), -2f64.powi(bits as i32 - 1))
        } else {
            (2f64.powi(bits as i32), 0.0)
        };
        let least = if signed { 1 << (bits - 1) } else { 0 };
        let most = Scalar::int(bits).mask() >> u32::from(signed);

        let high = b.fcmp(FloatPred::Oge, v, real(end), "");
        let out = b.select(high, repeat(to, most), out, "");

        if !signed {
            // A NaN gives zero too.
            let some = b.fcmp(FloatPred::Ogt, v, real(start), "");
            return b.select(some, out, repeat(to, 0), "");
        }

        let low = b.fcmp(FloatPred::Ole, v, real(start), "");
        let out = b.select(low, repeat(to, least), out, "");
        let none = b.fcmp(FloatPred::Uno, v, v, "");

        b.select(none, repeat(to, 0), out, "")
    }

    /// Combines all lanes.
    fn reduce(&self, inst: &Inst, v: Value<'m>) -> Result<Value<'m>> {
        if !v.ty().is_vector() {
            return Ok(v);
        }

        let ty = [v.ty()];
        let elem = v.ty().scalar();
        let name = match inst.monoid() {
            Op::Add => intr::VECTOR_REDUCE_ADD,
            Op::Mul => intr::VECTOR_REDUCE_MUL,
            Op::And => intr::VECTOR_REDUCE_AND,
            Op::Or => intr::VECTOR_REDUCE_OR,
            Op::Xor => intr::VECTOR_REDUCE_XOR,
            Op::UMin => intr::VECTOR_REDUCE_UMIN,
            Op::UMax => intr::VECTOR_REDUCE_UMAX,
            Op::SMin => intr::VECTOR_REDUCE_SMIN,
            Op::SMax => intr::VECTOR_REDUCE_SMAX,

            op @ (Op::FAdd | Op::FMul) if elem.is_float() => {
                let (name, start) = if op == Op::FAdd {
                    (intr::VECTOR_REDUCE_FADD, -0.0)
                } else {
                    (intr::VECTOR_REDUCE_FMUL, 1.0)
                };
                let out = self.call(name, &ty, &[elem.real(start), v])?;
                self.relax(out, &[v], inst.flags | Flags::REASSOC);
                return Ok(out);
            }

            // The reductions of LLVM do not order zeros.
            _ => return self.halve(inst, v),
        };

        self.call(name, &ty, &[v])
    }

    /// Combines lanes by adding one half to the other until one is left.
    fn halve(&self, inst: &Inst, mut v: Value<'m>) -> Result<Value<'m>> {
        let one = Inst::new(inst.monoid(), Ty::VOID, &[]).with_flags(inst.flags);
        let mut odd = Vec::new();
        let mut n = v.ty().len() as u32;

        while n > 1 {
            if n % 2 == 1 {
                odd.push(self.lane(v, n - 1));
            }
            n /= 2;

            let [low, high] = [0, n].map(|from| {
                if n == 1 {
                    return self.lane(v, from);
                }
                let mask = self.lanes(self.ctx.i32(), from..from + n);
                self.b.shuffle(v, v.ty().poison(), mask, "")
            });
            v = self.float(&one, &[low, high])?;
        }
        for last in odd {
            v = self.float(&one, &[v, last])?;
        }

        Ok(v)
    }
}

/// Returns an integer constant, in every lane of a vector.
pub(crate) fn repeat<'m>(ty: Type<'m>, bits: u64) -> Value<'m> {
    same(ty, ty.scalar().val(bits))
}

/// Returns a constant in every lane of a vector.
fn same<'m>(ty: Type<'m>, one: Value<'m>) -> Value<'m> {
    if ty.is_vector() {
        Value::const_vector(&vec![one; ty.len() as usize])
    } else {
        one
    }
}

/// Returns whether LLVM lacks a function for GPUs, which have no C library to call.
fn has_no_gpu_code(op: Op, is_f64: bool) -> bool {
    match op {
        Op::Tanh => true,
        Op::Log | Op::Log2 | Op::Sin | Op::Cos | Op::Pow => is_f64,
        _ => false,
    }
}
