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
    At, Attr, Block, Builder, Context, FastMath, FloatPred, Function, GepFlags, Instruction,
    IntPred, Metadata, Module, Ordering, RmwOp, SyncScope, TempMetadata, Type, TypeKind, Value,
    intrinsic as intr,
};
use yo_ana::Facts;
use yo_device::{Error, Result};
use yo_yl::{Blk, Class, Flags, Func, Inst, Op, ParamKind, Scalar, Ty, Val};

use crate::module::{Place, cell, failed, places, type_of};

/// Memory that elements of one type are read from or written to.
struct Cells<'m> {
    ptr: Value<'m>,
    /// The type of an element in memory, which is wider than that of the value if narrow
    /// elements are not packed.
    ty: Type<'m>,
    /// The distance of elements in bits.
    bits: u32,
    /// The alignment of the first element in bytes.
    align: u32,
    /// Whether this is a buffer, and not the memory of one grid point.
    shared: bool,
}

/// The state of a translation.
pub(crate) struct Body<'m, 'f> {
    ctx: &'m Context,
    f: &'f Func,
    facts: &'f Facts,
    kernel: Function<'m>,
    b: Builder<'m>,
    vals: Vec<Option<Value<'m>>>,
    /// The index of the grid point.
    point: [Value<'m>; 3],
    places: Vec<(Val, Place)>,
    /// The access groups of parallel loops that no instruction has yet.
    groups: std::vec::IntoIter<Metadata<'m>>,
    /// The groups of the grid and the parallel loops around the current place.
    around: Vec<Metadata<'m>>,
}

impl<'m, 'f> Body<'m, 'f> {
    pub fn new(
        ctx: &'m Context,
        module: &'m Module<'_>,
        f: &'f Func,
        facts: &'f Facts,
        kernel: Function<'m>,
    ) -> Result<Self> {
        let mut vals = vec![None; f.len()];
        for (slot, v) in vals.iter_mut().zip(kernel.params().take(f.params.len())) {
            *slot = Some(v);
        }

        let groups = module.named_meta("yo.groups").map(|m| m.nodes());

        Ok(Self {
            ctx,
            f,
            facts,
            kernel,
            b: Builder::new(module),
            vals,
            point: [ctx.i32().val(0); 3],
            places: Vec::new(),
            groups: groups.unwrap_or_default().into_iter(),
            around: Vec::new(),
        })
    }

    /// Generates the loop over the points of a row.
    pub fn run(mut self) -> Result<()> {
        let i32 = self.ctx.i32();
        let [first, last, y, z] = [0, 1, 2, 3].map(|k| self.extra(k));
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

    /// Returns a parameter of the function that the kernel does not have.
    fn extra(&self, k: u32) -> Value<'m> {
        let at = self.f.params.len() as u32 + k;

        self.kernel.param(at).expect("the function has it")
    }

    fn next_group(&mut self) -> Metadata<'m> {
        self.groups.next().expect("each parallel loop has a group")
    }

    fn here(&self) -> Block<'m> {
        self.b.block().expect("the builder has a place")
    }

    /// Reserves the memory of every `alloc`, which each grid point uses anew.
    fn allocate(&mut self) -> Result<()> {
        let (places, _) = places(self.f);
        let i8 = self.ctx.i8();

        for &(v, place) in &places {
            let inst = self.f.inst(v);
            let size = cell(Scalar::from_code(inst.sub));

            let ptr = match place {
                Place::Stack => {
                    let ty = self.ctx.int(size * 8).array(inst.imm().into());
                    let ptr = self.b.alloca(ty, "");
                    let bytes = inst.imm().saturating_mul(size).max(1);
                    let align = bytes.next_power_of_two().min(64);
                    ptr.as_inst().expect("an alloca").set_align(align);
                    ptr
                }

                Place::Scratch(at) => {
                    let at = self.ctx.i64().val(at as u64);
                    self.b.inbounds_gep(i8, self.extra(7), &[at], "")
                }
            };
            self.vals[v.idx()] = Some(ptr);
        }
        self.places = places;

        Ok(())
    }

    fn ty(&self, ty: Ty) -> Type<'m> {
        type_of(self.ctx, ty)
    }

    /// Returns the LLVM value of a value.
    fn get(&self, v: Val) -> Value<'m> {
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

    fn index(&self, k: u32) -> Value<'m> {
        self.ctx.i64().val(k.into())
    }

    /// Calls an intrinsic of LLVM.
    fn call(&self, name: &str, types: &[Type<'m>], args: &[Value<'m>]) -> Result<Value<'m>> {
        self.b.intrinsic(name, types, args, "").map_err(failed)
    }

    /// Returns a new instruction to set its flags. The builder gives a constant or an
    /// operand instead if the operation does nothing.
    fn fresh(&self, v: Value<'m>, args: &[Value<'m>]) -> Option<Instruction<'m>> {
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

    fn block(&mut self, b: Blk) -> Result<()> {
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
                Op::Select => self.b.select(args[0], args[1], args[2], ""),
                _ => self.integer(inst, &args)?,
            };
            return Ok(Some(out));
        }

        let out = match inst.op {
            Op::Splat if inst.ty.is_scalar() => self.get(args[0]),
            Op::Splat => self.splat(self.get(args[0]), inst.ty.lanes()),
            Op::Iota if inst.ty.is_scalar() => ty.val(0),
            Op::Iota => self.lanes(ty.scalar(), 0..inst.ty.lanes()),
            Op::Extract if f.ty(args[0]).is_scalar() => self.get(args[0]),
            Op::Extract => self.lane(self.get(args[0]), inst.imm()),
            Op::Insert if inst.ty.is_scalar() => self.get(args[1]),
            Op::Insert => {
                let (to, v) = (self.get(args[0]), self.get(args[1]));
                self.b.insert_elem(to, v, self.index(inst.imm()), "")
            }
            Op::Reduce => self.reduce(inst, self.get(args[0]))?,

            Op::GroupId => self.point[inst.sub as usize],
            Op::Grid => self.extra(4 + u32::from(inst.sub)),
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

    fn lanes(&self, elem: Type<'m>, of: impl Iterator<Item = u32>) -> Value<'m> {
        let vals: Vec<Value> = of.map(|k| elem.val(k.into())).collect();

        Value::const_vector(&vals)
    }

    fn splat(&self, v: Value<'m>, lanes: u32) -> Value<'m> {
        let none = v.ty().vector(lanes).poison();
        let one = self.b.insert_elem(none, v, self.index(0), "");
        let mask = self.lanes(self.ctx.i32(), (0..lanes).map(|_| 0));

        self.b.shuffle(one, none, mask, "")
    }

    /// Returns a lane, or a scalar itself.
    fn lane(&self, v: Value<'m>, k: u32) -> Value<'m> {
        if v.ty().is_vector() {
            self.b.extract_elem(v, self.index(k), "")
        } else {
            v
        }
    }

    fn integer(&self, inst: &Inst, args: &[Value<'m>]) -> Result<Value<'m>> {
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
            Op::MulHiU | Op::MulHiS => self.upper(inst.op == Op::MulHiS, x, y),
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
                let out = if inst.op == Op::LShr {
                    b.lshr(x, y, "")
                } else {
                    b.ashr(x, y, "")
                };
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

    /// Returns the upper half of a product.
    fn upper(&self, signed: bool, x: Value<'m>, y: Value<'m>) -> Value<'m> {
        let b = &self.b;
        let ty = x.ty();
        let bits = ty.scalar().bits();
        let twice = self.ctx.int(bits * 2);
        let wide = if ty.is_vector() {
            twice.vector(ty.len() as u32)
        } else {
            twice
        };

        let [x, y] = [x, y].map(|v| b.int_cast(v, wide, signed, ""));
        let all = b.mul(x, y, "");
        let up = b.lshr(all, repeat(wide, bits.into()), "");

        b.trunc(up, ty, "")
    }

    fn float(&self, inst: &Inst, args: &[Value<'m>]) -> Result<Value<'m>> {
        let b = &self.b;
        let (x, y) = (args[0], args.get(1).copied().unwrap_or(args[0]));
        let ty = [x.ty()];
        if ty[0].scalar().is_int() {
            return Err(Error::new("arithmetic of bf16 has to be lowered"));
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
        let math = (pairs.into_iter())
            .filter(|(from, _)| flags.has(*from))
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
            Op::FToS => self.call(intr::FPTOSI_SAT, &[ty, v.ty()], &[v])?,
            Op::FToU => self.call(intr::FPTOUI_SAT, &[ty, v.ty()], &[v])?,
            Op::FCast if from.bits() < to.bits() => b.fp_ext(v, ty, ""),
            Op::FCast => b.fp_trunc(v, ty, ""),
            _ if v.ty() == ty => v,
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

    /// Returns the memory of an `alloc`. What an earlier grid point left there is
    /// undefined, which allows LLVM to forget it.
    fn alloc(&self, v: Val) -> Result<Value<'m>> {
        let ptr = self.get(v);
        let place = self.places.iter().find(|(a, _)| *a == v);
        if matches!(place, Some((_, Place::Stack))) {
            self.call(intr::LIFETIME_START, &[ptr.ty()], &[ptr])?;
        }

        Ok(ptr)
    }

    /// Returns the memory that a pointer leads to, seen as elements of a type.
    fn cells(&self, ptr: Val, elem: Scalar) -> Result<Cells<'m>> {
        let from = self.f.inst(ptr);

        if from.op == Op::Alloc {
            let size = cell(elem);
            let own = self.ty(Ty::scalar(elem));

            return Ok(Cells {
                ptr: self.get(ptr),
                ty: if size * 8 == elem.bits() {
                    own
                } else {
                    self.ctx.int(size * 8)
                },
                bits: size * 8,
                align: from
                    .imm()
                    .saturating_mul(size)
                    .max(1)
                    .min(64)
                    .next_power_of_two(),
                shared: false,
            });
        }

        if !elem.bits().is_power_of_two() {
            return Err(Error::new(format!("buffers cannot hold {elem}")));
        }
        let align = match from.op {
            Op::Param => match self.f.params[from.imm() as usize].kind {
                ParamKind::Ptr { align, .. } => align,
                ParamKind::Scalar { .. } => 1,
            },
            _ => 1,
        };

        Ok(Cells {
            ptr: self.get(ptr),
            ty: self.ty(Ty::scalar(elem)),
            bits: elem.bits(),
            align,
            shared: true,
        })
    }

    /// Returns the address of an element, and its alignment. `always` tells that memory
    /// is accessed there for sure.
    fn address(&self, cells: &Cells<'m>, index: Val, always: bool) -> (Value<'m>, u32) {
        let b = &self.b;
        let fact = self.facts.get(index);
        let mut at = self.wide(index);
        let mut ty = cells.ty;

        if cells.bits < 8 {
            let shift = repeat(at.ty(), (8 / cells.bits).ilog2().into());
            let byte = b.lshr(at, shift, "");
            if let Some(new) = self.fresh(byte, &[at]) {
                new.set_exact(true);
            }
            at = byte;
            ty = self.ctx.i8();
        }

        // Negative elements do not exist.
        let flags = if always {
            GepFlags::INBOUNDS | GepFlags::NUW
        } else {
            GepFlags::NONE
        };
        let ptr = b.gep(ty, cells.ptr, &[at], flags, "");
        let align = (cells.bits << fact.trailing().min(16)) / 8;

        (ptr, align.max(1).min(cells.align))
    }

    /// Returns an index with 64 bits.
    fn wide(&self, index: Val) -> Value<'m> {
        let at = self.get(index);
        let i64 = self.ctx.i64();
        if at.ty().scalar() == i64 {
            return at;
        }
        if at.ty().is_vector() {
            // Gathers look for a sign extension.
            return self.b.sext(at, i64.vector(at.ty().len() as u32), "");
        }
        if self.facts.get(index).smin < 0 {
            return self.b.sext(at, i64, "");
        }

        let out = self.b.zext(at, i64, "");
        if let Some(new) = self.fresh(out, &[at]) {
            new.set_nneg(true);
        }

        out
    }

    /// Tells LLVM which loops run an access to a buffer independently.
    fn mark(&self, access: Instruction<'m>, cells: &Cells<'m>) {
        if !cells.shared {
            return;
        }

        let groups = match self.around[..] {
            [one] => one,
            _ => {
                let all: Vec<_> = self.around.iter().map(|&g| Some(g)).collect();
                Metadata::node(self.ctx, &all)
            }
        };

        access.set_meta(self.ctx.meta_kind("llvm.access.group"), Some(groups));
    }

    /// Calls an intrinsic that accesses the memory in one of its arguments.
    fn masked(
        &self,
        name: &str,
        types: &[Type<'m>],
        args: &[Value<'m>],
        (at, align): (u32, u32),
        cells: &Cells<'m>,
    ) -> Result<Value<'m>> {
        let out = self.call(name, types, args)?;
        let new = out.as_inst().expect("a call");
        let align = Attr::int(self.ctx, "align", align.into()).map_err(failed)?;
        new.add_attr(At::Param(at), align);
        self.mark(new, cells);

        Ok(out)
    }

    /// Returns the type of a value in memory.
    ///
    /// Vectors of narrow elements are whole bytes in a buffer. An integer has the same
    /// layout as their lanes, which LLVM would read and write one by one.
    fn stored(&self, cells: &Cells<'m>, ty: Ty, plain: bool) -> Result<Type<'m>> {
        if cells.bits >= 8 {
            return Ok(if ty.is_vector() {
                cells.ty.vector(ty.lanes())
            } else {
                cells.ty
            });
        }

        let all = cells.bits * ty.lanes();
        if !plain || !all.is_multiple_of(8) {
            return Err(Error::new("accesses to parts of bytes have to be lowered"));
        }

        Ok(self.ctx.int(all))
    }

    /// Converts between the type of a value and the one that it has in memory.
    fn convert(&self, v: Value<'m>, to: Type<'m>) -> Value<'m> {
        if v.ty() == to {
            v
        } else if v.ty().is_vector() == to.is_vector() && v.ty().scalar().is_int() {
            self.b.int_cast(v, to, false, "")
        } else {
            self.b.bitcast(v, to, "")
        }
    }

    fn load(&mut self, inst: &Inst, args: &[Val]) -> Result<Value<'m>> {
        let to = self.ty(inst.ty);
        let lanes = inst.ty.lanes();
        let cells = self.cells(args[0], inst.ty.elem())?;
        let near = self.f.ty(args[1]).is_scalar();
        let mask = args.get(2).map(|&m| self.get(m));
        let from = self.stored(&cells, inst.ty, near && mask.is_none())?;
        let (ptr, align) = self.address(&cells, args[1], near && mask.is_none());

        let out = match mask {
            None if near => {
                let out = self.b.load(from, ptr, "");
                let new = out.as_inst().expect("a load");
                new.set_align(align);
                self.mark(new, &cells);
                if cells.shared {
                    self.promise(new, inst.flags);
                }
                out
            }

            Some(mask) if !inst.ty.is_vector() => {
                let before = self.here();
                let exit = self.guard(mask);
                let new = self.b.load(from, ptr, "");
                new.as_inst().expect("a load").set_align(align);
                self.mark(new.as_inst().expect("a load"), &cells);
                let then = self.here();
                self.b.br(exit);

                self.b.at_end(exit);
                let phi = self.b.phi(from, "");
                phi.add_incoming(&[(from.null(), before), (new, then)]);
                *phi
            }

            _ => {
                let mask = mask.unwrap_or_else(|| self.ctx.i1().vector(lanes).ones());
                let name = if near {
                    intr::MASKED_LOAD
                } else {
                    intr::MASKED_GATHER
                };
                let args = [ptr, mask, from.null()];
                self.masked(name, &[from, ptr.ty()], &args, (0, align), &cells)?
            }
        };

        Ok(self.convert(out, to))
    }

    /// Tells LLVM what holds for each number in a buffer.
    fn promise(&self, load: Instruction<'m>, flags: Flags) {
        let empty = Some(Metadata::node(self.ctx, &[]));
        load.set_meta(self.ctx.meta_kind("noundef"), empty);
        if flags.has(Flags::INVARIANT) {
            load.set_meta(self.ctx.meta_kind("invariant.load"), empty);
        }
    }

    /// Goes on in a block that runs only if a condition holds. Returns the one after it.
    fn guard(&mut self, cond: Value<'m>) -> Block<'m> {
        let then = self.kernel.append_block("");
        let exit = self.kernel.append_block("");
        self.b.cond_br(cond, then, exit);
        self.b.at_end(then);

        exit
    }

    fn store(&mut self, inst: &Inst, args: &[Val]) -> Result<()> {
        let ty = self.f.ty(args[2]);
        let cells = self.cells(args[0], ty.elem())?;
        let near = self.f.ty(args[1]).is_scalar();
        let mask = (inst.op == Op::StoreMask).then(|| self.get(args[3]));
        let to = self.stored(&cells, ty, near && mask.is_none())?;
        let (ptr, align) = self.address(&cells, args[1], near && mask.is_none());
        let v = self.convert(self.get(args[2]), to);

        if near && (mask.is_none() || !ty.is_vector()) {
            let exit = mask.map(|mask| self.guard(mask));
            let new = self.b.store(v, ptr);
            new.set_align(align);
            self.mark(new, &cells);

            if let Some(exit) = exit {
                self.b.br(exit);
                self.b.at_end(exit);
            }
            return Ok(());
        }

        let mask = mask.unwrap_or_else(|| self.ctx.i1().vector(ty.lanes()).ones());
        let name = if near {
            intr::MASKED_STORE
        } else {
            intr::MASKED_SCATTER
        };
        self.masked(name, &[to, ptr.ty()], &[v, ptr, mask], (1, align), &cells)?;

        Ok(())
    }

    /// Changes elements atomically, one after another.
    ///
    /// Nothing else is ordered by it, since grid points share only what atomics change.
    fn atomic(&mut self, inst: &Inst, args: &[Val]) -> Result<Value<'m>> {
        let elem = inst.ty.elem();
        let cells = self.cells(args[0], elem)?;
        if cells.bits != elem.bits() || cells.bits < 8 || elem == Scalar::BF16 {
            return Err(Error::new(format!("no atomic operation on {elem}")));
        }
        if cells.align < cells.bits / 8 {
            return Err(Error::new("atomic operations need aligned elements"));
        }

        let near = self.f.ty(args[1]).is_scalar();
        let (first, _) = self.address(&cells, args[1], true);
        let vals: Vec<Value> = args[2..].iter().map(|&a| self.get(a)).collect();
        let mut out = self.ty(inst.ty).poison();

        for k in 0..inst.ty.lanes() {
            let ptr = if near {
                self.b.inbounds_gep(cells.ty, first, &[self.index(k)], "")
            } else {
                self.lane(first, k)
            };
            let one: Vec<Value> = vals.iter().map(|&v| self.lane(v, k)).collect();

            let old = if inst.op == Op::Cas {
                self.exchange(ptr, one[0], one[1]).0
            } else {
                self.combine(inst, ptr, one[0])?
            };
            out = if inst.ty.is_vector() {
                self.b.insert_elem(out, old, self.index(k), "")
            } else {
                old
            };
        }

        Ok(out)
    }

    /// Replaces an element that has the bits of `old`. Returns the bits that it had, and
    /// whether it was replaced.
    fn exchange(&self, ptr: Value<'m>, old: Value<'m>, new: Value<'m>) -> (Value<'m>, Value<'m>) {
        let ty = old.ty();
        let bits = match ty.kind() {
            TypeKind::Half => self.ctx.i16(),
            TypeKind::Float => self.ctx.i32(),
            TypeKind::Double => self.ctx.i64(),
            _ => ty,
        };

        let [old, new] = [old, new].map(|v| self.cast_bits(v, bits));
        let order = (Ordering::Monotonic, Ordering::Monotonic);
        let pair = self.b.cmpxchg(ptr, old, new, order, SyncScope::SYSTEM);
        let was = self.b.extract(*pair, 0, "");

        (self.cast_bits(was, ty), self.b.extract(*pair, 1, ""))
    }

    /// Reinterprets a scalar.
    fn cast_bits(&self, v: Value<'m>, to: Type<'m>) -> Value<'m> {
        if v.ty() == to {
            v
        } else {
            self.b.bitcast(v, to, "")
        }
    }

    /// Combines one element with a value, and returns the old one.
    fn combine(&mut self, inst: &Inst, ptr: Value<'m>, v: Value<'m>) -> Result<Value<'m>> {
        let op = match inst.monoid() {
            Op::Select => RmwOp::Xchg,
            Op::Add => RmwOp::Add,
            Op::And => RmwOp::And,
            Op::Or => RmwOp::Or,
            Op::Xor => RmwOp::Xor,
            Op::UMin => RmwOp::UMin,
            Op::UMax => RmwOp::UMax,
            Op::SMin => RmwOp::Min,
            Op::SMax => RmwOp::Max,
            Op::FAdd => RmwOp::FAdd,
            Op::FMin => RmwOp::FMinimumNum,
            Op::FMax => RmwOp::FMaximumNum,
            _ => return self.combine_loop(inst, ptr, v),
        };
        let out = (self.b).atomic_rmw(op, ptr, v, Ordering::Monotonic, SyncScope::SYSTEM);

        Ok(*out)
    }

    /// Combines through an operation that has no atomic form, until nothing else changed
    /// the element in between.
    fn combine_loop(&mut self, inst: &Inst, ptr: Value<'m>, v: Value<'m>) -> Result<Value<'m>> {
        let ty = v.ty();
        let first = self.b.load(ty, ptr, "");
        let load = first.as_inst().expect("a load");
        load.set_ordering(Ordering::Monotonic);
        load.set_align(inst.ty.elem().bits() / 8);

        let before = self.here();
        let body = self.kernel.append_block("");
        let exit = self.kernel.append_block("");
        self.b.br(body);

        self.b.at_end(body);
        let old = self.b.phi(ty, "");
        let one = Inst::new(inst.monoid(), Ty::VOID, &[]);
        let new = if ty.is_int() {
            self.integer(&one, &[*old, v])?
        } else {
            self.float(&one, &[*old, v])?
        };
        let (was, done) = self.exchange(ptr, *old, new);
        old.add_incoming(&[(first, before), (was, body)]);
        self.b.cond_br(done, exit, body);

        self.b.at_end(exit);

        Ok(was)
    }
}

/// Returns an integer constant, in every lane of a vector.
fn repeat<'m>(ty: Type<'m>, bits: u64) -> Value<'m> {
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
