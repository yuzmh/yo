//! What a device lacks, in terms of what it has.
//!
//! - Half precision without hardware, and always bfloat16, computes in single
//!   precision. Backends see bfloat16 only as 16 bits that move.
//! - Functions of single precision become polynomials. Those of half precision go
//!   through single precision. Those of double precision stay: a CPU calls its C
//!   library for each lane, and other backends have to refuse them.
//! - Quotients and remainders by constants become products on GPUs, see [`div`].
//! - Operations on bits and lanes become simpler ones on GPUs, see [`word`].
//! - Elements of less than a byte are read from, and combined into, larger ones.
//!
//! Most of it is rules, see [`math`], [`small`] and [`div`]. A matcher has those that a kind
//! of device needs. Each operation of a result is lowered too, before it is appended.

use std::{borrow::Cow, sync::OnceLock};

use yo_ana::Facts;
use yo_device::{Caps, Kind};
use yo_rule::{Found, Guard, Match, Matcher, Rule, Src, Type};
use yo_yl::{Blk, Builder, Class, Flags, Func, Inst, Op, Scalar, Ty, Val};

use crate::{
    copy::{Copier, rebuild},
    div,
    lang::{View, literal, ty},
    math, small, word,
};

/// The functions that devices may have.
const NATIVE: [Op; 6] = [Op::Exp, Op::Exp2, Op::Log, Op::Log2, Op::Sin, Op::Cos];

/// Returns an equivalent kernel that only needs what the device has.
pub fn lower(f: &Func, caps: &Caps) -> Func {
    lowered(f, caps).unwrap_or_else(|| f.clone())
}

/// Returns what [`lower`] does, or `None` if the device has all that the kernel
/// needs.
pub(crate) fn lowered(f: &Func, caps: &Caps) -> Option<Func> {
    let low = Lower {
        caps,
        rules: rules(caps),
    };

    let mut replaced = false;
    let mut quotients = false;
    let mut words = false;
    let mut packed = false;

    f.walk(Blk::ENTRY, &mut |v| {
        replaced |= low.is_small(f, v) || matches!(low.find(f, v), Found::Rule(_));
        quotients |= caps.kind == Kind::Gpu && div::is_by_const(f, v);
        words |= caps.kind == Kind::Gpu && word::is_missing(f.inst(v).op);
        packed |= packed_ty(f, v).is_some();
    });

    let mut out = Cow::Borrowed(f);

    if replaced {
        out = Cow::Owned(rebuild(&out, &mut |c, v| low.replace(c, v)));
    }

    if quotients {
        out = Cow::Owned(div::expand(&out));
    }

    if words {
        out = Cow::Owned(word::expand(&out));
    }

    if packed {
        out = Cow::Owned(widen_memory(&out, caps));
    }

    match out {
        Cow::Borrowed(_) => None,
        Cow::Owned(out) => Some(out),
    }
}

/// Returns the rules for what a device lacks. Every kind of device has one matcher,
/// which is compiled once.
fn rules(caps: &Caps) -> &'static Matcher<Op> {
    static KINDS: [OnceLock<Matcher<Op>>; 8] = [const { OnceLock::new() }; 8];

    let is_gpu = caps.kind == Kind::Gpu;
    let kind = [caps.f16, caps.native_math, is_gpu]
        .iter()
        .fold(0, |k, &has| 2 * k + usize::from(has));

    KINDS[kind].get_or_init(|| {
        let native = if caps.native_math { math::NATIVE } else { &[] };
        let div = if is_gpu { div::DIV } else { &[] };

        let is_f16 = |g: &Guard<Op>| matches!(*g, Guard::Is(_, ty::f16));
        let lacks = |r: &&Rule<Op>| !caps.f16 || !r.guards.iter().any(is_f16);

        let all = native
            .iter()
            .chain(math::MATH)
            .chain(small::SMALL)
            .chain(div);

        Matcher::new::<View<'static>>(all.filter(lacks)).at_any_cost()
    })
}

/// Lowers operations for one device.
struct Lower<'a> {
    caps: &'a Caps,
    rules: &'static Matcher<Op>,
}

impl Lower<'_> {
    /// Finds the rule for a value.
    fn find(&self, f: &Func, v: Val) -> Found<'static, Op, Val> {
        if self.has(f.inst(v)) {
            return Found::Nothing;
        }

        let view = View {
            func: f,
            facts: &[],
            uses: &[],
        };

        self.rules.find(&view, v)
    }

    /// Appends an operation, or what a rule makes of it.
    fn emit(&self, b: &mut Builder, inst: Inst) -> Val {
        let v = b.func_mut().draft(inst);

        let Found::Rule(found) = self.find(b.func(), v) else {
            let at = b.block();
            b.func_mut().place(at, v);

            return v;
        };

        let mut done = vec![Val::NONE; found.to.calls.len()];

        self.source(b, &found, &mut done, found.to.root, Type::Of(0))
    }

    /// Returns an operand in the result of a rule. `done` has the operations that were
    /// appended.
    fn source(
        &self,
        b: &mut Builder,
        found: &Match<'_, Op, Val>,
        done: &mut [Val],
        src: Src,
        ty: Type,
    ) -> Val {
        let vars = found.vars();
        let root = *b.func().inst(vars[0]);

        let typed = |b: &Builder, ty| {
            root.ty.with(match ty {
                Type::Of(v) => b.ty(vars[v as usize]).elem(),
                Type::Truth => Scalar::BOOL,
                Type::Is(code) => Scalar::from_code(code),
            })
        };

        let k = match src {
            Src::Var(v) => return vars[v as usize],
            Src::Lit(lit) => {
                let ty = typed(b, ty);
                return b.bits(ty, literal(lit, ty.elem()).expect("numbers fit their type"));
            }
            Src::Bits(v) => {
                let (ty, of) = (typed(b, ty), typed(b, Type::Of(v)));
                return b.bits(ty, of.elem().bits().into());
            }
            Src::Step(k) => k as usize,
        };

        if done[k] != Val::NONE {
            return done[k];
        }

        let call = &found.to.calls[k];
        let args = call.args();

        // The arm that is seldom needed must not use the condition and other arm later.
        if call.op == Op::If {
            let cond = self.source(b, found, done, args[0], Type::Truth);
            let other = self.source(b, found, done, args[2], call.arg);
            let mut inner = done.to_vec();

            let any = if b.ty(cond).is_tile() {
                let rank = b.func().shape(b.ty(cond)).dims().len();
                b.reduce(Op::Or, cond, (1 << rank) - 1)
            } else if b.ty(cond).is_scalar() {
                cond
            } else {
                b.reduce(Op::Or, cond, 1)
            };

            let out = b.branch(
                any,
                |b| {
                    let then = self.source(b, found, &mut inner, args[1], call.arg);

                    vec![b.select(cond, then, other)]
                },
                |_| vec![other],
            );

            done[k] = out[0];

            return out[0];
        }

        let mut vals = [Val::NONE; 3];

        for (n, &a) in args.iter().enumerate() {
            let is_cond = call.op == Op::Select && n == 0;
            let ty = if is_cond { Type::Truth } else { call.arg };

            vals[n] = self.source(b, found, done, a, ty);
        }

        // Flags of other kinds of numbers have the same bits.
        let same = root.op.has(Class::FLOAT) && call.op.has(Class::FLOAT);
        let keep = if same { call.keep & root.flags.0 } else { 0 };

        let inst = Inst::new(call.op, typed(b, call.ty), &vals[..args.len()])
            .with_flags(Flags(call.flags | keep));

        done[k] = self.emit(b, inst);

        done[k]
    }

    /// Returns whether a device cannot compute with a floating-point type of 16 bits.
    fn is_soft(&self, elem: Scalar) -> bool {
        elem == Scalar::BF16 || elem == Scalar::F16 && !self.caps.f16
    }

    /// Returns whether an instruction is a function that the device has. They are
    /// approximated, and define the power only for positive numbers.
    fn has(&self, inst: &Inst) -> bool {
        NATIVE.contains(&inst.op) && self.caps.native_math && inst.flags.has(Flags::AFN)
    }

    /// Returns whether an instruction computes with a soft type, or is a function of half
    /// precision that the device lacks. Loads, stores and choices only move the bits.
    fn is_small(&self, f: &Func, v: Val) -> bool {
        let inst = f.inst(v);
        let math = inst.op.has(Class::ELEM | Class::FLOAT)
            || matches!(inst.op, Op::SToF | Op::UToF | Op::Reduce);

        // The operands have one type, but comparisons and casts have another result.
        math && (self.is_soft(inst.ty.elem())
            || self.is_soft(f.ty(f.args(v)[0]).elem())
            || inst.ty.elem() == Scalar::F16 && is_function(inst.op) && !self.has(inst))
    }

    /// Returns what takes the place of an instruction, or `None` if it stays. Small
    /// floats compute in single precision, between conversions.
    fn replace(&self, c: &mut Copier<'_>, v: Val) -> Option<Val> {
        let small = self.is_small(c.src, v);
        let by_rule = matches!(self.find(c.src, v), Found::Rule(_));

        if !small && !by_rule {
            return None;
        }

        let inst = c.src.inst(v);
        let to = inst.ty.elem();
        let mut args = c.args(v);
        let b = &mut c.b;

        let is_small = |t: Scalar| matches!(t, Scalar::F16 | Scalar::BF16);
        let cast = |b: &mut Builder, v, to| {
            let ty = b.ty(v).with(to);
            self.emit(b, Inst::new(Op::FCast, ty, &[v]))
        };

        // What single precision does not have to stand between.
        let direct = by_rule || inst.op == Op::FCast && to == Scalar::F32;

        if !direct {
            for a in &mut args {
                if is_small(b.ty(*a).elem()) {
                    *a = cast(b, *a, Scalar::F32);
                }
            }

            if inst.op == Op::FCast {
                return Some(cast(b, args[0], to));
            }
        }

        let narrows = !direct && is_small(to);
        let elem = if narrows { Scalar::F32 } else { to };

        let mut new = b.func_mut().make(inst.op, inst.ty.with(elem), &args);
        (new.flags, new.sub) = (inst.flags, inst.sub);

        if args.len() <= 2 {
            new = new.with_imm(inst.imm());
        }

        if narrows && self.is_cheap_enough(inst.op, to) {
            new.flags = new.flags | Flags::AFN;
        }

        let out = self.emit(b, new);

        Some(if narrows { cast(b, out, to) } else { out })
    }

    /// Returns whether the cheap version of a function in single precision still has more
    /// digits than a small float needs.
    fn is_cheap_enough(&self, op: Op, to: Scalar) -> bool {
        match op {
            Op::Pow => true,
            // No number of half precision is too large for the cheap reduction, but the
            // functions of devices are worse.
            Op::Sin | Op::Cos => to == Scalar::F16 && !self.caps.native_math,
            _ => false,
        }
    }
}

/// Returns whether an operation is a function that only single precision has.
fn is_function(op: Op) -> bool {
    op == Op::Tanh || op == Op::Pow || NATIVE.contains(&op)
}

// Elements of less than a byte.

/// Returns the type that an instruction reads or writes, if its elements are packed
/// into bytes. Memory of the group or thread is up to the backend.
fn packed_ty(f: &Func, v: Val) -> Option<Ty> {
    let args = f.args(v);

    let ty = match f.inst(v).op {
        Op::Load | Op::LoadMask => f.ty(v),
        Op::Store | Op::StoreMask => f.ty(args[2]),
        _ => return None,
    };

    let elem = ty.elem();
    let local = f.inst(args[0]).op == Op::Alloc;

    (elem.is_int() && elem.bits() < 8 && !local).then_some(ty)
}

/// Reads and writes packed elements through bytes or words, lane by lane.
fn widen_memory(f: &Func, caps: &Caps) -> Func {
    let facts = Facts::new(f);
    let unit = match caps.kind {
        Kind::Cpu => Scalar::I8,
        Kind::Gpu => Scalar::I32,
    };

    rebuild(f, &mut |c, v| {
        let ty = packed_ty(c.src, v)?;
        let elem = ty.elem();
        let op = c.src.inst(v).op;
        let masked = matches!(op, Op::LoadMask | Op::StoreMask);

        // A scalar index with a vector addresses neighbors.
        let first = c.src.args(v)[1];
        let index = c.src.ty(first);
        let near = index.is_scalar() && ty.is_vector();

        // Vectors that start and end at a byte have the layout of memory.
        let whole = facts.get(first).trailing() >= (8 / elem.bits()).ilog2()
            && (ty.lanes() * elem.bits()).is_multiple_of(8);

        if near && whole && !masked && caps.kind == Kind::Cpu {
            return None;
        }

        let args = c.args(v);
        let b = &mut c.b;

        let mask = masked.then(|| args[args.len() - 1]);
        let mut out = b.bits(ty, 0);

        for k in 0..ty.lanes() {
            let at = if near {
                let k = b.int(index, i64::from(k));
                b.binary(Op::Add, args[1], k)
            } else {
                lane(b, args[1], k)
            };

            let mask = mask.map(|m| lane(b, m, k));

            if matches!(op, Op::Store | Op::StoreMask) {
                let x = lane(b, args[2], k);
                write(b, args[0], at, x, unit, mask);
                continue;
            }

            let x = read(b, args[0], at, elem, unit, mask);

            out = if ty.is_scalar() {
                x
            } else {
                b.push(Inst::new(Op::Insert, ty, &[out, x]).with_imm(k))
            };
        }

        Some(match op {
            Op::Load | Op::LoadMask => out,
            _ => Val::NONE,
        })
    })
}

/// Returns one lane of a vector, or a scalar itself.
fn lane(b: &mut Builder, v: Val, k: u32) -> Val {
    let ty = b.ty(v);

    if ty.is_scalar() {
        return v;
    }

    b.push(Inst::new(Op::Extract, Ty::scalar(ty.elem()), &[v]).with_imm(k))
}

/// Returns the index of the unit that holds an element, and its lowest bit there.
fn locate(b: &mut Builder, at: Val, elem: Scalar, unit: Scalar) -> (Val, Val) {
    let ty = b.ty(at);
    let per = i64::from(unit.bits() / elem.bits());

    let log = b.int(ty, i64::from(per.ilog2()));
    let mask = b.int(ty, per - 1);
    let width = b.int(ty, i64::from(elem.bits()));

    // A pointer may lead into the middle of a buffer, so an index has a sign.
    let word = b.binary(Op::AShr, at, log);
    let rest = b.binary(Op::And, at, mask);
    let shift = b.binary(Op::Mul, rest, width);

    (word, b.resize(shift, false, unit))
}

/// Reads one element, or gives zero if the mask is false.
fn read(b: &mut Builder, ptr: Val, at: Val, elem: Scalar, unit: Scalar, mask: Option<Val>) -> Val {
    let (word, shift) = locate(b, at, elem, unit);
    let ty = Ty::scalar(unit);

    let bits = match mask {
        Some(mask) => b.load_mask(ty, ptr, word, mask),
        None => b.load(ty, ptr, word),
    };
    let bits = b.binary(Op::LShr, bits, shift);

    b.cast(Op::Trunc, bits, elem)
}

/// Writes one element, unless the mask is false. Neighbors in the unit may belong to
/// other threads, so atomics change its bits.
fn write(b: &mut Builder, ptr: Val, at: Val, v: Val, unit: Scalar, mask: Option<Val>) {
    let elem = b.ty(v).elem();
    let (word, shift) = locate(b, at, elem, unit);
    let ty = Ty::scalar(unit);

    let ones = b.bits(ty, elem.mask());
    let hole = b.binary(Op::Shl, ones, shift);
    let all = b.bits(ty, u64::MAX);
    let keep = b.binary(Op::Xor, hole, all);

    let v = b.cast(Op::Zext, v, unit);
    let v = b.binary(Op::Shl, v, shift);

    let put = |b: &mut Builder| {
        for (op, x) in [(Op::And, keep), (Op::Or, v)] {
            b.push(Inst::new(Op::Atomic, ty, &[ptr, word, x]).with_sub(op as u8));
        }

        Vec::new()
    };

    match mask {
        Some(mask) => b.branch(mask, put, |_| Vec::new()),
        None => put(b),
    };
}
