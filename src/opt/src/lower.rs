//! What a device lacks, in terms of what it has.
//!
//! - Functions of single precision become polynomials.
//! - Half precision without hardware, and always bfloat16, computes in single
//!   precision. Backends see bfloat16 only as 16 bits that move.
//! - Elements of less than a byte are read from, and combined into, larger ones.

use yo_ana::Facts;
use yo_device::{Caps, Kind};
use yo_yl::{Blk, Builder, Class, Flags, Func, Inst, Op, Scalar, Ty, Val};

use crate::{math, rebuild::rebuild};

/// Returns an equivalent kernel that only needs what the device has.
pub fn lower(f: &Func, caps: &Caps) -> Func {
    let soft = |t: Scalar| t == Scalar::BF16 || t == Scalar::F16 && !caps.f16;
    let mut wide = false;
    let mut narrow = false;
    f.walk(Blk::ENTRY, &mut |v| {
        let types = (f.args(v).iter().map(|&a| f.ty(a))).chain([f.ty(v)]);
        for ty in types {
            wide |= soft(ty.elem());
            narrow |= ty.elem().is_int() && ty.elem().bits() < 8;
        }
    });
    let mut out = if wide {
        rebuild(f, &mut |c, v| {
            let inst = *c.src.inst(v);
            let from = c.src.args(v).last().map(|&a| c.src.ty(a).elem());
            let any = soft(inst.ty.elem()) || from.is_some_and(soft);
            let math = inst.op.has(Class::ELEM | Class::FLOAT)
                || matches!(inst.op, Op::SToF | Op::UToF | Op::Reduce);
            if !any || !math {
                return None;
            }
            let args = c.args(v);
            Some(widened(&mut c.b, &inst, &args, &soft))
        })
    } else {
        f.clone()
    };

    out = rebuild(&out, &mut |c, v| {
        let inst = *c.src.inst(v);
        let cheap = caps.native_math && inst.flags.has(Flags::AFN) && inst.op != Op::Tanh;
        if !inst.op.has(Class::ELEM | Class::FLOAT) || cheap {
            return None;
        }
        let args = c.args(v);
        math::expand(&mut c.b, &inst, &args)
    });
    if narrow {
        out = packed_memory(&out, caps);
    }

    out
}

/// Computes an operation in single precision.
fn widened(b: &mut Builder, inst: &Inst, args: &[Val], soft: &dyn Fn(Scalar) -> bool) -> Val {
    let args: Vec<Val> = (args.iter())
        .map(|&a| {
            if soft(b.ty(a).elem()) {
                to_single(b, a)
            } else {
                a
            }
        })
        .collect();
    let to = inst.ty.elem();
    let elem = if soft(to) { Scalar::F32 } else { to };
    let ty = inst.ty.with(elem);
    let out = if inst.op == Op::FCast {
        let from = b.ty(args[0]).elem();
        if from == elem {
            args[0]
        } else {
            b.push(Inst::new(Op::FCast, ty, &args))
        }
    } else {
        let new = Inst::new(inst.op, ty, &args).with_flags(inst.flags);
        let new = new.with_sub(inst.sub);
        b.push(if args.len() <= 2 {
            new.with_imm(inst.imm())
        } else {
            new
        })
    };

    if soft(to) {
        from_single(b, out, to)
    } else {
        out
    }
}

fn to_single(b: &mut Builder, v: Val) -> Val {
    if b.ty(v).elem() == Scalar::F16 {
        return b.cast(Op::FCast, v, Scalar::F32);
    }
    let ty = b.ty(v).with(Scalar::I32);
    let bits = b.cast(Op::Bitcast, v, Scalar::I16);
    let bits = b.cast(Op::Zext, bits, Scalar::I32);
    let shift = b.int(ty, 16);
    let bits = b.binary(Op::Shl, bits, shift);

    b.cast(Op::Bitcast, bits, Scalar::F32)
}

fn from_single(b: &mut Builder, v: Val, to: Scalar) -> Val {
    if to == Scalar::F16 {
        return b.cast(Op::FCast, v, Scalar::F16);
    }
    // Adding just below one half rounds up; an odd result makes ties round to even.
    let ty = b.ty(v).with(Scalar::I32);
    let nan = b.binary(Op::FNe, v, v);
    let bits = b.cast(Op::Bitcast, v, Scalar::I32);
    let [sixteen, one, below, quiet] = [16, 1, 0x7FFF, 0x7FC0].map(|c| b.int(ty, c));
    let odd = b.binary(Op::LShr, bits, sixteen);
    let odd = b.binary(Op::And, odd, one);
    let sum = b.binary(Op::Add, bits, below);
    let sum = b.binary(Op::Add, sum, odd);
    let out = b.binary(Op::LShr, sum, sixteen);
    let out = b.select(nan, quiet, out);
    let out = b.cast(Op::Trunc, out, Scalar::I16);

    b.cast(Op::Bitcast, out, to)
}

/// Reads and writes elements of less than a byte through larger ones.
fn packed_memory(f: &Func, caps: &Caps) -> Func {
    let facts = Facts::new(f);
    let unit = match caps.kind {
        Kind::Cpu => Scalar::I8,
        Kind::Gpu => Scalar::I32,
    };

    rebuild(f, &mut |c, v| {
        let inst = *c.src.inst(v);
        let old = c.src.args(v);
        let ty = match inst.op {
            Op::Load | Op::LoadMask => inst.ty,
            Op::Store | Op::StoreMask => c.src.ty(old[2]),
            _ => return None,
        };
        let elem = ty.elem();
        let local = c.src.inst(old[0]).op == Op::Alloc;
        if !elem.is_int() || elem.bits() >= 8 || local {
            return None;
        }
        let index = c.src.ty(old[1]);
        let near = index.is_scalar() && ty.is_vector();
        let whole = facts.get(old[1]).trailing() >= (8 / elem.bits()).ilog2()
            && (ty.lanes() * elem.bits()).is_multiple_of(8);
        let masked = matches!(inst.op, Op::LoadMask | Op::StoreMask);
        // Vectors that start and end at a byte have the layout of memory.
        if near && whole && !masked && caps.kind == Kind::Cpu {
            return None;
        }

        let args = c.args(v);
        let b = &mut c.b;
        let mask = masked.then(|| args[args.len() - 1]);
        let one = Ty::scalar(elem);
        let mut out = b.bits(ty, 0);
        for k in 0..ty.lanes() {
            let at = if near {
                let k = b.int(index, i64::from(k));
                b.binary(Op::Add, args[1], k)
            } else {
                lane(b, args[1], k)
            };
            let mask = mask.map(|m| lane(b, m, k));
            if matches!(inst.op, Op::Load | Op::LoadMask) {
                let x = read(b, args[0], at, one, unit, mask);
                out = if ty.is_scalar() {
                    x
                } else {
                    b.push(Inst::new(Op::Insert, ty, &[out, x]).with_imm(k))
                };
            } else {
                let x = lane(b, args[2], k);
                write(b, args[0], at, x, unit, mask);
            }
        }

        Some(if inst.ty == Ty::VOID { Val::NONE } else { out })
    })
}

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
    let word = b.binary(Op::LShr, at, log);
    let rest = b.binary(Op::And, at, mask);
    let shift = b.binary(Op::Mul, rest, width);

    (word, b.resize(shift, false, unit))
}

fn read(b: &mut Builder, ptr: Val, at: Val, ty: Ty, unit: Scalar, mask: Option<Val>) -> Val {
    let (word, shift) = locate(b, at, ty.elem(), unit);
    let unit = Ty::scalar(unit);
    let bits = match mask {
        Some(mask) => b.load_mask(unit, ptr, word, mask),
        None => b.load(unit, ptr, word),
    };
    let bits = b.binary(Op::LShr, bits, shift);

    b.cast(Op::Trunc, bits, ty.elem())
}

fn write(b: &mut Builder, ptr: Val, at: Val, v: Val, unit: Scalar, mask: Option<Val>) {
    // Neighbors may belong to other threads, so single bits change atomically.
    let elem = b.ty(v).elem();
    let (word, shift) = locate(b, at, elem, unit);
    let ty = Ty::scalar(unit);
    let ones = b.bits(ty, elem.mask());
    let hole = b.binary(Op::Shl, ones, shift);
    let all = b.bits(ty, u64::MAX);
    let keep = b.binary(Op::Xor, hole, all);
    let v = b.cast(Op::Zext, v, unit);
    let v = b.binary(Op::Shl, v, shift);
    let put = move |b: &mut Builder, keep: Val, v: Val| {
        for (op, x) in [(Op::And, keep), (Op::Or, v)] {
            b.push(Inst::new(Op::Atomic, ty, &[ptr, word, x]).with_sub(op as u8));
        }
    };
    match mask {
        None => put(b, keep, v),
        Some(mask) => {
            b.branch(
                mask,
                |b| {
                    put(b, keep, v);
                    vec![]
                },
                |_| vec![],
            );
        }
    }
}
