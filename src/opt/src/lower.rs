//! What a device lacks, in terms of what it has.
//!
//! - Half precision without hardware, and always bfloat16, computes in single
//!   precision. Backends see bfloat16 only as 16 bits that move.
//! - Functions of single precision become the polynomials of [`math`].
//! - Elements of less than a byte are read from, and combined into, larger ones.
//!
//! Each is a pass of its own, which only runs if it has something to do.

use std::borrow::Cow;

use yo_ana::Facts;
use yo_device::{Caps, Kind};
use yo_yl::{Blk, Builder, Class, Flags, Func, Inst, Op, Scalar, Ty, Val};

use crate::{math, rebuild::rebuild};

/// Returns an equivalent kernel that only needs what the device has.
pub fn lower(f: &Func, caps: &Caps) -> Func {
    lowered(f, caps).unwrap_or_else(|| f.clone())
}

/// Returns what [`lower`] does, or `None` if the device has all that the kernel
/// needs.
pub(crate) fn lowered(f: &Func, caps: &Caps) -> Option<Func> {
    let mut soft = false;
    let mut functions = false;
    let mut packed = false;

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        let elem = inst.ty.elem();

        soft |= is_soft_math(f, v, caps);
        functions |= (elem == Scalar::F32 || is_soft(elem, caps)) && lacks_function(inst, caps);
        packed |= packed_ty(f, v).is_some();
    });

    let mut out = Cow::Borrowed(f);

    // Functions of small floats become functions of single precision first.
    if soft {
        out = Cow::Owned(widen_floats(&out, caps));
    }

    if functions {
        out = Cow::Owned(expand_functions(&out, caps));
    }

    if packed {
        out = Cow::Owned(widen_memory(&out, caps));
    }

    match out {
        Cow::Borrowed(_) => None,
        Cow::Owned(out) => Some(out),
    }
}

// Functions of single precision.

/// Returns whether a function has to be expanded, if it is one of single precision.
fn lacks_function(inst: &Inst, caps: &Caps) -> bool {
    let native = caps.native_math && inst.flags.has(Flags::AFN) && inst.op != Op::Tanh;

    math::is_function(inst) && !native
}

/// Replaces the functions of single precision.
fn expand_functions(f: &Func, caps: &Caps) -> Func {
    rebuild(f, &mut |c, v| {
        let inst = c.src.inst(v);

        if inst.ty.elem() != Scalar::F32 || !lacks_function(inst, caps) {
            return None;
        }

        let args = c.args(v);

        Some(math::expand(&mut c.b, inst, &args))
    })
}

// Small floats.

/// Returns whether a device cannot compute with a floating-point type of 16 bits.
fn is_soft(elem: Scalar, caps: &Caps) -> bool {
    elem == Scalar::BF16 || elem == Scalar::F16 && !caps.f16
}

/// Returns whether an instruction computes with a soft type. Loads, stores and
/// choices only move the bits.
fn is_soft_math(f: &Func, v: Val, caps: &Caps) -> bool {
    let inst = f.inst(v);
    let math = inst.op.has(Class::ELEM | Class::FLOAT)
        || matches!(inst.op, Op::SToF | Op::UToF | Op::Reduce);

    if !math {
        return false;
    }

    // The operands have one type, but comparisons and casts have another result.
    let from = f.ty(f.args(v)[0]).elem();

    is_soft(inst.ty.elem(), caps) || is_soft(from, caps)
}

/// Computes with soft types in single precision, between conversions.
fn widen_floats(f: &Func, caps: &Caps) -> Func {
    rebuild(f, &mut |c, v| {
        if !is_soft_math(c.src, v, caps) {
            return None;
        }

        let inst = c.src.inst(v);
        let mut args = c.args(v);
        let b = &mut c.b;

        for a in &mut args {
            if is_soft(b.ty(*a).elem(), caps) {
                *a = to_single(b, *a);
            }
        }

        let to = inst.ty.elem();
        let soft = is_soft(to, caps);
        let elem = if soft { Scalar::F32 } else { to };

        let out = if inst.op == Op::FCast {
            b.cast(Op::FCast, args[0], elem)
        } else {
            let mut new = Inst::new(inst.op, inst.ty.with(elem), &args)
                .with_flags(inst.flags)
                .with_sub(inst.sub);

            if args.len() <= 2 {
                new = new.with_imm(inst.imm());
            }

            b.push(new)
        };

        Some(if soft { from_single(b, out, to) } else { out })
    })
}

/// Converts a small float to single precision, exactly.
fn to_single(b: &mut Builder, v: Val) -> Val {
    if b.ty(v).elem() == Scalar::F16 {
        return b.cast(Op::FCast, v, Scalar::F32);
    }

    // The bits of bfloat16 are the upper half.
    let bits = b.cast(Op::Bitcast, v, Scalar::I16);
    let bits = b.cast(Op::Zext, bits, Scalar::I32);

    let shift = b.int(b.ty(bits), 16);
    let bits = b.binary(Op::Shl, bits, shift);

    b.cast(Op::Bitcast, bits, Scalar::F32)
}

/// Rounds a number of single precision to a small float, ties to even.
fn from_single(b: &mut Builder, v: Val, to: Scalar) -> Val {
    if to == Scalar::F16 {
        return b.cast(Op::FCast, v, Scalar::F16);
    }

    let nan = b.binary(Op::FNe, v, v);
    let bits = b.cast(Op::Bitcast, v, Scalar::I32);
    let ty = b.ty(bits);

    // Adding just below one half rounds up; an odd result makes ties round to even.
    let [sixteen, one, below, quiet] = [16, 1, 0x7FFF, 0x7FC0].map(|c| b.int(ty, c));
    let odd = b.binary(Op::LShr, bits, sixteen);
    let odd = b.binary(Op::And, odd, one);

    let sum = b.binary(Op::Add, bits, below);
    let sum = b.binary(Op::Add, sum, odd);
    let out = b.binary(Op::LShr, sum, sixteen);

    // The sum could carry a NaN into the sign.
    let out = b.select(nan, quiet, out);
    let out = b.cast(Op::Trunc, out, Scalar::I16);

    b.cast(Op::Bitcast, out, to)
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

    let word = b.binary(Op::LShr, at, log);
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
