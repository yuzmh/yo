//! What a device lacks, in terms of what it has.
//!
//! - Half precision without hardware, and always bfloat16, computes in single
//!   precision. Backends see bfloat16 only as 16 bits that move.
//! - Functions of single precision become the polynomials of [`math`]. Those of half
//!   precision go through single precision. Those of double precision stay: a CPU
//!   calls its C library for each lane, and other backends have to refuse them.
//! - Quotients and remainders by constants become products on GPUs, see [`div`].
//! - Operations on bits and lanes become simpler ones on GPUs, see [`word`].
//! - Elements of less than a byte are read from, and combined into, larger ones.
//!
//! Each is a pass of its own, which only runs if it has something to do.

use std::borrow::Cow;

use yo_ana::Facts;
use yo_device::{Caps, Kind};
use yo_yl::{Blk, Builder, Class, Flags, Func, Inst, Op, Scalar, Ty, Val};

use crate::{copy::rebuild, div, math, word};

/// Returns an equivalent kernel that only needs what the device has.
pub fn lower(f: &Func, caps: &Caps) -> Func {
    lowered(f, caps).unwrap_or_else(|| f.clone())
}

/// Returns what [`lower`] does, or `None` if the device has all that the kernel
/// needs.
pub(crate) fn lowered(f: &Func, caps: &Caps) -> Option<Func> {
    let mut soft = false;
    let mut functions = false;
    let mut quotients = false;
    let mut words = false;
    let mut packed = false;

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        let elem = inst.ty.elem();

        soft |= is_soft_math(f, v, caps);
        functions |= elem != Scalar::F64 && lacks_function(inst, caps);
        quotients |= caps.kind == Kind::Gpu && div::is_by_const(f, v);
        words |= caps.kind == Kind::Gpu && word::is_missing(inst.op);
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

// Functions of single precision.

/// Returns whether a function has to be expanded, if it is not one of double
/// precision. Devices define the power only for positive numbers.
fn lacks_function(inst: &Inst, caps: &Caps) -> bool {
    let native =
        caps.native_math && inst.flags.has(Flags::AFN) && !matches!(inst.op, Op::Tanh | Op::Pow);

    math::is_function(inst.op) && !native
}

/// Replaces the functions of single precision.
fn expand_functions(f: &Func, caps: &Caps) -> Func {
    rebuild(f, &mut |c, v| {
        let inst = c.src.inst(v);

        if inst.ty.elem() != Scalar::F32 || !lacks_function(inst, caps) {
            return None;
        }

        let args = c.args(v);

        Some(math::expand(&mut c.b, inst, &args, caps.native_math))
    })
}

// Small floats.

/// Returns whether a device cannot compute with a floating-point type of 16 bits.
fn is_soft(elem: Scalar, caps: &Caps) -> bool {
    elem == Scalar::BF16 || elem == Scalar::F16 && !caps.f16
}

/// Returns whether an instruction computes with a soft type, or is a function of half
/// precision. Loads, stores and choices only move the bits.
fn is_soft_math(f: &Func, v: Val, caps: &Caps) -> bool {
    let inst = f.inst(v);
    let math = inst.op.has(Class::ELEM | Class::FLOAT)
        || matches!(inst.op, Op::SToF | Op::UToF | Op::Reduce);

    if !math {
        return false;
    }

    if inst.ty.elem() == Scalar::F16 && lacks_function(inst, caps) {
        return true;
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
        let function = math::is_function(inst.op);
        let is_soft = |e| is_soft(e, caps) || function && e == Scalar::F16;

        let mut args = c.args(v);
        let b = &mut c.b;

        for a in &mut args {
            if is_soft(b.ty(*a).elem()) {
                *a = to_single(b, *a);
            }
        }

        let to = inst.ty.elem();
        let soft = is_soft(to);
        let elem = if soft { Scalar::F32 } else { to };
        let from = b.ty(args[0]).elem();

        let out = if soft && rounds_twice(inst, from) {
            round_to_odd(b, inst.op, &args)
        } else if inst.op == Op::FCast {
            b.cast(Op::FCast, args[0], elem)
        } else {
            let mut new = Inst::new(inst.op, inst.ty.with(elem), &args)
                .with_flags(inst.flags)
                .with_sub(inst.sub);

            if function && is_cheap_enough(inst.op, to, caps) {
                new.flags = new.flags | Flags::AFN;
            }

            if args.len() <= 2 {
                new = new.with_imm(inst.imm());
            }

            b.push(new)
        };

        Some(if soft { from_single(b, out, to) } else { out })
    })
}

/// Returns whether the cheap version of a function in single precision still has more
/// digits than a small float needs.
fn is_cheap_enough(op: Op, to: Scalar, caps: &Caps) -> bool {
    match op {
        Op::Pow => true,
        // No number of half precision is too large for the cheap reduction, but the
        // functions of devices are worse.
        Op::Sin | Op::Cos => to == Scalar::F16 && !caps.native_math,
        _ => false,
    }
}

/// Returns whether rounding to single precision first could change the small float
/// that an operation on numbers of type `from` gives.
///
/// The other operations are safe: single precision has more than twice the digits of
/// the small formats. Integers that it does not hold are infinite in half precision.
fn rounds_twice(inst: &Inst, from: Scalar) -> bool {
    match inst.op {
        Op::FCast => from == Scalar::F64,
        Op::SToF | Op::UToF => from.bits() > 24 && inst.ty.elem() == Scalar::BF16,
        // Who permits to fuse does not count on the last digit.
        Op::Fma => !inst.flags.has(Flags::CONTRACT),
        _ => false,
    }
}

/// Computes in single precision and rounds to odd: the last bit of an inexact result
/// is one. So a small float never takes it for a number half way between two others,
/// and rounding again gives what rounding once does.
fn round_to_odd(b: &mut Builder, op: Op, args: &[Val]) -> Val {
    let x = args[0];
    let ty = b.ty(x);

    let near = match op {
        Op::Fma => b.elem(op, args, Flags::NONE),
        op => b.cast(op, x, Scalar::F32),
    };

    let bits = b.cast(Op::Bitcast, near, Scalar::I32);

    // Whether the nearest number is not the exact one, and whether that has a lesser
    // magnitude.
    let (inexact, less) = match op {
        Op::FCast => {
            let back = b.cast(Op::FCast, near, ty.elem());
            let inexact = b.binary(Op::FNe, x, back);
            let [size, most] = [x, back].map(|v| b.unary(Op::FAbs, v));

            (inexact, b.binary(Op::FLt, size, most))
        }

        Op::UToF => {
            let back = b.cast(Op::FToU, near, ty.elem());

            (b.binary(Op::Ne, x, back), b.binary(Op::Ult, x, back))
        }

        Op::SToF => {
            let back = b.cast(Op::FToS, near, ty.elem());
            let rest = b.binary(Op::Sub, x, back);
            let inexact = b.binary(Op::Ne, x, back);

            (inexact, is_opposite(b, rest, x, inexact))
        }

        _ => {
            // The sum of a product, which is exact in single precision, and a number.
            // Its error is the sum of the errors of both.
            let part = b.binary(Op::FSub, near, args[2]);
            let other = b.binary(Op::FSub, near, part);
            let error = b.binary(Op::FSub, args[2], other);

            let minus = b.unary(Op::FNeg, part);
            let lost = b.elem(Op::Fma, &[x, args[1], minus], Flags::NONE);
            let rest = b.binary(Op::FAdd, error, lost);

            // Neither zero nor the NaN that infinity gives.
            let zero = b.real(ty, 0.0);
            let size = b.unary(Op::FAbs, rest);
            let inexact = b.binary(Op::FLt, zero, size);
            let rest = b.cast(Op::Bitcast, rest, Scalar::I32);

            (inexact, is_opposite(b, rest, bits, inexact))
        }
    };

    // Rounded toward zero, the last bit takes whatever is missing.
    let less = b.cast(Op::Zext, less, Scalar::I32);
    let inexact = b.cast(Op::Zext, inexact, Scalar::I32);
    let bits = b.binary(Op::Sub, bits, less);
    let bits = b.binary(Op::Or, bits, inexact);

    b.cast(Op::Bitcast, bits, Scalar::F32)
}

/// Returns whether two integers have different signs, where a condition holds.
fn is_opposite(b: &mut Builder, x: Val, y: Val, cond: Val) -> Val {
    let zero = b.int(b.ty(x), 0);
    let signs = b.binary(Op::Xor, x, y);
    let out = b.binary(Op::Slt, signs, zero);

    b.binary(Op::And, out, cond)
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
