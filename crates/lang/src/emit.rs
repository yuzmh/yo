//! Yolang for operations whose instructions depend on the sign of a type.
//!
//! Kernels and expressions of tensors share these. The operands have the type `dtype` and
//! one shape.

use yo_yl::{Builder, Op, Scalar, Val};

use crate::DType;

/// Converts elements to any type, whatever that loses. Floats become integers with
/// saturation, and Booleans by a comparison with zero.
pub fn cast(b: &mut Builder, v: Val, from: DType, to: DType) -> Val {
    let ty = b.ty(v);

    match (from.is_float(), to.is_float()) {
        _ if from == to => v,

        _ if to == DType::U1 => {
            let zero = b.bits(ty, 0);
            b.binary(if from.is_float() { Op::FNe } else { Op::Ne }, v, zero)
        }

        (false, false) => b.resize(v, from.signed, to.elem),
        (true, true) => b.cast(Op::FCast, v, to.elem),
        (true, false) => b.cast(if to.signed { Op::FToS } else { Op::FToU }, v, to.elem),

        (false, true) => {
            let op = if from.signed { Op::SToF } else { Op::UToF };
            if from.bits() <= 32 || to.bits() >= 32 {
                return b.cast(op, v, to.elem);
            }

            // Nothing converts 64 to 16 bits at once.
            let single = b.cast(op, v, Scalar::F32);
            b.cast(Op::FCast, single, to.elem)
        }
    }
}

/// Changes the sign of integers.
pub fn negate(b: &mut Builder, x: Val) -> Val {
    let zero = b.bits(b.ty(x), 0);

    b.binary(Op::Sub, zero, x)
}

/// Returns the magnitude of integers.
pub fn abs(b: &mut Builder, dtype: DType, x: Val) -> Val {
    if !dtype.signed {
        return x;
    }

    let minus = negate(b, x);

    b.binary(Op::SMax, x, minus)
}

/// Flips each bit of integers.
pub fn not(b: &mut Builder, x: Val) -> Val {
    let ones = b.bits(b.ty(x), u64::MAX);

    b.binary(Op::Xor, x, ones)
}

/// Divides integers and rounds down. Returns the quotient, or the `rest`, which has the
/// sign of the divisor. As in Yolang, a division by zero is undefined, and so is that of
/// the least number by -1.
pub fn divide(b: &mut Builder, dtype: DType, x: Val, y: Val, rest: bool) -> Val {
    if !dtype.signed {
        return b.binary(if rest { Op::URem } else { Op::UDiv }, x, y);
    }

    // The quotient is rounded toward zero, which is one too much if the signs differ.
    let zero = b.bits(b.ty(x), 0);
    let left = b.binary(Op::SRem, x, y);
    let some = b.binary(Op::Ne, left, zero);
    let signs = b.binary(Op::Xor, left, y);
    let differ = b.binary(Op::Slt, signs, zero);
    let off = b.binary(Op::And, some, differ);

    if rest {
        let fix = b.select(off, y, zero);
        return b.binary(Op::Add, left, fix);
    }

    let quot = b.binary(Op::SDiv, x, y);
    let fix = b.cast(Op::Sext, off, dtype.elem);

    b.binary(Op::Add, quot, fix)
}

/// Returns the power of a number for an exponent from 1 on, with as few products as
/// squares allow.
pub fn power(mut base: Val, mut n: u64, mut mul: impl FnMut(Val, Val) -> Val) -> Val {
    let mut out = None;

    loop {
        if n & 1 == 1 {
            out = Some(out.map_or(base, |out| mul(out, base)));
        }

        n >>= 1;
        if n == 0 {
            return out.unwrap_or(base);
        }

        base = mul(base, base);
    }
}
