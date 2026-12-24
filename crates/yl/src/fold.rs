//! Evaluation of operations on single elements.
//!
//! This is the reference for the semantics: constant folding, the interpreter and
//! the validation of rules use it. Values are the bits of an element in a `u64`,
//! whose upper bits are zero.

use crate::{
    Op, Scalar,
    half::{f16_to_f32, f64_to_bf16, f64_to_f16},
};

/// Returns the bits of `v` rounded to a floating-point type.
pub(crate) fn from_f64(elem: Scalar, v: f64) -> u64 {
    match elem {
        Scalar::F16 => u64::from(f64_to_f16(v)),
        Scalar::BF16 => u64::from(f64_to_bf16(v)),
        Scalar::F32 => u64::from((v as f32).to_bits()),
        _ => v.to_bits(),
    }
}

/// Returns the value of the bits of a floating-point type, exactly.
pub(crate) fn to_f64(elem: Scalar, bits: u64) -> f64 {
    match elem {
        Scalar::F16 => f64::from(f16_to_f32(bits as u16)),
        Scalar::BF16 => f64::from(f32::from_bits((bits as u32) << 16)),
        Scalar::F32 => f64::from(f32::from_bits(bits as u32)),
        _ => f64::from_bits(bits),
    }
}

/// Returns the bits as a signed number.
pub(crate) fn sext(elem: Scalar, bits: u64) -> i64 {
    let shift = 64 - elem.bits();

    (bits as i64) << shift >> shift
}

/// Evaluates an operation on single elements of type `from`, with a result of type
/// `to`. For comparisons `from` is the type of the operands, for `select` that of
/// the choices. Returns `None` if the result is poison, undefined or not foldable.
///
/// ```
/// use yo_yl::{Op, Scalar, eval};
///
/// assert_eq!(eval(Op::Add, Scalar::I8, Scalar::I8, &[250, 10]), Some(4));
/// assert_eq!(eval(Op::UDiv, Scalar::I8, Scalar::I8, &[1, 0]), None);
/// ```
pub fn eval(op: Op, from: Scalar, to: Scalar, args: &[u64]) -> Option<u64> {
    if op == Op::Select {
        return Some(if args[0] & 1 == 1 { args[1] } else { args[2] });
    }

    if op == Op::Bitcast {
        return Some(args[0]);
    }

    if from.is_float() {
        return real(op, from, to, args);
    }

    int(op, from, to, args).map(|v| v & to.mask())
}

/// Evaluates an operation on integers. The upper bits of the result are arbitrary.
fn int(op: Op, from: Scalar, to: Scalar, args: &[u64]) -> Option<u64> {
    let bits = from.bits();
    let mask = from.mask();

    let a = args[0];
    let b = args.get(1).copied().unwrap_or(0);
    let (sa, sb) = (sext(from, a), sext(from, b));

    let least = i128::from(sext(from, 1 << (bits - 1)));
    let clamp = |v: i128| v.clamp(least, -least - 1) as u64;

    Some(match op {
        Op::Add => a.wrapping_add(b),
        Op::Sub => a.wrapping_sub(b),
        Op::Mul => a.wrapping_mul(b),
        Op::MulHiU => (u128::from(a) * u128::from(b) >> bits) as u64,
        Op::MulHiS => (i128::from(sa) * i128::from(sb) >> bits) as u64,

        Op::UDiv => a.checked_div(b)?,
        Op::URem => a.checked_rem(b)?,
        Op::SDiv | Op::SRem if b == 0 || i128::from(sa) == least && sb == -1 => return None,
        Op::SDiv => (sa / sb) as u64,
        Op::SRem => (sa % sb) as u64,

        Op::And => a & b,
        Op::Or => a | b,
        Op::Xor => a ^ b,
        Op::Shl | Op::LShr | Op::AShr if b >= u64::from(bits) => return None,
        Op::Shl => a << b,
        Op::LShr => a >> b,
        Op::AShr => (sa >> b) as u64,

        Op::UMin => a.min(b),
        Op::UMax => a.max(b),
        Op::SMin => sa.min(sb) as u64,
        Op::SMax => sa.max(sb) as u64,
        Op::UAddSat => (u128::from(a) + u128::from(b)).min(u128::from(mask)) as u64,
        Op::USubSat => a.saturating_sub(b),
        Op::SAddSat => clamp(i128::from(sa) + i128::from(sb)),
        Op::SSubSat => clamp(i128::from(sa) - i128::from(sb)),

        Op::Popcnt => u64::from(a.count_ones()),
        Op::Clz => u64::from(a.leading_zeros() - (64 - bits)),
        Op::Ctz => u64::from(a.trailing_zeros().min(bits)),
        Op::BitRev => a.reverse_bits() >> (64 - bits),

        Op::Fshl => {
            let s = (args[2] % u64::from(bits)) as u32;

            if s == 0 { a } else { a << s | b >> (bits - s) }
        }

        Op::Pdep => deposit(a, b),
        Op::Pext => extract(a, b),
        Op::ClMul => clmul(a, b) as u64,
        Op::ClMulHi => (clmul(a, b) >> bits) as u64,
        op if op.is_dot() => dot(op, a, b).wrapping_add(args[2]),

        Op::Eq => u64::from(a == b),
        Op::Ne => u64::from(a != b),
        Op::Ult => u64::from(a < b),
        Op::Ule => u64::from(a <= b),
        Op::Slt => u64::from(sa < sb),
        Op::Sle => u64::from(sa <= sb),

        Op::Zext | Op::Trunc => a,
        Op::Sext => sa as u64,
        Op::SToF => return Some(int_to_float(to, sa.unsigned_abs(), sa < 0)),
        Op::UToF => return Some(int_to_float(to, a, false)),

        _ => return None,
    })
}

/// Puts the lowest bits of `v` where the mask has ones.
fn deposit(mut v: u64, mask: u64) -> u64 {
    let mut out = 0;

    for k in (0..64).filter(|k| mask >> k & 1 == 1) {
        out |= (v & 1) << k;
        v >>= 1;
    }

    out
}

/// Moves the bits of `v` where the mask has ones to the lowest places.
fn extract(v: u64, mask: u64) -> u64 {
    let ones = (0..64).filter(|k| mask >> k & 1 == 1);

    (ones.enumerate()).fold(0, |out, (to, from)| out | (v >> from & 1) << to)
}

/// Multiplies without carries.
fn clmul(a: u64, b: u64) -> u128 {
    let ones = (0..64).filter(|k| b >> k & 1 == 1);

    ones.fold(0, |out, k| out ^ u128::from(a) << k)
}

/// Returns the sum of the products of all parts of words. Its upper bits are arbitrary.
fn dot(op: Op, a: u64, b: u64) -> u64 {
    if op == Op::SDot2 {
        let half = |v: u64, k: u32| sext(Scalar::I16, v >> (16 * k) & 0xFFFF);

        return (half(a, 0) * half(b, 0) + half(a, 1) * half(b, 1)) as u64;
    }

    let byte = |signed: bool, v: u64, k: u32| {
        let byte = v >> (8 * k) & 0xFF;

        if signed {
            sext(Scalar::I8, byte)
        } else {
            byte as i64
        }
    };

    (0..4)
        .map(|k| byte(op == Op::SDot4, a, k) * byte(op != Op::UDot4, b, k))
        .sum::<i64>() as u64
}

/// Returns the bits of the integer with magnitude `size`, rounded to type `to`.
fn int_to_float(to: Scalar, size: u64, minus: bool) -> u64 {
    // The bits that double precision has no room for.
    let extra = (1u64 << 11) - 1;

    let v = match to {
        Scalar::F32 => f64::from(size as f32),

        // One bit tells that the others were not zero, so that the narrow format rounds
        // the exact value.
        Scalar::F16 | Scalar::BF16 if size >> 53 != 0 && size & extra != 0 => {
            (size & !extra | extra + 1) as f64
        }

        _ => size as f64,
    };

    from_f64(to, if minus { -v } else { v })
}

/// Evaluates an operation on floating-point numbers.
fn real(op: Op, from: Scalar, to: Scalar, args: &[u64]) -> Option<u64> {
    let a = to_f64(from, args[0]);
    let b = args.get(1).map_or(0.0, |&v| to_f64(from, v));
    let sign = 1u64 << (from.bits() - 1);

    // Double precision has more than twice the digits of the narrower formats, so
    // rounding twice gives the same as rounding once for the basic operations.
    let out = match op {
        Op::FAdd => a + b,
        Op::FSub => a - b,
        Op::FMul => a * b,
        Op::FDiv => a / b,
        Op::FMin => min(a, b),
        Op::FMax => -min(-a, -b),
        Op::Sqrt => a.sqrt(),
        Op::Floor => a.floor(),
        Op::Ceil => a.ceil(),
        Op::Round => a.round_ties_even(),
        Op::FTrunc => a.trunc(),
        Op::Exp => a.exp(),
        Op::Exp2 => a.exp2(),
        Op::Log => a.ln(),
        Op::Log2 => a.log2(),
        Op::Sin => a.sin(),
        Op::Cos => a.cos(),
        Op::Tanh => a.tanh(),
        Op::Pow => a.powf(b),

        Op::Fma => {
            let c = to_f64(from, args[2]);

            match from {
                Scalar::F64 => a.mul_add(b, c),

                Scalar::F32 => {
                    let v = (a as f32).mul_add(b as f32, c as f32);

                    return Some(u64::from(v.to_bits()));
                }

                // The product is exact, and rounding the sum to odd keeps what the
                // second rounding needs.
                _ => odd_sum(a * b, c),
            }
        }

        // The others give bits or integers, which need no rounding.
        Op::FNeg => return Some(args[0] ^ sign),
        Op::FAbs => return Some(args[0] & !sign),
        Op::CopySign => return Some(args[0] & !sign | args[1] & sign),

        Op::FEq => return Some(u64::from(a == b)),
        Op::FNe => return Some(u64::from(a != b)),
        Op::FLt => return Some(u64::from(a < b)),
        Op::FLe => return Some(u64::from(a <= b)),

        // The cast saturates at 64 bits, the clamp at the width of `to`.
        Op::FToS => {
            let greatest = (to.mask() >> 1) as i64;

            return Some((a as i64).clamp(-greatest - 1, greatest) as u64 & to.mask());
        }

        Op::FToU => return Some((a as u64).min(to.mask())),
        Op::FCast => return Some(from_f64(to, a)),
        _ => return None,
    };

    Some(from_f64(from, out))
}

/// Returns the lesser number, which is -0 for zeros of both signs. Ignores a NaN.
fn min(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }

    if b.is_nan() {
        return a;
    }

    if a == b {
        return if a.is_sign_negative() { a } else { b };
    }

    a.min(b)
}

/// Returns `a + b` rounded to odd: if the sum is inexact, its last bit is one.
fn odd_sum(a: f64, b: f64) -> f64 {
    let sum = a + b;

    if !sum.is_finite() {
        return sum;
    }

    // The error of the rounded sum, exactly.
    let b_part = sum - a;
    let a_part = sum - b_part;
    let err = (a - a_part) + (b - b_part);

    if err == 0.0 || sum.to_bits() & 1 == 1 {
        return sum;
    }

    // Move toward the exact value by one place, which makes the last bit odd.
    let away_from_zero = (err > 0.0) == (sum > 0.0);

    f64::from_bits(if away_from_zero {
        sum.to_bits() + 1
    } else {
        sum.to_bits() - 1
    })
}
