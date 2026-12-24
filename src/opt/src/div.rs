//! Quotients and remainders by constants, without a division.
//!
//! GPUs divide integers in software, and their drivers often do not see that a divisor
//! is constant. The quotient is the upper half of a product with the reciprocal, which
//! is rounded up so little that no dividend notices. Exact quotients are products with
//! the inverse modulo the word, and tests for divisibility need neither quotient nor
//! remainder. The methods are those of Granlund and Montgomery, "Division by Invariant
//! Integers using Multiplication".
//!
//! LLVM does the same, and knows better what is cheap on a processor. So backends that
//! use it get the division itself.

use yo_ana::{Fact, Facts, uses};
use yo_rule::rules;
use yo_yl::{Builder, Flags, Func, Op, Scalar, Ty, Val};

use crate::copy::{Copier, rebuild};

rules! {
    use crate::lang;
    /// Divisions by constants that need no reciprocal.
    pub static DIV;

    let pow2(c) = popcnt(c) == 1;

    // The number with `c * inverse(c) = 1` modulo the word, for an odd `c`. The first
    // guess has 3 correct bits, and each step doubles them.
    let step(c, i) = i * (2 - c * i);
    let inverse(c) = step(c, step(c, step(c, step(c, step(c, c)))));

    for s in [u, s] {
        x /s.exact C if C != 0 => (x >>s.exact ctz(C)) * inverse(C >>s ctz(C));
    }

    x / C if pow2(C) => x >> ctz(C);
    x % C if pow2(C) => x & C - 1;

    // Negative numbers first get `C - 1`, for a rounding toward zero.
    let biased(x, c) = x + (x >>s |x| - 1 >> |x| - ctz(c));

    x /s 1 => x;
    x /s -1 => -x;
    x /s C if pow2(C), 1 <s C => biased(x, C) >>s ctz(C);
    x /s C if pow2(-C), C <s -1 => -(biased(x, C) >>s ctz(C));
    x %s 1 => 0;
    x %s -1 => 0;
    x %s C if pow2(C), 1 <s C => x - (biased(x, C) & -C);
    x %s C if pow2(-C), C <s -1 => x - (biased(x, C) & C);
}

/// The width that GPUs compute with. Smaller numbers are widened, which makes the upper
/// half of one product enough.
const WORD: Scalar = Scalar::I32;

/// Returns whether an instruction divides whole bytes by a constant other than zero.
pub(crate) fn is_by_const(f: &Func, v: Val) -> bool {
    let inst = f.inst(v);

    matches!(inst.op, Op::UDiv | Op::SDiv | Op::URem | Op::SRem)
        && inst.ty.elem().bits() >= 8
        && f.bits(f.args(v)[1]).is_some_and(|d| d != 0)
}

/// Replaces the divisions by constants, and comparisons of remainders where possible.
/// Then the remainder itself stays behind without a use.
pub(crate) fn expand(f: &Func) -> Func {
    let facts = Facts::new(f);
    let uses = uses(f);

    rebuild(f, &mut |c, v| {
        let inst = c.src.inst(v);

        if matches!(inst.op, Op::Eq | Op::Ne) {
            return divisible(c, v, &uses);
        }

        if !is_by_const(c.src, v) {
            return None;
        }

        let args = c.src.args(v);
        let fact = facts.get(args[0]);
        let d = c.src.bits(args[1])?;

        let x = c.get(args[0]);
        let b = &mut c.b;
        let signed = sext(inst.ty, d);

        Some(match inst.op {
            Op::UDiv => quotient(b, x, d, fact.max),
            Op::URem => remainder(b, x, d, fact.max),

            Op::SDiv => signed_quotient(b, x, signed, magnitude(fact)),
            _ => signed_remainder(b, x, signed.unsigned_abs(), magnitude(fact)),
        })
    })
}

/// Returns the greatest magnitude of a signed number.
fn magnitude(fact: &Fact) -> u64 {
    fact.smax.unsigned_abs().max(fact.smin.unsigned_abs())
}

/// Returns the bits of an element of the type as a signed number.
fn sext(ty: Ty, bits: u64) -> i64 {
    let shift = 64 - ty.elem().bits();

    (bits as i64) << shift >> shift
}

/// Returns `op` of a value and a constant.
fn with(b: &mut Builder, op: Op, x: Val, c: u64) -> Val {
    let c = b.bits(b.ty(x), c);

    b.binary(op, x, c)
}

/// Returns the number with `d * inverse(d) = 1` modulo 2^64, for an odd `d`.
fn inverse(d: u64) -> u64 {
    // The first guess has 3 correct bits, and each step doubles them.
    (0..5).fold(d, |x, _| {
        x.wrapping_mul(2u64.wrapping_sub(d.wrapping_mul(x)))
    })
}

/// Finds a factor `m` below 2^bits and the least shift `s` such that `x / d` is
/// `x * m >> bits + s`, rounded down, for all `x` up to `max`. `d` is no power of two.
///
/// It always exists if `max` has fewer than `bits` bits.
fn reciprocal(bits: u32, d: u64, max: u64) -> Option<(u64, u32)> {
    let (d, max) = (u128::from(d), u128::from(max));

    // The numbers just below a multiple of the divisor are the first to be wrong. This
    // is the greatest of them.
    let worst = if max < d { max } else { max - (max + 1) % d };

    for s in 0..bits {
        let one = 1u128 << (bits + s);
        let m = one.div_ceil(d);

        if m >> bits != 0 {
            return None;
        }

        if (m * d - one) * worst < one {
            return Some((m as u64, s));
        }
    }

    None
}

/// Returns `x / d` without sign, for `x` up to `max`.
fn quotient(b: &mut Builder, x: Val, d: u64, max: u64) -> Val {
    let elem = b.ty(x).elem();
    let bits = elem.bits();
    let zeros = d.trailing_zeros();

    if bits < WORD.bits() {
        let x = b.cast(Op::Zext, x, WORD);
        let q = quotient(b, x, d, max);

        return b.cast(Op::Trunc, q, elem);
    }

    if let Some((m, s)) = reciprocal(bits, d, max) {
        let q = with(b, Op::MulHiU, x, m);

        return with(b, Op::LShr, q, s.into());
    }

    // An even divisor leaves room for one more digit of the reciprocal.
    if zeros > 0 {
        let x = with(b, Op::LShr, x, zeros.into());

        return quotient(b, x, d >> zeros, max >> zeros);
    }

    // The factor is `2^(bits + s) / d`, which is `m + 2^bits`. Halving before the sum
    // avoids that it wraps.
    let s = u64::BITS - d.leading_zeros();
    let m = ((1u128 << s) - u128::from(d) << bits).div_ceil(d.into());

    let q = with(b, Op::MulHiU, x, m as u64);
    let rest = b.binary(Op::Sub, x, q);
    let rest = with(b, Op::LShr, rest, 1);
    let sum = b.binary(Op::Add, rest, q);

    with(b, Op::LShr, sum, u64::from(s) - 1)
}

/// Returns the remainder without sign, for `x` up to `max`.
fn remainder(b: &mut Builder, x: Val, d: u64, max: u64) -> Val {
    let elem = b.ty(x).elem();

    if elem.bits() < WORD.bits() {
        let x = b.cast(Op::Zext, x, WORD);
        let r = remainder(b, x, d, max);

        return b.cast(Op::Trunc, r, elem);
    }

    let q = quotient(b, x, d, max);
    let product = with(b, Op::Mul, q, d);

    b.binary(Op::Sub, x, product)
}

/// Returns `x / d` with signs, rounded toward zero, for magnitudes of `x` up to `max`.
fn signed_quotient(b: &mut Builder, x: Val, d: i64, max: u64) -> Val {
    let elem = b.ty(x).elem();
    let bits = elem.bits();
    let size = d.unsigned_abs();

    if bits < WORD.bits() {
        let x = b.cast(Op::Sext, x, WORD);
        let q = signed_quotient(b, x, d, max);

        return b.cast(Op::Trunc, q, elem);
    }

    let (m, s) = reciprocal(bits, size, max).expect("a magnitude has one bit less");
    let mut q = with(b, Op::MulHiS, x, m);

    // The product takes such a factor for `m - 2^bits`.
    if m >> (bits - 1) == 1 {
        q = b.binary(Op::Add, q, x);
    }

    let q = with(b, Op::AShr, q, s.into());

    // It is rounded down, which is one too low for negative numbers.
    let sign = with(b, Op::AShr, x, u64::from(bits) - 1);

    if d > 0 {
        b.binary(Op::Sub, q, sign)
    } else {
        b.binary(Op::Sub, sign, q)
    }
}

/// Returns the remainder with the sign of `x`, for magnitudes of `x` up to `max`. The
/// sign of the divisor has no influence.
fn signed_remainder(b: &mut Builder, x: Val, d: u64, max: u64) -> Val {
    let elem = b.ty(x).elem();

    if elem.bits() < WORD.bits() {
        let x = b.cast(Op::Sext, x, WORD);
        let r = signed_remainder(b, x, d, max);

        return b.cast(Op::Trunc, r, elem);
    }

    let q = signed_quotient(b, x, d as i64, max);
    let product = with(b, Op::Mul, q, d);

    b.binary(Op::Sub, x, product)
}

/// Compares a remainder that nothing else uses with a constant, which without sign may
/// be any and with sign has to be zero.
///
/// The product with the inverse of an odd divisor maps its multiples to the least
/// numbers, in order. A rotation does the same with the factors of two.
fn divisible(c: &mut Copier<'_>, v: Val, uses: &[u32]) -> Option<Val> {
    let src = c.src;
    let args = src.args(v);
    let (rem, rest) = (args[0], src.bits(args[1])?);
    let signed = src.inst(rem).op == Op::SRem;

    let is_rem = signed || src.inst(rem).op == Op::URem;

    if !is_rem || !is_by_const(src, rem) || uses[rem.idx()] > 1 {
        return None;
    }

    let args = src.args(rem);
    let d = src.bits(args[1])?;
    let d = if signed {
        sext(src.ty(rem), d).unsigned_abs()
    } else {
        d
    };

    if signed && rest != 0 || rest >= d {
        return None;
    }

    let mut x = c.get(args[0]);
    let b = &mut c.b;
    let equal = src.inst(v).op == Op::Eq;

    if d.is_power_of_two() {
        let low = with(b, Op::And, x, d - 1);

        return Some(with(b, if equal { Op::Eq } else { Op::Ne }, low, rest));
    }

    if b.ty(x).elem().bits() < WORD.bits() {
        x = b.cast(if signed { Op::Sext } else { Op::Zext }, x, WORD);
    }

    let elem = b.ty(x).elem();
    let zeros = d.trailing_zeros();
    let factor = inverse(d >> zeros);

    // The number of multiples below the limit of the type, less one. Those of signed
    // numbers are moved so that the least becomes zero.
    let (x, limit) = if signed {
        let half = (elem.mask() >> 1) / (d >> zeros) >> zeros << zeros;
        let x = with(b, Op::Mul, x, factor);

        (with(b, Op::Add, x, half), half * 2 >> zeros)
    } else {
        let x = if rest == 0 {
            x
        } else {
            with(b, Op::Sub, x, rest)
        };

        (with(b, Op::Mul, x, factor), (elem.mask() - rest) / d)
    };

    let x = if zeros == 0 {
        x
    } else {
        let by = b.bits(b.ty(x), (elem.bits() - zeros).into());

        b.elem(Op::Fshl, &[x, x, by], Flags::NONE)
    };

    let limit = b.bits(b.ty(x), limit);

    Some(if equal {
        b.binary(Op::Ule, x, limit)
    } else {
        b.binary(Op::Ult, limit, x)
    })
}
