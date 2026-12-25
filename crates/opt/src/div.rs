//! Quotients and remainders by constants, without a division.
//!
//! GPUs divide integers in software. The quotient is the upper half of a product with the
//! reciprocal, which is rounded up so little that no dividend notices. The method is that
//! of Granlund and Montgomery, "Division by Invariant Integers using Multiplication".
//!
//! LLVM does the same, but knows less about the dividend. On AMDGPU, `x / 7` for `x` below
//! 2^16 takes it 8 instructions, and two after this pass. It needs up to twice as many for
//! elements of 8 and 16 bits. It gets what it does as well: powers of two, exact quotients,
//! and remainders that are only compared. On a CPU it knows better what is cheap, so
//! backends of that kind get all divisions.

use yo_ana::{Fact, Facts, uses};
use yo_yl::{Blk, Builder, Flags, Func, Op, Scalar, Val};

use crate::{copy::rebuild, word::with};

/// Returns whether an instruction divides whole bytes by a constant in a way that LLVM
/// does not do as well.
pub(crate) fn is_by_const(f: &Func, v: Val) -> bool {
    let inst = f.inst(v);
    let elem = inst.ty.elem();

    if !matches!(inst.op, Op::UDiv | Op::SDiv | Op::URem | Op::SRem) || elem.bits() < 8 {
        return false;
    }

    let Some(d) = f.bits(f.args(v)[1]) else {
        return false;
    };

    let size = if is_signed(inst.op) {
        elem.signed(d).unsigned_abs()
    } else {
        d
    };
    let exact = matches!(inst.op, Op::UDiv | Op::SDiv) && inst.flags.has(Flags::EXACT);

    size.count_ones() > 1 && !exact
}

fn is_signed(op: Op) -> bool {
    matches!(op, Op::SDiv | Op::SRem)
}

/// Replaces the divisions by constants, except for remainders that are only compared.
pub(crate) fn expand(f: &Func) -> Func {
    let facts = Facts::new(f);
    let compared = compared(f);

    rebuild(f, &mut |c, v| {
        if !is_by_const(c.src, v) || compared.contains(&v) {
            return None;
        }

        let inst = c.src.inst(v);
        let args = c.src.args(v);
        let fact = facts.get(args[0]);
        let elem = inst.ty.elem();

        let signed = is_signed(inst.op);
        let is_rem = matches!(inst.op, Op::URem | Op::SRem);
        let d = c.src.bits(args[1])?;

        // The sign of the divisor has no influence on the remainder.
        let d = match inst.op {
            Op::SDiv => elem.signed(d),
            Op::SRem => elem.signed(d).wrapping_abs(),
            _ => d as i64,
        };

        let x = c.get(args[0]);
        let b = &mut c.b;
        let x = b.resize(x, signed, word(fact, d, signed));

        let mut out = if signed {
            signed_quotient(b, x, d, (fact.smin, fact.smax))
        } else {
            quotient(b, x, d as u64, fact.max)
        };

        if is_rem {
            let product = with(b, Op::Mul, out, d as u64);
            out = b.binary(Op::Sub, x, product);
        }

        Some(b.resize(out, signed, elem))
    })
}

/// Returns the remainders without another use than a comparison with a constant. A
/// product with the inverse of the divisor decides it, which LLVM knows. With a sign it
/// only does for zero.
fn compared(f: &Func) -> Vec<Val> {
    let uses = uses(f);
    let mut out = Vec::new();

    f.walk(Blk::ENTRY, &mut |v| {
        if !matches!(f.inst(v).op, Op::Eq | Op::Ne) {
            return;
        }

        let args = f.args(v);
        let (rem, rest) = (args[0], f.bits(args[1]));

        let fits = match f.inst(rem).op {
            Op::URem => rest.is_some(),
            Op::SRem => rest == Some(0),
            _ => false,
        };

        if fits && uses[rem.idx()] == 1 {
            out.push(rem);
        }
    });

    out
}

/// Returns the type to divide in. It has 32 bits if these hold the dividend and the
/// divisor, as products of 64 bits take many instructions. In smaller ones the upper half
/// of a product would not be one instruction.
fn word(fact: &Fact, d: i64, signed: bool) -> Scalar {
    let fits = if signed {
        [fact.smin, fact.smax, d]
            .iter()
            .all(|&n| i32::try_from(n).is_ok())
    } else {
        fact.max.max(d as u64) <= u64::from(u32::MAX)
    };

    if fits { Scalar::I32 } else { Scalar::I64 }
}

/// Finds a factor `m` below 2^bits and the least shift `s` such that `x * m >> bits + s`,
/// rounded down, is `x / d` for all `x` from 0 up to `most`, and one less than the quotient
/// for all negative `x` down to `-least`. `d` is no power of two.
///
/// It always exists if both limits have fewer than `bits` bits.
fn reciprocal(bits: u32, d: u64, least: u64, most: u64) -> Option<(u64, u32)> {
    let [d, least, most] = [d, least, most].map(u128::from);

    // The numbers just below a multiple of the divisor are the first to be wrong. This
    // is the greatest of them.
    let worst = |limit: u128| {
        if limit < d {
            limit
        } else {
            limit - (limit + 1) % d
        }
    };

    for s in 0..bits {
        let one = 1u128 << (bits + s);
        let m = one.div_ceil(d);
        let error = m * d - one;

        if m >> bits != 0 {
            return None;
        }

        // A negative product may reach the next integer, which rounding down keeps.
        if error * worst(most) < one && error * worst(least) <= one {
            return Some((m as u64, s));
        }
    }

    None
}

/// Returns `x / d` without sign, for `x` up to `max`.
fn quotient(b: &mut Builder, x: Val, d: u64, max: u64) -> Val {
    let bits = b.ty(x).elem().bits();
    let zeros = d.trailing_zeros();

    if let Some((m, s)) = reciprocal(bits, d, 0, max) {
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

/// Returns `x / d` with signs, rounded toward zero, for `x` within limits.
fn signed_quotient(b: &mut Builder, x: Val, d: i64, (min, max): (i64, i64)) -> Val {
    let bits = b.ty(x).elem().bits();
    let least = min.min(0).unsigned_abs();
    let most = max.max(0) as u64;

    let (m, s) = reciprocal(bits, d.unsigned_abs(), least, most)
        .expect("a magnitude has one bit less than the word");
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
