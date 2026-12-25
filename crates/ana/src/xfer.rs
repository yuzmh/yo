//! What an operation tells about its result.
//!
//! Known integers are computed. Otherwise [`int`] works on bits and ranges, and
//! [`float`] on classes.

use yo_yl::{Class, Flags, Op, Scalar, eval};

use crate::{Fact, Real};

impl Fact {
    /// Returns what is known about the result of an elementwise operation from
    /// what is known about its operands. `to` is the type of the result.
    pub fn transfer(op: Op, flags: Flags, to: Scalar, args: &[Self]) -> Self {
        if op == Op::Select {
            return match args[0].known() {
                Some(1) => args[1],
                Some(_) => args[2],
                None => args[1].join(&args[2]),
            };
        }

        if let Some(out) = fold(op, to, args) {
            return out;
        }

        if op.is_dot() {
            return dot(op, to, &args[2]);
        }

        let a = &args[0];
        let b = args.get(1).unwrap_or(a);
        let is_cmp = op.has(Class::CMP);

        if a.elem.is_float() || to.is_float() {
            if is_cmp {
                Self::truth(compare_floats(op, a.real, b.real))
            } else {
                float(op, flags, to, a, b)
            }
        } else if is_cmp {
            Self::truth(compare(op, a, b))
        } else {
            int(op, flags, to, a, b)
        }
    }
}

/// Evaluates the operation if all operands are known integers.
fn fold(op: Op, to: Scalar, args: &[Fact]) -> Option<Fact> {
    let mut vals = [0; 3];

    for (slot, a) in vals.iter_mut().zip(args) {
        *slot = a.known()?;
    }

    eval(op, args[0].elem, to, &vals[..args.len()]).map(|v| Fact::exact(to, v))
}

/// Decides a comparison of floating-point numbers from their signs, if possible.
fn compare_floats(op: Op, a: Real, b: Real) -> Option<bool> {
    let ordered = !a.join(b).may(Real::NAN);
    let not_neg = Real::POS.join(Real::ZERO);
    let not_pos = Real::NEG.join(Real::ZERO);

    let less =
        ordered && (!a.may(not_neg) && !b.may(Real::NEG) || !a.may(Real::POS) && !b.may(not_pos));
    let most = ordered && !a.may(Real::POS) && !b.may(Real::NEG);

    // A NaN makes these comparisons false too.
    let never_less = !a.may(Real::NEG) && !b.may(Real::POS);
    let never_most = !a.may(not_pos) && !b.may(Real::POS) || !a.may(Real::NEG) && !b.may(not_neg);

    let apart = less || never_most;

    match op {
        Op::FLt if less => Some(true),
        Op::FLt if never_less => Some(false),
        Op::FLe if most => Some(true),
        Op::FLe if never_most => Some(false),
        Op::FEq if apart => Some(false),
        Op::FNe if apart => Some(true),
        _ => None,
    }
}

/// Returns what is known about the result of an operation that takes or gives
/// floating-point numbers. One with a single operand ignores `b`.
fn float(op: Op, flags: Flags, to: Scalar, a: &Fact, b: &Fact) -> Fact {
    let mut real = Real::ANY;

    match op {
        Op::SToF | Op::UToF => {
            let signed = op == Op::SToF;
            let positive = if signed { a.smax > 0 } else { a.max > 0 };

            // Only half precision is too small for integers.
            let large = to == Scalar::F16 && a.elem.bits() > 15;

            // Zero has no sign here.
            real = (Real::NEG.when(signed && a.smin < 0))
                .join(Real::POS.when(positive))
                .join(Real::PZERO.when(a.min == 0))
                .join(Real::INF.when(large));
        }

        Op::FCast => {
            let from = a.elem;
            real = a.real;

            // Small numbers may become zero, large ones infinite. Rounding may lose a
            // fraction, which the set allows.
            if to.bits() < from.bits() || to == Scalar::F16 || from == Scalar::F16 {
                let neg = Real::NZERO.join(Real::INF).when(a.real.may(Real::NEG));
                let pos = Real::PZERO.join(Real::INF).when(a.real.may(Real::POS));

                real = real.join(neg).join(pos);
            }
        }

        // NaN gives zero.
        Op::FToS if !a.real.may(Real::NEG) => return Fact::srange(to, 0, i64::MAX),
        Op::Bitcast | Op::FToS | Op::FToU => {}

        _ => {
            real = Real::transfer(op, a.real, b.real);

            if flags.has(Flags::NNAN) {
                real = real.without(Real::NAN);
            }
        }
    }

    Fact {
        real,
        ..Fact::any(to)
    }
}

/// Decides a comparison of integers, if possible.
fn compare(op: Op, a: &Fact, b: &Fact) -> Option<bool> {
    let apart = a.max < b.min
        || b.max < a.min
        || a.smax < b.smin
        || b.smax < a.smin
        || a.zero & b.one != 0
        || a.one & b.zero != 0;

    match op {
        Op::Eq if apart => Some(false),
        Op::Ne if apart => Some(true),
        Op::Eq | Op::Ne if a.known().is_some() && a.known() == b.known() => Some(op == Op::Eq),
        Op::Ult if a.max < b.min => Some(true),
        Op::Ult if a.min >= b.max => Some(false),
        Op::Ule if a.max <= b.min => Some(true),
        Op::Ule if a.min > b.max => Some(false),
        Op::Slt if a.smax < b.smin => Some(true),
        Op::Slt if a.smin >= b.smax => Some(false),
        Op::Sle if a.smax <= b.smin => Some(true),
        Op::Sle if a.smin > b.smax => Some(false),
        _ => None,
    }
}

/// Returns what is known about the products of any parts of words, added to `sum`.
fn dot(op: Op, to: Scalar, sum: &Fact) -> Fact {
    let (least, most) = match op {
        Op::UDot4 => (0, 4 * 255 * 255),
        Op::SDot4 => (-4 * 128 * 127, 4 * 128 * 128),
        Op::USDot4 => (-4 * 255 * 128, 4 * 255 * 127),
        _ => (-2 * 32768 * 32767, 2 * 32768 * 32768),
    };

    // Bytes without sign only add, so that the sum may also be a number without sign.
    let unsigned = (least == 0).then(|| (sum.min, sum.max + most as u64));
    let signed = Some((sum.smin + least, sum.smax + most));

    ranged(to, (0, 0), unsigned, signed).tighten()
}

/// Returns what is known about an integer that `op` computes from integers. One with
/// a single operand ignores `b`.
///
/// A sum, difference or product has a range only if it cannot wrap: since the
/// operands are small enough, or since a flag promises it.
fn int(op: Op, flags: Flags, to: Scalar, a: &Fact, b: &Fact) -> Fact {
    let any = Fact::any(to);

    // No execution gets here, and the limits below rely on their order.
    if a.is_empty() || b.is_empty() {
        return any;
    }

    let mask = to.mask();
    let bits = to.bits();

    // The distance of a shift, if it is known and less than the width.
    let shift = || b.known().filter(|&n| n < u64::from(bits)).map(|n| n as u32);

    let out = match op {
        Op::Add => {
            let unsigned = match a.max.checked_add(b.max) {
                Some(max) if max <= mask => Some((a.min + b.min, max)),
                _ if flags.has(Flags::NUW) => Some((a.min.saturating_add(b.min).min(mask), mask)),
                _ => None,
            };

            let signed = if flags.has(Flags::NSW) {
                let min = a.smin.saturating_add(b.smin).clamp(any.smin, any.smax);
                let max = a.smax.saturating_add(b.smax).clamp(any.smin, any.smax);

                Some((min, max))
            } else {
                a.smin.checked_add(b.smin).zip(a.smax.checked_add(b.smax))
            };

            ranged(to, sum_bits(a, b, false, mask), unsigned, signed)
        }

        Op::Sub => {
            let unsigned = match a.min.checked_sub(b.max) {
                Some(min) => Some((min, a.max - b.min)),
                None if flags.has(Flags::NUW) => Some((0, a.max.saturating_sub(b.min))),
                None => None,
            };

            let signed = if flags.has(Flags::NSW) {
                let min = a.smin.saturating_sub(b.smax).clamp(any.smin, any.smax);
                let max = a.smax.saturating_sub(b.smin).clamp(any.smin, any.smax);

                Some((min, max))
            } else {
                a.smin.checked_sub(b.smax).zip(a.smax.checked_sub(b.smin))
            };

            ranged(to, sum_bits(a, b, true, mask), unsigned, signed)
        }

        Op::Mul => {
            let zeros = low((a.trailing() + b.trailing()).min(bits));

            let unsigned = match a.max.checked_mul(b.max) {
                Some(max) if max <= mask => Some((a.min * b.min, max)),
                _ if flags.has(Flags::NUW) => Some((a.min.saturating_mul(b.min).min(mask), mask)),
                _ => None,
            };

            let (min, max) = products(a, b);

            let signed = if flags.has(Flags::NSW) {
                let min = min.max(i128::from(any.smin)) as i64;
                let max = max.min(i128::from(any.smax)) as i64;

                Some((min, max))
            } else {
                i64::try_from(min).ok().zip(i64::try_from(max).ok())
            };

            // A flag that promises what cannot be leaves nothing.
            let signed = signed.filter(|(min, max)| min <= max);

            ranged(to, (zeros, 0), unsigned, signed)
        }

        Op::UDiv if b.min > 0 => Fact::range(to, a.min / b.max, a.max / b.min),
        Op::UDiv => Fact::range(to, 0, a.max),

        // The least divisor takes a number the farthest from zero.
        Op::SDiv if b.smin > 0 => {
            let min = a.smin / if a.smin < 0 { b.smin } else { b.smax };
            let max = a.smax / if a.smax < 0 { b.smax } else { b.smin };

            Fact::srange(to, min, max)
        }

        // A lesser number is its own rest.
        Op::URem if a.max < b.min => *a,

        Op::URem if b.max > 0 => match b.known() {
            Some(n) if n.is_power_of_two() => Fact::bits(to, a.zero | !(n - 1), a.one & (n - 1)),
            _ => Fact::range(to, 0, a.max.min(b.max - 1)),
        },

        // The rest has the sign of the dividend, and is no farther from zero.
        Op::SRem if b.smin > 0 => {
            let min = a.smin.min(0).max(1 - b.smax);
            let max = a.smax.max(0).min(b.smax - 1);

            Fact::srange(to, min, max)
        }

        Op::MulHiU => {
            let high = |x: u64, y: u64| (u128::from(x) * u128::from(y) >> bits) as u64;

            Fact::range(to, high(a.min, b.min), high(a.max, b.max))
        }

        Op::MulHiS => {
            let (min, max) = products(a, b);

            Fact::srange(to, (min >> bits) as i64, (max >> bits) as i64)
        }

        Op::And => {
            let mut out = Fact::bits(to, a.zero | b.zero, a.one & b.one);
            out.max = out.max.min(a.max).min(b.max);

            out
        }

        Op::Or => {
            let mut out = Fact::bits(to, a.zero & b.zero, a.one | b.one);
            out.min = out.min.max(a.min).max(b.min);

            out
        }

        Op::Xor => {
            let zero = a.zero & b.zero | a.one & b.one;
            let one = a.zero & b.one | a.one & b.zero;

            Fact::bits(to, zero, one)
        }

        Op::Shl => {
            if let Some(n) = shift() {
                let fits = a.max.leading_zeros() >= n;
                let unsigned = fits.then(|| (a.min << n, a.max << n));
                let shifted = ranged(to, (a.zero << n | low(n), a.one << n), unsigned, None);

                // This is a product, whose flags say more. A shift to the sign bit is not
                // one as a signed number.
                if n + 1 < bits {
                    let factor = Fact::exact(to, 1 << n);
                    shifted.meet(&int(Op::Mul, flags, to, a, &factor))
                } else {
                    shifted
                }
            } else {
                let least = b.min.min(u64::from(bits)) as u32;
                let zeros = low((a.trailing() + least).min(bits));

                // Without a change of the sign, numbers that are not negative stay so.
                let signed = flags.has(Flags::NSW) && a.smin >= 0;

                ranged(to, (zeros, 0), None, signed.then_some((0, any.smax)))
            }
        }

        Op::LShr => {
            if let Some(n) = shift() {
                let mut out = Fact::bits(to, a.zero >> n | !(mask >> n) & mask, a.one >> n);
                (out.min, out.max) = (a.min >> n, a.max >> n);

                out
            } else {
                Fact::range(to, 0, a.max >> b.min.min(63))
            }
        }

        Op::AShr => match shift() {
            Some(n) => Fact::srange(to, a.smin >> n, a.smax >> n),
            None => Fact::srange(to, a.smin.min(0), a.smax.max(0)),
        },

        // The result is one of the operands, so it has what they have in common.
        Op::UMin => Fact {
            max: a.max.min(b.max),
            ..a.join(b)
        },
        Op::UMax => Fact {
            min: a.min.max(b.min),
            ..a.join(b)
        },
        Op::SMin => Fact {
            smax: a.smax.min(b.smax),
            ..a.join(b)
        },
        Op::SMax => Fact {
            smin: a.smin.max(b.smin),
            ..a.join(b)
        },

        Op::UAddSat => {
            let min = a.min.saturating_add(b.min).min(mask);
            let max = a.max.saturating_add(b.max).min(mask);

            Fact::range(to, min, max)
        }

        Op::USubSat => {
            let min = a.min.saturating_sub(b.max);
            let max = a.max.saturating_sub(b.min);

            Fact::range(to, min, max)
        }

        // The constructor cuts what lies beyond the limits.
        Op::SAddSat => {
            let min = a.smin.saturating_add(b.smin).min(any.smax);
            let max = a.smax.saturating_add(b.smax).max(any.smin);

            Fact::srange(to, min, max)
        }

        Op::SSubSat => {
            let min = a.smin.saturating_sub(b.smax).min(any.smax);
            let max = a.smax.saturating_sub(b.smin).max(any.smin);

            Fact::srange(to, min, max)
        }

        Op::BitRev => {
            let turned = |v: u64| v.reverse_bits() >> (64 - bits);

            Fact::bits(to, turned(a.zero), turned(a.one))
        }

        Op::Popcnt => {
            let min = a.one.count_ones();
            let max = bits - a.zero.count_ones();

            Fact::range(to, u64::from(min), u64::from(max))
        }

        // Bits only appear where the mask has ones.
        Op::Pdep => Fact::bits(to, b.zero, 0),

        Op::Pext => {
            let zeros = (b.zero & mask).count_ones();

            Fact::range(to, 0, a.max.min(low(bits - zeros)))
        }

        Op::ClMul | Op::ClMulHi => {
            // The highest and the lowest ones add their places.
            let used = |v: &Fact| 64 - v.max.leading_zeros();
            let top = (used(a) + used(b)).saturating_sub(1);
            let zeros = low((a.trailing() + b.trailing()).min(bits));

            if op == Op::ClMul {
                Fact::bits(to, zeros | !low(top), 0)
            } else {
                Fact::bits(to, !low(top.saturating_sub(bits)), 0)
            }
        }

        Op::Clz => {
            let zeros = |v: u64| u64::from(v.leading_zeros() - (64 - bits));

            Fact::range(to, zeros(a.max), zeros(a.min))
        }

        Op::Ctz => {
            // The least bit that is certainly one ends the zeros.
            let max = a.one.trailing_zeros().min(bits);

            Fact::range(to, u64::from(a.trailing()), u64::from(max))
        }

        Op::Zext => {
            let mut out = Fact::range(to, a.min, a.max);
            (out.zero, out.one) = (out.zero | a.zero, out.one | a.one);

            out
        }

        Op::Sext => {
            let below = a.elem.mask() >> 1;
            let mut out = Fact::srange(to, a.smin, a.smax);
            (out.zero, out.one) = (out.zero | a.zero & below, out.one | a.one & below);

            out
        }

        Op::Trunc => {
            let unsigned = Some((a.min, a.max));
            let signed = Some((a.smin, a.smax));

            ranged(to, (a.zero, a.one), unsigned, signed)
        }

        _ => any,
    };

    out.tighten()
}

/// Returns a mask of the lower `n` bits.
pub(crate) fn low(n: u32) -> u64 {
    if n >= 64 { u64::MAX } else { (1 << n) - 1 }
}

/// Returns the least and the greatest product of numbers with sign, which lie at the ends
/// of the ranges.
fn products(a: &Fact, b: &Fact) -> (i128, i128) {
    let of = |x: i64, y: i64| i128::from(x) * i128::from(y);

    let ends = [
        of(a.smin, b.smin),
        of(a.smin, b.smax),
        of(a.smax, b.smin),
        of(a.smax, b.smax),
    ];

    (
        ends.into_iter().fold(i128::MAX, i128::min),
        ends.into_iter().fold(i128::MIN, i128::max),
    )
}

/// Combines bits that are zero and one with ranges without and with sign, but does
/// not tighten them. A range that the type cannot hold says nothing, since the value
/// may have wrapped.
fn ranged(
    to: Scalar,
    (zero, one): (u64, u64),
    unsigned: Option<(u64, u64)>,
    signed: Option<(i64, i64)>,
) -> Fact {
    let mask = to.mask();

    let mut out = Fact::any(to);
    (out.zero, out.one) = (zero & mask, one & mask);

    if let Some((min, max)) = unsigned
        && max <= mask
    {
        (out.min, out.max) = (min, max);
    }

    if let Some((min, max)) = signed
        && min >= out.smin
        && max <= out.smax
    {
        (out.smin, out.smax) = (min, max);
    }

    out
}

/// Returns the bits of a sum or difference that are certainly zero, and those that
/// are certainly one.
fn sum_bits(a: &Fact, b: &Fact, sub: bool, mask: u64) -> (u64, u64) {
    // A difference is `a + !b + 1`.
    let (zero, one) = if sub {
        (b.one, b.zero)
    } else {
        (b.zero, b.one)
    };
    let carry = u64::from(sub);

    let most = (!a.zero & mask)
        .wrapping_add(!zero & mask)
        .wrapping_add(carry);
    let least = a.one.wrapping_add(one).wrapping_add(carry);

    // A carry is known where the extreme sums agree on it.
    let carry_zero = !(most ^ a.zero ^ zero);
    let carry_one = least ^ a.one ^ one;
    let known = (a.zero | a.one) & (zero | one) & (carry_zero | carry_one);

    (!most & known, least & known)
}
