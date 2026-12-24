//! What an operation tells about its result.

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
        if let Some(out) = Self::fold(op, to, args) {
            return out;
        }
        if args[0].elem.is_float() || to.is_float() {
            return Self::real(op, flags, to, args);
        }
        if op.has(Class::CMP) {
            return Self::truth(compare(op, &args[0], &args[1]));
        }

        Self::int(op, flags, to, args).tighten()
    }

    /// Evaluates the operation if all operands are known integers.
    fn fold(op: Op, to: Scalar, args: &[Self]) -> Option<Self> {
        let mut vals = [0; 3];
        for (slot, a) in vals.iter_mut().zip(args) {
            *slot = a.known()?;
        }

        eval(op, args[0].elem, to, &vals[..args.len()]).map(|v| Self::exact(to, v))
    }

    fn real(op: Op, flags: Flags, to: Scalar, args: &[Self]) -> Self {
        let a = &args[0];
        let mut out = Self::any(to);
        if op.has(Class::CMP) {
            let nan = args.iter().any(|x| x.real.may(Real::NAN));
            let zero = Real::NZERO.join(Real::PZERO);
            let neg = Real::NEG;
            let pos = Real::POS;
            let b = &args[1];
            // What the signs decide.
            let less = !nan && !a.real.may(pos.join(zero)) && !b.real.may(neg)
                || !nan && !a.real.may(pos) && !b.real.may(neg.join(zero));
            let most = !nan && !a.real.may(pos) && !b.real.may(neg);
            let never_less = !a.real.may(neg) && !b.real.may(pos);
            let never_most = !a.real.may(neg.join(zero)) && !b.real.may(pos)
                || !a.real.may(neg) && !b.real.may(pos.join(zero));
            let apart = never_most || less;

            return Self::truth(match op {
                Op::FLt if less => Some(true),
                Op::FLt if never_less => Some(false),
                Op::FLe if most => Some(true),
                Op::FLe if never_most => Some(false),
                Op::FEq if apart => Some(false),
                Op::FNe if apart => Some(true),
                _ => None,
            });
        }

        match op {
            Op::SToF | Op::UToF => {
                let signed = op == Op::SToF;
                // Only half precision is too small for integers.
                let wide = to == Scalar::F16 && a.elem.bits() > 15;
                out.real = Real::of_int(
                    signed && a.smin < 0,
                    if signed { a.smax > 0 } else { a.max > 0 },
                    a.min == 0,
                    wide,
                );
            }
            // NaN gives zero.
            Op::FToS if !a.real.may(Real::NEG) => return Self::srange(to, 0, i64::MAX),
            Op::FCast => {
                out.real = a.real;
                if to.bits() < a.elem.bits() || to == Scalar::F16 || a.elem == Scalar::F16 {
                    // Small numbers may become zero, large ones infinite. Rounding
                    // may lose a fraction, which the set allows.
                    if a.real.may(Real::NEG) {
                        out.real = out.real.join(Real::NZERO).join(Real::INF);
                    }
                    if a.real.may(Real::POS) {
                        out.real = out.real.join(Real::PZERO).join(Real::INF);
                    }
                }
            }
            Op::Bitcast | Op::FToS | Op::FToU => {}
            _ => {
                let mut classes = [Real::ANY; 3];
                for (slot, x) in classes.iter_mut().zip(args) {
                    *slot = x.real;
                }
                out.real = Real::transfer(op, &classes[..args.len()]);
                if flags.has(Flags::NNAN) {
                    out.real = out.real.without(Real::NAN);
                }
            }
        }

        out
    }

    fn int(op: Op, flags: Flags, to: Scalar, args: &[Self]) -> Self {
        let a = &args[0];
        let b = args.get(1).unwrap_or(a);
        let any = Self::any(to);
        let mask = to.mask();
        let bits = to.bits();
        let low = |n: u32| if n >= 64 { u64::MAX } else { (1 << n) - 1 };
        // Combines a range that is right if nothing wraps with known bits.
        let ranged = |zero: u64, one: u64, u: Option<(u64, u64)>, s: Option<(i64, i64)>| {
            let mut out = any;
            (out.zero, out.one) = (zero & mask, one & mask);
            if let Some((min, max)) = u
                && max <= mask
            {
                (out.min, out.max) = (min, max);
            }
            if let Some((min, max)) = s
                && min >= any.smin
                && max <= any.smax
            {
                (out.smin, out.smax) = (min, max);
            }
            out
        };

        match op {
            Op::Add | Op::Sub => {
                let sub = op == Op::Sub;
                let (zero, one) = sum_bits(a, b, sub, mask);
                let (u, s) = if sub {
                    let u = a.min.checked_sub(b.max);
                    let u = match u {
                        Some(min) => Some((min, a.max - b.min)),
                        None if flags.has(Flags::NUW) => Some((0, a.max.saturating_sub(b.min))),
                        None => None,
                    };
                    let s = a.smin.checked_sub(b.smax).zip(a.smax.checked_sub(b.smin));
                    (u, s)
                } else {
                    let max = a.max.checked_add(b.max);
                    let u = match max {
                        Some(max) if max <= mask => Some((a.min + b.min, max)),
                        _ if flags.has(Flags::NUW) => {
                            Some((a.min.saturating_add(b.min).min(mask), mask))
                        }
                        _ => None,
                    };
                    let s = a.smin.checked_add(b.smin).zip(a.smax.checked_add(b.smax));
                    (u, s)
                };
                let s = if flags.has(Flags::NSW) {
                    let (min, max) = if sub {
                        (a.smin.saturating_sub(b.smax), a.smax.saturating_sub(b.smin))
                    } else {
                        (a.smin.saturating_add(b.smin), a.smax.saturating_add(b.smax))
                    };
                    Some((min.clamp(any.smin, any.smax), max.clamp(any.smin, any.smax)))
                } else {
                    s
                };
                ranged(zero, one, u, s)
            }
            Op::Mul => {
                let zeros = low((a.trailing() + b.trailing()).min(bits));
                let u = match a.max.checked_mul(b.max) {
                    Some(max) if max <= mask => Some((a.min * b.min, max)),
                    _ if flags.has(Flags::NUW) => {
                        Some((a.min.saturating_mul(b.min).min(mask), mask))
                    }
                    _ => None,
                };
                let ends = [
                    i128::from(a.smin) * i128::from(b.smin),
                    i128::from(a.smin) * i128::from(b.smax),
                    i128::from(a.smax) * i128::from(b.smin),
                    i128::from(a.smax) * i128::from(b.smax),
                ];
                let min = ends.into_iter().min().expect("four values");
                let max = ends.into_iter().max().expect("four values");
                let s = if flags.has(Flags::NSW) {
                    Some((
                        min.max(i128::from(any.smin)) as i64,
                        max.min(i128::from(any.smax)) as i64,
                    ))
                } else {
                    i64::try_from(min).ok().zip(i64::try_from(max).ok())
                };
                // Contradicting flags may leave nothing.
                let s = s.filter(|(min, max)| min <= max);
                ranged(zeros, 0, u, s)
            }
            Op::UDiv if b.min > 0 => Self::range(to, a.min / b.max, a.max / b.min),
            Op::UDiv => Self::range(to, 0, a.max),
            Op::URem if b.max > 0 => {
                let mut out = Self::range(to, 0, a.max.min(b.max - 1));
                if let Some(n) = b.known().filter(|n| n.is_power_of_two()) {
                    out = Self::bits(to, a.zero | !(n - 1), a.one & (n - 1));
                }
                out
            }
            Op::SDiv if a.is_nonneg() && b.smin > 0 => {
                Self::range(to, a.min / b.max, a.max / b.min)
            }
            Op::SRem if a.is_nonneg() && b.smin > 0 => Self::range(to, 0, a.max.min(b.max - 1)),
            Op::SRem if b.smin > 0 => Self::srange(to, -(b.smax - 1), b.smax - 1),
            Op::MulHiU => {
                let hi = |x: u64, y: u64| (u128::from(x) * u128::from(y) >> bits) as u64;
                Self::range(to, hi(a.min, b.min), hi(a.max, b.max))
            }
            Op::And => {
                let mut out = Self::bits(to, a.zero | b.zero, a.one & b.one);
                out.max = out.max.min(a.max).min(b.max);
                out
            }
            Op::Or => {
                let mut out = Self::bits(to, a.zero & b.zero, a.one | b.one);
                out.min = out.min.max(a.min).max(b.min);
                out
            }
            Op::Xor => Self::bits(
                to,
                a.zero & b.zero | a.one & b.one,
                a.zero & b.one | a.one & b.zero,
            ),
            Op::Shl => match b.known() {
                Some(n) if n < u64::from(bits) => {
                    let n = n as u32;
                    let u = (a.max.leading_zeros() >= n).then(|| (a.min << n, a.max << n));
                    ranged(a.zero << n | low(n), a.one << n, u, None)
                }
                _ => {
                    let n = b.min.min(u64::from(bits)) as u32;
                    ranged(low((a.trailing() + n).min(bits)), 0, None, None)
                }
            },
            Op::LShr => match b.known() {
                Some(n) if n < u64::from(bits) => {
                    let mut out = Self::bits(to, a.zero >> n | !(mask >> n) & mask, a.one >> n);
                    (out.min, out.max) = (a.min >> n, a.max >> n);
                    out
                }
                _ => Self::range(to, 0, a.max >> b.min.min(63)),
            },
            Op::AShr => match b.known() {
                Some(n) if n < u64::from(bits) => Self::srange(to, a.smin >> n, a.smax >> n),
                _ => Self::srange(to, a.smin.min(0), a.smax.max(0)),
            },
            Op::UMin => Self::range(to, a.min.min(b.min), a.max.min(b.max)),
            Op::UMax => Self::range(to, a.min.max(b.min), a.max.max(b.max)),
            Op::SMin => Self::srange(to, a.smin.min(b.smin), a.smax.min(b.smax)),
            Op::SMax => Self::srange(to, a.smin.max(b.smin), a.smax.max(b.smax)),
            Op::UAddSat => Self::range(
                to,
                a.min.saturating_add(b.min).min(mask),
                a.max.saturating_add(b.max).min(mask),
            ),
            Op::USubSat => {
                Self::range(to, a.min.saturating_sub(b.max), a.max.saturating_sub(b.min))
            }
            Op::Popcnt => Self::range(
                to,
                u64::from(a.one.count_ones()),
                u64::from(bits - a.zero.count_ones()),
            ),
            Op::Clz => {
                let lead = |v: u64| u64::from(v.leading_zeros() - (64 - bits));
                Self::range(to, lead(a.max), lead(a.min))
            }
            Op::Ctz => {
                let most = if a.one == 0 {
                    bits
                } else {
                    a.one.trailing_zeros()
                };
                Self::range(to, u64::from(a.trailing()), u64::from(most))
            }
            Op::Zext => {
                let mut out = Self::range(to, a.min, a.max);
                (out.zero, out.one) = (out.zero | a.zero, out.one | a.one);
                out
            }
            Op::Sext => {
                let mut out = Self::srange(to, a.smin, a.smax);
                let keep = a.elem.mask() >> 1;
                (out.zero, out.one) = (out.zero | a.zero & keep, out.one | a.one & keep);
                out
            }
            Op::Trunc => ranged(
                a.zero,
                a.one,
                (a.max <= mask).then_some((a.min, a.max)),
                Some((a.smin, a.smax)),
            ),
            _ => any,
        }
    }
}

/// Returns the known bits of a sum or difference.
fn sum_bits(a: &Fact, b: &Fact, sub: bool, mask: u64) -> (u64, u64) {
    // A difference is `a + !b + 1`.
    let (bz, bo) = if sub {
        (b.one, b.zero)
    } else {
        (b.zero, b.one)
    };
    let carry = u64::from(sub);
    let most = (!a.zero & mask)
        .wrapping_add(!bz & mask)
        .wrapping_add(carry);
    let least = a.one.wrapping_add(bo).wrapping_add(carry);
    // A carry is known where the extreme sums agree on it.
    let carry_zero = !(most ^ a.zero ^ bz);
    let carry_one = least ^ a.one ^ bo;
    let known = (a.zero | a.one) & (bz | bo) & (carry_zero | carry_one);

    (!most & known, least & known)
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
