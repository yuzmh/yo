//! Classes of floating-point numbers.

use yo_yl::{Op, Scalar, eval};

/// A set of classes that a floating-point number may be in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Real(u8);

impl Real {
    /// Not a number.
    pub const NAN: Self = Self(1);
    /// Either infinity.
    pub const INF: Self = Self(2);
    /// Less than zero.
    pub const NEG: Self = Self(4);
    /// Greater than zero.
    pub const POS: Self = Self(8);
    /// Negative zero.
    pub const NZERO: Self = Self(16);
    /// Positive zero.
    pub const PZERO: Self = Self(32);
    /// Finite, but no integer.
    pub const FRAC: Self = Self(64);
    /// Every class.
    pub const ANY: Self = Self(127);

    /// Returns the classes of a constant. A finite number has its sign and,
    /// if so, `FRAC`; an infinity has its sign and `INF`.
    pub fn of(elem: Scalar, bits: u64) -> Self {
        let v = f64::from_bits(if elem == Scalar::F64 {
            bits
        } else {
            eval(Op::FCast, elem, Scalar::F64, &[bits]).expect("conversions are total")
        });
        if v.is_nan() {
            return Self::NAN;
        }
        if v == 0.0 {
            return if v.is_sign_negative() {
                Self::NZERO
            } else {
                Self::PZERO
            };
        }
        let mut out = if v < 0.0 { Self::NEG } else { Self::POS };
        if v.is_infinite() {
            out = out.join(Self::INF);
        } else if v.fract() != 0.0 {
            out = out.join(Self::FRAC);
        }

        out
    }

    /// Returns the union.
    pub const fn join(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection.
    pub const fn meet(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns the classes that are not in `other`.
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Returns whether the number may be in one of the classes.
    pub const fn may(self, classes: Self) -> bool {
        self.0 & classes.0 != 0
    }

    /// Returns whether the number is certainly zero or greater, and no NaN.
    pub const fn is_nonneg(self) -> bool {
        !self.may(Self(1 | 4))
    }

    /// Exchanges the signs.
    const fn negate(self) -> Self {
        let keep = self.0 & (1 | 2 | 64);
        let up = (self.0 & (4 | 16)) << 1;
        let down = (self.0 & (8 | 32)) >> 1;
        Self(keep | up | down)
    }

    /// Returns the classes of the result of an operation.
    pub(crate) fn transfer(op: Op, args: &[Self]) -> Self {
        let a = args.first().copied().unwrap_or(Self::ANY);
        let b = args.get(1).copied().unwrap_or(Self::ANY);
        let zero = Self::NZERO.join(Self::PZERO);
        let signs = |a: Self| a.0 >> 2 & 1 | a.0 >> 4 & 1 != 0;
        let nan = |on: bool| if on { Self::NAN } else { Self(0) };
        let either = Self(a.0 | b.0);

        match op {
            Op::FNeg => a.negate(),
            Op::FAbs => Self((a.0 | a.negate().0) & !(4 | 16)),
            Op::FAdd | Op::FSub => {
                let b = if op == Op::FSub { b.negate() } else { b };
                let either = Self(a.0 | b.0);
                let mut out = nan(either.may(Self::NAN) || a.may(Self::INF) && b.may(Self::INF));
                // Finite numbers may overflow. Integers stay integers.
                if either.may(Self::NEG.join(Self::POS)) {
                    out = out.join(Self::INF);
                }
                out = out.join(either.meet(Self::NEG.join(Self::POS).join(Self::FRAC)));
                // Opposite numbers give +0, and so does everything but -0 + -0.
                if a.may(Self::NEG) && b.may(Self::POS)
                    || a.may(Self::POS) && b.may(Self::NEG)
                    || either.may(Self::PZERO)
                {
                    out = out.join(Self::PZERO);
                }
                if a.may(Self::NZERO) && b.may(Self::NZERO) {
                    out = out.join(Self::NZERO);
                }
                out
            }
            Op::FMul => {
                let mut out = nan(either.may(Self::NAN)
                    || a.may(Self::INF) && b.may(zero)
                    || b.may(Self::INF) && a.may(zero));
                let plus = |x: Self| x.may(Self::POS.join(Self::PZERO));
                if signs(a) && plus(b) || plus(a) && signs(b) {
                    out = out.join(Self::NEG).join(Self::NZERO);
                }
                if plus(a) && plus(b) || signs(a) && signs(b) {
                    out = out.join(Self::POS).join(Self::PZERO);
                }
                out.join(Self::INF).join(either.meet(Self::FRAC))
            }
            Op::FMin | Op::FMax => {
                let nan = nan(a.may(Self::NAN) && b.may(Self::NAN));
                either.without(Self::NAN).join(nan)
            }
            Op::Sqrt => {
                let mut out = nan(a.may(Self::NAN.join(Self::NEG))).join(a.meet(zero));
                if a.may(Self::POS) {
                    out = out.join(Self::POS).join(Self::FRAC).join(a.meet(Self::INF));
                }
                out
            }
            Op::Exp | Op::Exp2 => Self::POS
                .join(Self::PZERO)
                .join(Self::INF)
                .join(Self::FRAC)
                .join(a.meet(Self::NAN)),
            Op::Tanh => Self::ANY
                .without(Self::INF.join(Self::NAN))
                .join(a.meet(Self::NAN)),
            Op::Sin | Op::Cos => {
                let bad = nan(a.may(Self::NAN.join(Self::INF)));
                Self::ANY.without(Self::INF.join(Self::NAN)).join(bad)
            }
            Op::Floor | Op::Ceil | Op::Round | Op::FTrunc => {
                let mut out = a.without(Self::FRAC);
                if a.may(Self::FRAC) {
                    out = out.join(zero).join(Self::NEG).join(Self::POS);
                }
                out
            }
            _ => Self::ANY,
        }
    }

    /// Returns the classes of an integer after conversion. Zero has no sign there.
    pub(crate) fn of_int(may_neg: bool, may_pos: bool, may_zero: bool, may_inf: bool) -> Self {
        let mut out = Self(0);
        for (on, class) in [
            (may_neg, Self::NEG),
            (may_pos, Self::POS),
            (may_zero, Self::PZERO),
            (may_inf, Self::INF),
        ] {
            if on {
                out = out.join(class);
            }
        }

        out
    }
}
