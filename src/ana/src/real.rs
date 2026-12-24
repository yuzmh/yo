//! Classes of floating-point numbers.

use yo_yl::{Op, Scalar, eval};

/// A set of classes that a floating-point number may be in.
///
/// A finite number has its sign and, if it is no integer, `FRAC`. An infinity has
/// its sign and `INF`.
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

    /// No class.
    const NONE: Self = Self(0);

    /// Either zero.
    pub(crate) const ZERO: Self = Self::NZERO.join(Self::PZERO);

    /// Every class with a negative sign.
    const MINUS: Self = Self::NEG.join(Self::NZERO);

    /// Every class with a positive sign.
    const PLUS: Self = Self::POS.join(Self::PZERO);

    /// Returns the classes of a constant.
    pub(crate) fn of(elem: Scalar, bits: u64) -> Self {
        let wide = if elem == Scalar::F64 {
            bits
        } else {
            eval(Op::FCast, elem, Scalar::F64, &[bits]).expect("conversions are total")
        };
        let v = f64::from_bits(wide);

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

        let sign = if v < 0.0 { Self::NEG } else { Self::POS };

        if v.is_infinite() {
            sign.join(Self::INF)
        } else if v.fract() != 0.0 {
            sign.join(Self::FRAC)
        } else {
            sign
        }
    }

    /// Returns whether the number may be in one of the classes.
    pub const fn may(self, classes: Self) -> bool {
        self.0 & classes.0 != 0
    }

    /// Returns the union.
    pub(crate) const fn join(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection.
    pub(crate) const fn meet(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns the classes that are not in `other`.
    pub(crate) const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Returns this set if the condition is true, else the empty one.
    pub(crate) const fn when(self, cond: bool) -> Self {
        if cond { self } else { Self::NONE }
    }

    /// Exchanges the signs.
    const fn negate(self) -> Self {
        let keep = self.without(Self::MINUS).without(Self::PLUS);

        // A positive class is the bit above its negative one.
        let up = self.meet(Self::MINUS).0 << 1;
        let down = self.meet(Self::PLUS).0 >> 1;

        Self(keep.0 | up | down)
    }

    /// Returns the classes of the result of an operation. One with a single operand
    /// ignores `b`.
    pub(crate) fn transfer(op: Op, a: Self, b: Self) -> Self {
        match op {
            Op::FNeg => a.negate(),
            Op::FAbs => a.join(a.negate()).without(Self::MINUS),

            Op::FAdd => Self::sum(a, b),
            Op::FSub => Self::sum(a, b.negate()),

            Op::FMul => {
                let either = a.join(b);

                let nan = either.may(Self::NAN)
                    || a.may(Self::INF) && b.may(Self::ZERO)
                    || b.may(Self::INF) && a.may(Self::ZERO);
                let minus = a.may(Self::MINUS) && b.may(Self::PLUS)
                    || a.may(Self::PLUS) && b.may(Self::MINUS);
                let plus = a.may(Self::PLUS) && b.may(Self::PLUS)
                    || a.may(Self::MINUS) && b.may(Self::MINUS);

                // Integers stay integers. Every product may overflow or become zero.
                (either.meet(Self::FRAC).join(Self::INF))
                    .join(Self::NAN.when(nan))
                    .join(Self::MINUS.when(minus))
                    .join(Self::PLUS.when(plus))
            }

            // A NaN gives the other operand.
            Op::FMin | Op::FMax => {
                let nan = a.meet(b).meet(Self::NAN);

                a.join(b).without(Self::NAN).join(nan)
            }

            Op::Sqrt => {
                let nan = Self::NAN.when(a.may(Self::NAN.join(Self::NEG)));
                let root = Self::POS.join(Self::FRAC).join(a.meet(Self::INF));

                a.meet(Self::ZERO)
                    .join(nan)
                    .join(root.when(a.may(Self::POS)))
            }

            Op::Exp | Op::Exp2 => {
                let finite = Self::PLUS.join(Self::FRAC);

                finite.join(Self::INF).join(a.meet(Self::NAN))
            }

            Op::Tanh => Self::ANY
                .without(Self::INF.join(Self::NAN))
                .join(a.meet(Self::NAN)),

            Op::Sin | Op::Cos => {
                let bad = Self::NAN.join(Self::INF);

                Self::ANY.without(bad).join(Self::NAN.when(a.may(bad)))
            }

            Op::Floor | Op::Ceil | Op::Round | Op::FTrunc => {
                let rounded = Self::ZERO.join(Self::NEG).join(Self::POS);

                a.without(Self::FRAC).join(rounded.when(a.may(Self::FRAC)))
            }

            _ => Self::ANY,
        }
    }

    /// Returns the classes of a sum.
    fn sum(a: Self, b: Self) -> Self {
        let either = a.join(b);
        let signs = Self::NEG.join(Self::POS);

        let nan = either.may(Self::NAN) || a.may(Self::INF) && b.may(Self::INF);

        // Opposite numbers give +0, and so does everything but -0 + -0.
        let zero = a.may(Self::NEG) && b.may(Self::POS)
            || a.may(Self::POS) && b.may(Self::NEG)
            || either.may(Self::PZERO);

        // Integers stay integers, but finite numbers may overflow.
        either
            .meet(signs.join(Self::FRAC))
            .join(Self::INF.when(either.may(signs)))
            .join(Self::NAN.when(nan))
            .join(Self::PZERO.when(zero))
            .join(a.meet(b).meet(Self::NZERO))
    }
}
