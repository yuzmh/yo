//! Functions of single precision from basic operations.
//!
//! Each function reduces its argument to a small interval, evaluates a polynomial
//! there, and rebuilds the result from both. The reductions and minimax polynomials
//! are those of the Cephes library by Stephen L. Moshier, evaluated with fused
//! operations. Backends turn them into vector code, where a call into the C library
//! would work on one element.
//!
//! `tests/math.rs` compares a sample of all numbers with double precision, and has a
//! bound for the error of each function. Two have limits that callers have to know:
//!
//! - Sine and cosine are exact to about two units in the last place up to 2^20.
//!   Beyond, the reduction of the angle loses digits. From about 2^24 on the results
//!   mean nothing, and may even be greater than 1.
//! - The power takes a positive base. It gives NaN for a negative one, and for 0^0.

use std::f64::consts::{FRAC_2_PI, LOG2_E};

use yo_yl::{Builder, Flags, Inst, Op, Scalar, Ty, Val};

/// The upper part of the logarithm of 2. It has few digits, so that its product with
/// an exponent is exact.
const LN2_HI: f64 = 0.693_359_375;

/// The logarithm of 2 without [`LN2_HI`].
const LN2_LO: f64 = -2.121_944_4e-4;

/// Half of pi with a negative sign, in three parts of single precision.
const MINUS_HALF_PI: [f64; 3] = [
    -1.570_796_251_296_997,
    -7.549_789_415_861_596e-8,
    -5.390_302_529_957_765e-15,
];

/// The bits of the square root of 1/2.
const ROOT: i64 = 0x3F35_04F3;

/// The bits of the mantissa.
const MANTISSA: i64 = 0x7F_FFFF;

/// The number of bits of the mantissa.
const MANTISSA_BITS: i64 = 23;

/// The exponent bits of 1.
const BIAS: i64 = 127;

// Coefficients of polynomials, highest power first.

/// `e^r` for `r` up to half of the logarithm of 2.
const EXP: [f64; 8] = [
    1.987_569_15e-4,
    1.398_199_950_7e-3,
    8.333_451_907_3e-3,
    4.166_579_589_4e-2,
    1.666_666_545_9e-1,
    5.000_000_120_1e-1,
    1.0,
    1.0,
];

/// `2^r` for `r` up to 1/2.
const EXP2: [f64; 7] = [
    1.535_336_188_319_5e-4,
    1.339_887_440_266_574e-3,
    9.618_437_357_674_64e-3,
    5.550_332_471_162_809e-2,
    2.402_264_791_363_012e-1,
    6.931_472_028_550_42e-1,
    1.0,
];

/// `(log(1 + f) - f + f^2 / 2) / f^3` for `1 + f` between the roots of 1/2 and 2.
const LOG: [f64; 9] = [
    7.037_683_629_2e-2,
    -1.151_461_031e-1,
    1.167_699_874e-1,
    -1.242_014_084_6e-1,
    1.424_932_278_7e-1,
    -1.666_805_766_5e-1,
    2.000_071_476_5e-1,
    -2.499_999_399_3e-1,
    3.333_333_117_4e-1,
];

/// `(sin(r) / r - 1) / r^2` in `r^2`, for `r` up to a quarter of pi.
const SIN: [f64; 3] = [-1.951_529_589_1e-4, 8.332_160_873_6e-3, -1.666_665_461_1e-1];

/// `cos(r)` in `r^2`, for `r` up to a quarter of pi.
const COS: [f64; 5] = [
    2.443_315_711_809_948e-5,
    -1.388_731_625_493_765e-3,
    4.166_664_568_298_827e-2,
    -0.5,
    1.0,
];

/// `(tanh(x) / x - 1) / x^2` in `x^2`, for `x` up to 0.625.
const TANH: [f64; 5] = [
    -5.704_988_727_45e-3,
    2.063_908_879_54e-2,
    -5.373_971_555_31e-2,
    1.333_144_220_36e-1,
    -3.333_328_194_22e-1,
];

/// Returns whether [`expand`] has the function. The power is less exact than the
/// others, so it has to be allowed.
pub(crate) fn is_function(inst: &Inst) -> bool {
    match inst.op {
        Op::Exp | Op::Exp2 | Op::Log | Op::Log2 | Op::Sin | Op::Cos | Op::Tanh => true,
        Op::Pow => inst.flags.has(Flags::AFN),
        _ => false,
    }
}

/// Appends the expansion of a function of single precision.
pub(crate) fn expand(b: &mut Builder, inst: &Inst, args: &[Val]) -> Val {
    let mut m = Math {
        ty: inst.ty,
        flags: inst.flags,
        b,
    };

    match inst.op {
        Op::Exp => m.exp(args[0]),
        Op::Exp2 => m.exp2(args[0]),
        Op::Log => m.log(args[0]),
        Op::Log2 => m.log2(args[0]),
        Op::Sin => m.sin(args[0]),
        Op::Cos => m.cos(args[0]),
        Op::Tanh => m.tanh(args[0]),
        Op::Pow => m.pow(args[0], args[1]),
        op => unreachable!("{op:?} is no function"),
    }
}

/// Appends operations on numbers of one type.
struct Math<'b> {
    b: &'b mut Builder,

    /// Single precision, with any lanes or shape.
    ty: Ty,

    /// The flags of the function that is expanded.
    flags: Flags,
}

/// A positive number `m * 2^e`, where `m` lies between the roots of 1/2 and 2.
struct Split {
    /// The exponent `e`, as a floating-point number.
    e: Val,

    /// `m - 1`, which is exact.
    f: Val,

    /// The square of `f`.
    square: Val,

    /// `log(m) - f + f^2 / 2`.
    tail: Val,
}

impl Math<'_> {
    fn real(&mut self, v: f64) -> Val {
        self.b.real(self.ty, v)
    }

    fn int(&mut self, v: i64) -> Val {
        self.b.int(self.ty.with(Scalar::I32), v)
    }

    fn op(&mut self, op: Op, a: Val, b: Val) -> Val {
        self.b.binary(op, a, b)
    }

    fn fma(&mut self, a: Val, b: Val, c: Val) -> Val {
        self.b.elem(Op::Fma, &[a, b, c], Flags::NONE)
    }

    /// Returns the bits of a number as an integer.
    fn bits_of(&mut self, v: Val) -> Val {
        self.b.cast(Op::Bitcast, v, Scalar::I32)
    }

    /// Returns the number with the given bits.
    fn real_of(&mut self, v: Val) -> Val {
        self.b.cast(Op::Bitcast, v, Scalar::F32)
    }

    /// Evaluates a polynomial, highest power first.
    fn poly(&mut self, x: Val, coefs: &[f64]) -> Val {
        let mut out = self.real(coefs[0]);

        for &c in &coefs[1..] {
            let c = self.real(c);
            out = self.fma(out, x, c);
        }

        out
    }

    /// Returns `other` where `x` is no NaN, and `x` elsewhere.
    fn keep_nan(&mut self, x: Val, other: Val) -> Val {
        if self.flags.has(Flags::NNAN) {
            return other;
        }

        let nan = self.op(Op::FNe, x, x);

        self.b.select(nan, x, other)
    }

    /// Returns `v * 2^n` for an integer `n` of up to twice the exponent range.
    fn scale(&mut self, v: Val, n: Val) -> Val {
        // Two factors, as one cannot reach the least and greatest numbers.
        let one = self.int(1);
        let half = self.op(Op::AShr, n, one);
        let rest = self.op(Op::Sub, n, half);

        let mut out = v;

        for e in [half, rest] {
            let bias = self.int(BIAS);
            let shift = self.int(MANTISSA_BITS);

            let e = self.op(Op::Add, e, bias);
            let bits = self.op(Op::Shl, e, shift);
            let power = self.real_of(bits);

            out = self.op(Op::FMul, out, power);
        }

        out
    }

    /// Returns the nearest integer, as a floating-point number and as an integer.
    fn nearest(&mut self, x: Val) -> (Val, Val) {
        let n = self.b.unary(Op::Round, x);

        (n, self.b.cast(Op::FToS, n, Scalar::I32))
    }

    /// Returns the number between `lo` and `hi` that is closest to `x`, or `hi` for
    /// a NaN.
    fn clamp(&mut self, x: Val, lo: f64, hi: f64) -> Val {
        let (lo, hi) = (self.real(lo), self.real(hi));
        let x = self.op(Op::FMin, x, hi);

        self.op(Op::FMax, x, lo)
    }

    /// Returns `e^x = 2^n * e^r`, where `x = n * log(2) + r`.
    fn exp(&mut self, x: Val) -> Val {
        // Beyond these the result is 0 or infinite anyway.
        let y = self.clamp(x, -104.0, 89.0);

        let k = self.real(LOG2_E);
        let t = self.op(Op::FMul, y, k);
        let (n, e) = self.nearest(t);

        // Two steps keep the digits that cancel.
        let (hi, lo) = (self.real(-LN2_HI), self.real(-LN2_LO));
        let r = self.fma(n, hi, y);
        let r = self.fma(n, lo, r);

        let p = self.poly(r, &EXP);
        let out = self.scale(p, e);

        self.keep_nan(x, out)
    }

    /// Returns `2^x = 2^n * 2^r`, where `x = n + r`.
    fn exp2(&mut self, x: Val) -> Val {
        // Beyond these the result is 0 or infinite anyway.
        let y = self.clamp(x, -151.0, 129.0);

        let (n, e) = self.nearest(y);
        let r = self.op(Op::FSub, y, n);

        let p = self.poly(r, &EXP2);
        let out = self.scale(p, e);

        self.keep_nan(x, out)
    }

    /// Splits a positive number, and evaluates the logarithm of its mantissa.
    fn split(&mut self, x: Val) -> Split {
        // Numbers below the normal range are scaled into it.
        let least = self.real(f64::from(f32::MIN_POSITIVE));
        let small = self.op(Op::FLt, x, least);
        let up = self.real((1u32 << MANTISSA_BITS).into());
        let scaled = self.op(Op::FMul, x, up);
        let y = self.b.select(small, scaled, x);

        // The distance to the root has the exponent in its upper bits.
        let bits = self.bits_of(y);
        let root = self.int(ROOT);
        let t = self.op(Op::Sub, bits, root);
        let shift = self.int(MANTISSA_BITS);
        let e = self.op(Op::AShr, t, shift);

        let mask = self.int(MANTISSA);
        let m = self.op(Op::And, t, mask);
        let m = self.op(Op::Add, m, root);
        let m = self.real_of(m);

        let (zero, down) = (self.int(0), self.int(-MANTISSA_BITS));
        let fix = self.b.select(small, down, zero);
        let e = self.op(Op::Add, e, fix);
        let e = self.b.cast(Op::SToF, e, Scalar::F32);

        let one = self.real(1.0);
        let f = self.op(Op::FSub, m, one);
        let square = self.op(Op::FMul, f, f);

        let p = self.poly(f, &LOG);
        let p = self.op(Op::FMul, p, f);
        let tail = self.op(Op::FMul, p, square);

        Split { e, f, square, tail }
    }

    /// Corrects the logarithm of zero, infinity, NaN and negative numbers.
    fn log_limits(&mut self, x: Val, out: Val) -> Val {
        let zero = self.real(0.0);
        let least = self.real(f64::NEG_INFINITY);
        let most = self.real(f64::INFINITY);
        let nan = self.real(f64::NAN);

        // Infinity stays, and so does NaN.
        let ok = self.op(Op::FLt, x, most);
        let out = self.b.select(ok, out, x);

        let below = self.op(Op::FLt, x, zero);
        let out = self.b.select(below, nan, out);

        let none = self.op(Op::FEq, x, zero);

        self.b.select(none, least, out)
    }

    /// Returns `log(x) = e * log(2) + log(m)`.
    fn log(&mut self, x: Val) -> Val {
        let Split { e, f, square, tail } = self.split(x);

        // The terms are added from the least to the greatest.
        let lo = self.real(LN2_LO);
        let y = self.fma(e, lo, tail);

        let half = self.real(-0.5);
        let y = self.fma(half, square, y);
        let r = self.op(Op::FAdd, f, y);

        let hi = self.real(LN2_HI);
        let out = self.fma(e, hi, r);

        self.log_limits(x, out)
    }

    /// Returns `log2(x) = e + log(m) * log2(e)`.
    fn log2(&mut self, x: Val) -> Val {
        let Split { e, f, square, tail } = self.split(x);

        let half = self.real(-0.5);
        let y = self.fma(half, square, tail);

        // The factor is 1 plus this, so that the leading terms stay exact.
        let k = self.real(LOG2_E - 1.0);
        let t = self.op(Op::FMul, y, k);
        let t = self.fma(f, k, t);

        // The terms are added from the least to the greatest.
        let t = self.op(Op::FAdd, t, y);
        let t = self.op(Op::FAdd, t, f);
        let out = self.op(Op::FAdd, t, e);

        self.log_limits(x, out)
    }

    /// Returns the sine, with the sign of a zero kept.
    fn sin(&mut self, x: Val) -> Val {
        let (r, q) = self.quadrant(x);
        let out = self.wave(r, q);

        if self.flags.has(Flags::NSZ) {
            return out;
        }

        // The sums of the reduction turn -0 into +0.
        let zero = self.real(0.0);
        let same = self.op(Op::FEq, x, zero);

        self.b.select(same, x, out)
    }

    /// Returns the cosine.
    fn cos(&mut self, x: Val) -> Val {
        let (r, q) = self.quadrant(x);

        // The cosine is the sine one quadrant later.
        let one = self.int(1);
        let q = self.op(Op::Add, q, one);

        self.wave(r, q)
    }

    /// Splits an angle into `r + q * pi / 2` with an integer `q` and the least `r`.
    fn quadrant(&mut self, x: Val) -> (Val, Val) {
        let k = self.real(FRAC_2_PI);
        let t = self.op(Op::FMul, x, k);
        let (n, q) = self.nearest(t);

        let mut r = x;

        for part in MINUS_HALF_PI {
            let part = self.real(part);
            r = self.fma(n, part, r);
        }

        (r, q)
    }

    /// Returns the sine of `r + q * pi / 2`, for `r` up to a quarter of pi.
    fn wave(&mut self, r: Val, q: Val) -> Val {
        let z = self.op(Op::FMul, r, r);

        let sin = self.poly(z, &SIN);
        let sin = self.op(Op::FMul, sin, z);
        let sin = self.fma(sin, r, r);

        let cos = self.poly(z, &COS);

        // Odd quadrants take the cosine.
        let one = self.int(1);
        let odd = self.op(Op::And, q, one);
        let zero = self.int(0);
        let odd = self.op(Op::Ne, odd, zero);
        let out = self.b.select(odd, cos, sin);

        // The second bit of the quadrant is the sign.
        let two = self.int(2);
        let sign = self.op(Op::And, q, two);
        let thirty = self.int(30);
        let sign = self.op(Op::Shl, sign, thirty);

        let bits = self.bits_of(out);
        let bits = self.op(Op::Xor, bits, sign);

        self.real_of(bits)
    }

    /// Returns a polynomial for small numbers, and `1 - 2 / (e^2x + 1)` for others.
    fn tanh(&mut self, x: Val) -> Val {
        let a = self.b.unary(Op::FAbs, x);
        let z = self.op(Op::FMul, x, x);

        let p = self.poly(z, &TANH);
        let p = self.op(Op::FMul, p, z);
        let small = self.fma(p, x, x);

        let twice = self.op(Op::FAdd, a, a);
        let e = self.exp(twice);
        let one = self.real(1.0);
        let e = self.op(Op::FAdd, e, one);
        let minus = self.real(-2.0);
        let t = self.op(Op::FDiv, minus, e);
        let large = self.op(Op::FAdd, t, one);

        let edge = self.real(0.625);
        let is_small = self.op(Op::FLt, a, edge);
        let out = self.b.select(is_small, small, large);

        // Both have the sign of `x` already or none, except for the small one of -0.
        self.op(Op::CopySign, out, x)
    }

    /// Returns `x^y = 2^(y * log2(x))` for a positive `x`. The relative error grows
    /// with the exponent of the result.
    fn pow(&mut self, x: Val, y: Val) -> Val {
        let l = self.log2(x);
        let p = self.op(Op::FMul, y, l);

        self.exp2(p)
    }
}
