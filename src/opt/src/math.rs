//! Functions of single precision from basic operations.
//!
//! Each function reduces its argument to a small interval, evaluates a polynomial
//! there, and rebuilds the result from both. The reductions and minimax polynomials
//! are those of the Cephes library by Stephen L. Moshier, evaluated with fused
//! operations. Backends turn them into vector code, where a call into the C library
//! would work on one element.
//!
//! `tests/math.rs` compares a sample of all numbers with double precision, and has a
//! bound for the error of each function. All of them give what the C standard says for
//! zeros, infinities and NaNs, and are exact to two units in the last place. Only
//! where a function may be approximated ([`Flags::AFN`]), two are cheaper:
//!
//! - Sine and cosine keep these digits up to angles of 2^20. Beyond, the reduction
//!   loses digits. From about 2^24 on the results mean nothing, and may even be
//!   greater than 1.
//! - The relative error of a power grows with the exponent of the result, to about 250
//!   units for the greatest and least numbers.
//!
//! The expansions rely on the exact rounding of each operation. Only their users have
//! flags that permit a backend to regroup them.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, LOG2_E};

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

/// The greatest angle that [`MINUS_HALF_PI`] reduces well enough. Beyond, the number of
/// quadrants is so inexact that the rest may leave the range of the polynomials.
const NEAR: f64 = 262_144.0;

/// The binary digits of `2 / pi` after the point, behind 32 zeros.
const TWO_OVER_PI: [i64; 7] = [
    0,
    0xA2F9_836E,
    0x4E44_1529,
    0xFC27_57D1,
    0xF534_DDC0,
    0xDB62_9599,
    0x3C43_9041,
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

/// `(atanh(q) / q - 1) / q^2` in `q^2`, for `q` up to 0.1716.
const ATANH: [f64; 4] = [0.1214000508, 0.1424938291, 0.2000048608, 0.3333333135];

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

/// Returns whether an operation is a function that [`expand`] has.
pub(crate) fn is_function(op: Op) -> bool {
    matches!(
        op,
        Op::Exp | Op::Exp2 | Op::Log | Op::Log2 | Op::Sin | Op::Cos | Op::Tanh | Op::Pow
    )
}

/// Appends the expansion of a function of single precision. If the device has
/// functions, an approximated power uses its exponential and logarithm.
pub(crate) fn expand(b: &mut Builder, inst: &Inst, args: &[Val], native: bool) -> Val {
    let mut m = Math {
        ty: inst.ty,
        flags: inst.flags,
        b,
    };

    match inst.op {
        Op::Exp => m.exp(args[0]),
        Op::Exp2 => m.exp2(args[0], None),
        Op::Log => m.log(args[0]),
        Op::Log2 => m.log2(args[0]),
        Op::Sin => m.sin(args[0]),
        Op::Cos => m.cos(args[0]),
        Op::Tanh => m.tanh(args[0]),
        Op::Pow => m.pow(args[0], args[1], native),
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

    /// Returns `2^x = 2^n * 2^r`, where `x = n + r`. The number may have more digits
    /// in a second part.
    fn exp2(&mut self, x: Val, more: Option<Val>) -> Val {
        // Beyond these the result is 0 or infinite anyway.
        let y = self.clamp(x, -151.0, 129.0);

        let (n, e) = self.nearest(y);
        let mut r = self.op(Op::FSub, y, n);

        if let Some(more) = more {
            // Within the limits it is less than this. Beyond, it may be anything.
            let more = self.clamp(more, -6e-5, 6e-5);
            r = self.op(Op::FAdd, r, more);
        }

        let p = self.poly(r, &EXP2);
        let out = self.scale(p, e);

        self.keep_nan(x, out)
    }

    /// Splits a positive number into its exponent, and its mantissa less one. See
    /// [`Split`].
    fn parts(&mut self, x: Val) -> (Val, Val) {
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

        (e, self.op(Op::FSub, m, one))
    }

    /// Splits a positive number, and evaluates the logarithm of its mantissa.
    fn split(&mut self, x: Val) -> Split {
        let (e, f) = self.parts(x);
        let square = self.op(Op::FMul, f, f);

        let p = self.poly(f, &LOG);
        let p = self.op(Op::FMul, p, f);
        let tail = self.op(Op::FMul, p, square);

        Split { e, f, square, tail }
    }

    /// Corrects the logarithm of zero, infinity and NaN.
    fn poles(&mut self, x: Val, out: Val) -> Val {
        let zero = self.real(0.0);
        let least = self.real(f64::NEG_INFINITY);
        let most = self.real(f64::INFINITY);

        // Infinity stays, and so does NaN.
        let ok = self.op(Op::FLt, x, most);
        let out = self.b.select(ok, out, x);

        let none = self.op(Op::FEq, x, zero);

        self.b.select(none, least, out)
    }

    /// Corrects the logarithm of zero, infinity, NaN and negative numbers.
    fn log_limits(&mut self, x: Val, out: Val) -> Val {
        let out = self.poles(x, out);

        let (zero, nan) = (self.real(0.0), self.real(f64::NAN));
        let below = self.op(Op::FLt, x, zero);

        self.b.select(below, nan, out)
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
        let out = self.log2_inner(x);

        self.log_limits(x, out)
    }

    /// Returns the binary logarithm of a positive and finite number.
    fn log2_inner(&mut self, x: Val) -> Val {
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

        self.op(Op::FAdd, t, e)
    }

    /// Returns the binary logarithm of a positive and finite number as the sum of two
    /// parts, which have about 30 correct digits.
    fn log2_pair(&mut self, x: Val) -> (Val, Val) {
        let (e, f) = self.parts(x);

        // The logarithm of `1 + f` is twice the inverse hyperbolic tangent of
        // `q = f / (2 + f)`, which needs a second part as well.
        let (one, two, minus) = (self.real(1.0), self.real(2.0), self.real(-2.0));
        let d = self.op(Op::FAdd, f, two);
        let inverse = self.op(Op::FDiv, one, d);
        let q = self.op(Op::FMul, f, inverse);

        let back = self.b.unary(Op::FNeg, q);
        let rest = self.fma(q, minus, f);
        let rest = self.fma(back, f, rest);
        let q_lo = self.op(Op::FMul, rest, inverse);

        // The square and the cube of `q`, in two parts too.
        let z = self.op(Op::FMul, q, q);
        let twice = self.op(Op::FAdd, q_lo, q_lo);
        let z_lo = self.product_rest(q, q, z);
        let z_lo = self.fma(q, twice, z_lo);

        let cube = self.op(Op::FMul, z, q);
        let cube_lo = self.product_rest(z, q, cube);
        let cube_lo = self.fma(z_lo, q, cube_lo);
        let cube_lo = self.fma(z, q_lo, cube_lo);

        // What the series adds to `q`.
        let (&third, coefs) = ATANH.split_last().expect("the series has terms");
        let p = self.poly(z, coefs);
        let p = self.op(Op::FMul, p, z);
        let third = self.real(third);
        let (p, p_lo) = self.sum(third, p);

        let tail = self.fma(cube_lo, p, q_lo);
        let tail = self.fma(cube, p_lo, tail);
        let tail = self.fma(cube, p, tail);

        // The factor turns it into a binary logarithm.
        let factor = 2.0 * LOG2_E;
        let upper = f64::from(factor as f32);
        let (k, k_lo) = (self.real(upper), self.real(factor - upper));

        let hi = self.op(Op::FMul, q, k);
        let lo = self.product_rest(q, k, hi);
        let lo = self.fma(q, k_lo, lo);
        let lo = self.fma(tail, k, lo);

        // The exponent is zero, or greater than what is added.
        let (sum, rest) = self.sum(e, hi);
        let lo = self.op(Op::FAdd, rest, lo);

        self.sum(sum, lo)
    }

    /// Returns what the rounded product `p` of two numbers lacks, exactly.
    fn product_rest(&mut self, a: Val, b: Val, p: Val) -> Val {
        let p = self.b.unary(Op::FNeg, p);

        self.fma(a, b, p)
    }

    /// Returns the rounded sum of two numbers, and what it lacks. The first is zero or
    /// has the greater magnitude.
    fn sum(&mut self, a: Val, b: Val) -> (Val, Val) {
        let sum = self.op(Op::FAdd, a, b);
        let part = self.op(Op::FSub, sum, a);

        (sum, self.op(Op::FSub, b, part))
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
    /// Of `q` only the lower two bits count.
    fn quadrant(&mut self, x: Val) -> (Val, Val) {
        let (r, q) = self.near_quadrant(x);

        if self.flags.has(Flags::AFN) {
            return (r, q);
        }

        // Great angles are rare, but their reduction takes thrice as long as the whole
        // function. So a vector only computes it if it has one, which costs about 15 %.
        let edge = self.real(NEAR);
        let size = self.b.unary(Op::FAbs, x);
        let far = self.op(Op::FLt, edge, size);

        let any = if self.ty.is_scalar() {
            far
        } else {
            let rank = self.b.func().shape(self.ty).dims().len();
            self.b.reduce(Op::Or, far, (1 << rank) - 1)
        };

        let (ty, flags) = (self.ty, self.flags);

        let out = self.b.branch(
            any,
            |b| {
                let (r_far, q_far) = Math { b, ty, flags }.far_quadrant(x);

                vec![b.select(far, r_far, r), b.select(far, q_far, q)]
            },
            |_| vec![r, q],
        );

        (out[0], out[1])
    }

    /// Splits an angle of more than 2, by the method of Payne and Hanek.
    ///
    /// The angle is an integer of 32 bits times a power of two. The product of that
    /// power with `2 / pi` is a shift of its binary digits. Those that give multiples of
    /// four turns are dropped, and of the others 96 are enough for all angles.
    fn far_quadrant(&mut self, x: Val) -> (Val, Val) {
        let bits = self.bits_of(x);

        // The upper bits of the exponent pick four words of digits.
        let mut words = TWO_OVER_PI.map(|w| self.int(w)).to_vec();

        for (bit, step) in [(29, 2), (28, 1)] {
            let (mask, zero) = (self.int(1 << bit), self.int(0));
            let set = self.op(Op::And, bits, mask);
            let set = self.op(Op::Ne, set, zero);

            words = (words.iter().zip(&words[step..]))
                .map(|(&stay, &skip)| self.b.select(set, skip, stay))
                .collect();
        }

        // The lower ones, which are left of the mantissa, shift them.
        let shift = self.int(MANTISSA_BITS);
        let shift = self.op(Op::LShr, bits, shift);
        let digits: Vec<Val> = (words.windows(2))
            .map(|w| self.b.elem(Op::Fshl, &[w[0], w[1], shift], Flags::NONE))
            .collect();

        let (eight, top) = (self.int(8), self.int(1 << 31));
        let m = self.op(Op::Shl, bits, eight);
        let m = self.op(Op::Or, m, top);

        // The upper 64 bits of the product, without those that overflow.
        let carry = self.op(Op::MulHiU, m, digits[2]);
        let lo = self.op(Op::Mul, m, digits[1]);
        let lo = self.op(Op::Add, lo, carry);
        let carry = self.op(Op::Ult, lo, carry);
        let carry = self.b.cast(Op::Zext, carry, Scalar::I32);

        let hi = self.op(Op::Mul, m, digits[0]);
        let upper = self.op(Op::MulHiU, m, digits[1]);
        let hi = self.op(Op::Add, hi, upper);
        let hi = self.op(Op::Add, hi, carry);

        // The upper two bits count quadrants. The rest is a fraction, which is split at
        // the nearest multiple of 2^-24 to be converted without error.
        let half = self.int((1 << 29) + 32);
        let thirty = self.int(30);
        let q = self.op(Op::Add, hi, half);
        let q = self.op(Op::LShr, q, thirty);

        let (round, mask, two) = (self.int(32), self.int(-64), self.int(2));
        let first = self.op(Op::Add, hi, round);
        let first = self.op(Op::And, first, mask);
        let first = self.op(Op::Shl, first, two);
        let first = self.b.cast(Op::SToF, first, Scalar::F32);

        let by = self.int(26);
        let second = self.b.elem(Op::Fshl, &[hi, lo, by], Flags::NONE);
        let second = self.b.cast(Op::SToF, second, Scalar::F32);

        // Back to an angle. The first part of the factor has the digits of a number of
        // single precision.
        let unit = 2f64.powi(-32);
        let upper = f64::from(FRAC_PI_2 as f32);
        let [k, k_lo, k_second] = [
            upper * unit,
            (FRAC_PI_2 - upper) * unit,
            FRAC_PI_2 * unit * 2f64.powi(-24),
        ]
        .map(|v| self.real(v));

        let r = self.op(Op::FMul, first, k_lo);
        let r = self.fma(second, k_second, r);
        let r = self.fma(first, k, r);

        // Negative angles turn the other way.
        let last = self.int(31);
        let minus = self.op(Op::AShr, bits, last);
        let q = self.op(Op::Xor, q, minus);
        let q = self.op(Op::Sub, q, minus);

        let sign = self.op(Op::And, bits, top);
        let r = self.bits_of(r);
        let r = self.op(Op::Xor, r, sign);
        let r = self.real_of(r);

        if self.flags.has(Flags::NNAN) || self.flags.has(Flags::NINF) {
            return (r, q);
        }

        // Zero for a number, and NaN for infinity.
        let none = self.op(Op::FSub, x, x);

        (self.op(Op::FAdd, r, none), q)
    }

    /// Splits an angle of up to [`NEAR`].
    fn near_quadrant(&mut self, x: Val) -> (Val, Val) {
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

    /// Returns `x^y = 2^(y * log2(x))`.
    ///
    /// The exponent of the result has up to 8 digits before the point, so a logarithm of
    /// single precision leaves few behind it.
    fn pow(&mut self, x: Val, y: Val, native: bool) -> Val {
        let size = self.b.unary(Op::FAbs, x);

        let (log, out) = if !self.flags.has(Flags::AFN) {
            let (hi, lo) = self.log2_pair(size);
            let hi = self.poles(size, hi);

            let p = self.op(Op::FMul, y, hi);
            let more = self.product_rest(y, hi, p);
            let more = self.fma(y, lo, more);

            (hi, self.exp2(p, Some(more)))
        } else if native {
            let log = self.b.elem(Op::Log2, &[size], self.flags);
            let log = self.poles(size, log);

            let p = self.op(Op::FMul, y, log);
            let out = self.b.elem(Op::Exp2, &[p], self.flags);

            (log, self.keep_nan(p, out))
        } else {
            let log = self.log2_inner(size);
            let log = self.poles(size, log);
            let p = self.op(Op::FMul, y, log);

            (log, self.exp2(p, None))
        };

        // Any number to the power of 0 is 1, and so is 1 to the power of any number.
        // Even infinity and NaN count as such.
        let (zero, one) = (self.real(0.0), self.real(1.0));
        let mut is_one = self.op(Op::FEq, y, zero);

        if !self.flags.has(Flags::NNAN | Flags::NINF) {
            let flat = self.op(Op::FEq, log, zero);
            is_one = self.op(Op::Or, is_one, flat);
        }

        let out = self.b.select(is_one, one, out);

        self.pow_sign(x, y, size, out)
    }

    /// Corrects the power of the magnitude `size` of `x` for a negative `x`.
    fn pow_sign(&mut self, x: Val, y: Val, size: Val, out: Val) -> Val {
        // Odd numbers keep the sign, even that of zero. Half of them is no integer.
        let whole = self.b.unary(Op::Round, y);
        let whole = self.op(Op::FEq, whole, y);

        let half = self.real(0.5);
        let half = self.op(Op::FMul, y, half);
        let odd = self.b.unary(Op::Round, half);
        let odd = self.op(Op::FNe, odd, half);
        let odd = self.op(Op::And, odd, whole);

        let signed = self.op(Op::CopySign, out, x);
        let out = self.b.select(odd, signed, out);

        if self.flags.has(Flags::NNAN) {
            return out;
        }

        // Negative numbers have no powers between the integers. Infinity is large
        // enough to have them.
        let nan = self.real(f64::NAN);
        let real = self.b.select(whole, out, nan);

        let (zero, most) = (self.real(0.0), self.real(f64::INFINITY));
        let below = self.op(Op::FLt, x, zero);
        let finite = self.op(Op::FLt, size, most);
        let below = self.op(Op::And, below, finite);

        self.b.select(below, real, out)
    }
}
