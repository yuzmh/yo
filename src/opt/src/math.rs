//! Functions of single precision from basic operations.
//!
//! The reductions and minimax polynomials are those of the Cephes library by
//! Stephen L. Moshier, evaluated with fused operations. Backends turn them into
//! vector code, where a call into the C library would work on one element.
//! `yo` tests the error for every number of single precision.

use yo_yl::{Builder, Flags, Inst, Op, Scalar, Ty, Val};

/// The builder, and the type of the numbers.
pub(crate) struct Math<'b> {
    pub b: &'b mut Builder,
    pub ty: Ty,
    /// The flags of the function that is expanded.
    pub flags: Flags,
}

impl Math<'_> {
    fn real(&mut self, v: f64) -> Val {
        self.b.real(self.ty, v)
    }

    fn int(&mut self, v: i64) -> Val {
        let ty = self.ty.with(Scalar::I32);
        self.b.int(ty, v)
    }

    fn op(&mut self, op: Op, a: Val, b: Val) -> Val {
        self.b.binary(op, a, b)
    }

    fn fma(&mut self, a: Val, b: Val, c: Val) -> Val {
        self.b.elem(Op::Fma, &[a, b, c], Flags::NONE)
    }

    fn cast(&mut self, op: Op, v: Val, to: Scalar) -> Val {
        self.b.cast(op, v, to)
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
            let bias = self.int(127);
            let shift = self.int(23);
            let e = self.op(Op::Add, e, bias);
            let bits = self.op(Op::Shl, e, shift);
            let power = self.cast(Op::Bitcast, bits, Scalar::F32);
            out = self.op(Op::FMul, out, power);
        }

        out
    }

    /// Returns the nearest integer as a number of both kinds.
    fn nearest(&mut self, x: Val) -> (Val, Val) {
        let n = self.b.unary(Op::Round, x);

        (n, self.cast(Op::FToS, n, Scalar::I32))
    }

    fn clamp(&mut self, x: Val, lo: f64, hi: f64) -> Val {
        let (lo, hi) = (self.real(lo), self.real(hi));
        let x = self.op(Op::FMin, x, hi);

        self.op(Op::FMax, x, lo)
    }

    pub fn exp(&mut self, x: Val) -> Val {
        // Beyond these the result is 0 or infinite anyway.
        let y = self.clamp(x, -104.0, 89.0);
        let k = self.real(std::f64::consts::LOG2_E);
        let t = self.op(Op::FMul, y, k);
        let (n, e) = self.nearest(t);
        let (hi, lo) = (self.real(-0.693_359_375), self.real(2.121_944_4e-4));
        let r = self.fma(n, hi, y);
        let r = self.fma(n, lo, r);
        let p = self.poly(
            r,
            &[
                1.987_569_15e-4,
                1.398_199_950_7e-3,
                8.333_451_907_3e-3,
                4.166_579_589_4e-2,
                1.666_666_545_9e-1,
                5.000_000_120_1e-1,
                1.0,
                1.0,
            ],
        );
        let out = self.scale(p, e);

        self.keep_nan(x, out)
    }

    pub fn exp2(&mut self, x: Val) -> Val {
        let y = self.clamp(x, -151.0, 129.0);
        let (n, e) = self.nearest(y);
        let r = self.op(Op::FSub, y, n);
        let p = self.poly(
            r,
            &[
                1.535_336_188_319_5e-4,
                1.339_887_440_266_574e-3,
                9.618_437_357_674_64e-3,
                5.550_332_471_162_809e-2,
                2.402_264_791_363_012e-1,
                6.931_472_028_550_421e-1,
                1.0,
            ],
        );
        let out = self.scale(p, e);

        self.keep_nan(x, out)
    }

    /// Splits a positive number into `m - 1` and an exponent, where `m` lies between
    /// the square roots of 1/2 and 2. Returns also the tail of the logarithm of `m`.
    fn split(&mut self, x: Val) -> (Val, Val, Val, Val) {
        // Numbers below the normal range are scaled into it.
        let least = self.real(f64::from(f32::MIN_POSITIVE));
        let small = self.op(Op::FLt, x, least);
        let up = self.real(8_388_608.0);
        let scaled = self.op(Op::FMul, x, up);
        let y = self.b.select(small, scaled, x);

        let bits = self.cast(Op::Bitcast, y, Scalar::I32);
        let root = self.int(0x3F35_04F3);
        let t = self.op(Op::Sub, bits, root);
        let shift = self.int(23);
        let e = self.op(Op::AShr, t, shift);
        let mask = self.int(0x7F_FFFF);
        let m = self.op(Op::And, t, mask);
        let m = self.op(Op::Add, m, root);
        let m = self.cast(Op::Bitcast, m, Scalar::F32);
        let (zero, down) = (self.int(0), self.int(-23));
        let fix = self.b.select(small, down, zero);
        let e = self.op(Op::Add, e, fix);
        let e = self.cast(Op::SToF, e, Scalar::F32);

        let one = self.real(1.0);
        let f = self.op(Op::FSub, m, one);
        let z = self.op(Op::FMul, f, f);
        let p = self.poly(
            f,
            &[
                7.037_683_629_2e-2,
                -1.151_461_031e-1,
                1.167_699_874e-1,
                -1.242_014_084_6e-1,
                1.424_932_278_7e-1,
                -1.666_805_766_5e-1,
                2.000_071_476_5e-1,
                -2.499_999_399_3e-1,
                3.333_333_117_4e-1,
            ],
        );
        let p = self.op(Op::FMul, p, f);
        let tail = self.op(Op::FMul, p, z);

        (f, e, z, tail)
    }

    /// Corrects the logarithm of zero, infinity, NaN and negative numbers.
    fn log_limits(&mut self, x: Val, out: Val) -> Val {
        let zero = self.real(0.0);
        let least = self.real(f64::NEG_INFINITY);
        let most = self.real(f64::INFINITY);
        let nan = self.real(f64::NAN);
        let ok = self.op(Op::FLt, x, most);
        // Infinity stays, and so does NaN.
        let out = self.b.select(ok, out, x);
        let below = self.op(Op::FLt, x, zero);
        let out = self.b.select(below, nan, out);
        let none = self.op(Op::FEq, x, zero);

        self.b.select(none, least, out)
    }

    pub fn log(&mut self, x: Val) -> Val {
        let (f, e, z, tail) = self.split(x);
        let lo = self.real(-2.121_944_4e-4);
        let y = self.fma(e, lo, tail);
        let half = self.real(-0.5);
        let y = self.fma(half, z, y);
        let r = self.op(Op::FAdd, f, y);
        let hi = self.real(0.693_359_375);
        let out = self.fma(e, hi, r);

        self.log_limits(x, out)
    }

    pub fn log2(&mut self, x: Val) -> Val {
        let (f, e, z, tail) = self.split(x);
        let half = self.real(-0.5);
        let y = self.fma(half, z, tail);
        // The factor is 1 plus this, so that the leading terms stay exact.
        let k = self.real(0.442_695_040_888_963_4);
        let t = self.op(Op::FMul, y, k);
        let t = self.fma(f, k, t);
        let t = self.op(Op::FAdd, t, y);
        let t = self.op(Op::FAdd, t, f);
        let out = self.op(Op::FAdd, t, e);

        self.log_limits(x, out)
    }

    /// Returns the sine, or the cosine.
    pub fn sin_cos(&mut self, x: Val, cos: bool) -> Val {
        let k = self.real(std::f64::consts::FRAC_2_PI);
        let t = self.op(Op::FMul, x, k);
        let (n, q) = self.nearest(t);
        let mut r = x;
        for part in [
            -1.570_796_251_296_997,
            -7.549_789_415_861_596e-8,
            -5.390_302_529_957_765e-15,
        ] {
            let part = self.real(part);
            r = self.fma(n, part, r);
        }
        let z = self.op(Op::FMul, r, r);
        let s = self.poly(
            z,
            &[-1.951_529_589_1e-4, 8.332_160_873_6e-3, -1.666_665_461_1e-1],
        );
        let s = self.op(Op::FMul, s, z);
        let s = self.fma(s, r, r);
        let c = self.poly(
            z,
            &[
                2.443_315_711_809_948e-5,
                -1.388_731_625_493_765e-3,
                4.166_664_568_298_827e-2,
                -0.5,
                1.0,
            ],
        );

        // The quadrant selects the function and the sign.
        let one = self.int(1);
        let q = if cos { self.op(Op::Add, q, one) } else { q };
        let odd = self.op(Op::And, q, one);
        let zero = self.int(0);
        let odd = self.op(Op::Ne, odd, zero);
        let out = self.b.select(odd, c, s);
        let two = self.int(2);
        let sign = self.op(Op::And, q, two);
        let thirty = self.int(30);
        let sign = self.op(Op::Shl, sign, thirty);
        let bits = self.cast(Op::Bitcast, out, Scalar::I32);
        let bits = self.op(Op::Xor, bits, sign);

        self.cast(Op::Bitcast, bits, Scalar::F32)
    }

    pub fn tanh(&mut self, x: Val) -> Val {
        let a = self.b.unary(Op::FAbs, x);
        let z = self.op(Op::FMul, x, x);
        let p = self.poly(
            z,
            &[
                -5.704_988_727_45e-3,
                2.063_908_879_54e-2,
                -5.373_971_555_31e-2,
                1.333_144_220_36e-1,
                -3.333_328_194_22e-1,
            ],
        );
        let p = self.op(Op::FMul, p, z);
        let small = self.fma(p, x, x);

        let two = self.op(Op::FAdd, a, a);
        let e = self.exp(two);
        let one = self.real(1.0);
        let e = self.op(Op::FAdd, e, one);
        let minus = self.real(-2.0);
        let t = self.op(Op::FDiv, minus, e);
        let t = self.op(Op::FAdd, t, one);
        let large = self.op(Op::CopySign, t, x);
        let edge = self.real(0.625);
        let is_small = self.op(Op::FLt, a, edge);

        self.b.select(is_small, small, large)
    }

    /// Returns a power with a relative error that grows with the exponent.
    pub fn pow(&mut self, x: Val, y: Val) -> Val {
        let l = self.log2(x);
        let p = self.op(Op::FMul, y, l);

        self.exp2(p)
    }
}

/// Returns the expansion of a function of single precision, or `None` if a basic
/// operation is enough.
pub(crate) fn expand(b: &mut Builder, inst: &Inst, args: &[Val]) -> Option<Val> {
    let mut m = Math {
        ty: b.ty(args[0]),
        flags: inst.flags,
        b,
    };
    if m.ty.elem() != Scalar::F32 {
        return None;
    }

    Some(match inst.op {
        Op::Exp => m.exp(args[0]),
        Op::Exp2 => m.exp2(args[0]),
        Op::Log => m.log(args[0]),
        Op::Log2 => m.log2(args[0]),
        Op::Sin => m.sin_cos(args[0], false),
        Op::Cos => m.sin_cos(args[0], true),
        Op::Tanh => m.tanh(args[0]),
        Op::Pow if inst.flags.has(Flags::AFN) => m.pow(args[0], args[1]),
        _ => return None,
    })
}
