//! Functions of floating-point numbers, made of operations.
//!
//! There is no operation for them: each function appends operations that every device
//! has, so that all backends give the same bits, and none calls a library for single
//! lanes. All are straight code, without branches or tables, since vectors take every
//! path anyway.
//!
//! Each reduces its argument to a small interval and evaluates a polynomial there. The
//! polynomials are minimax approximations of the function relative to its size, whose
//! coefficients were rounded one after another, from the lowest power up. Half precision
//! and bfloat16 compute in single precision.
//!
//! `tests/math.rs` measures the errors in units of the last place (ulp). Zeros,
//! infinities and NaNs give what the C standard says. The expansions rely on the exact
//! rounding of each operation. So the flags of the caller do not go to these; they only
//! tell which special numbers need no care.

use std::f64::consts::{FRAC_1_SQRT_2, LOG2_E, PI, SQRT_2};

use crate::{Builder, Flags, Op, Scalar, Ty, Val};

// Coefficients of polynomials, lowest power first, for single and double precision.

/// `(atan(t) / t - 1) / t^2` in `t^2`, for `t` up to 1.
const ATAN: Coefs = Coefs {
    single: &[
        -0.333333283662796,
        0.1999971568584442,
        -0.14280343055725098,
        0.11061233282089233,
        -0.08821462094783783,
        0.06763648986816406,
        -0.04498325660824776,
        0.02277761697769165,
        -0.007425363175570965,
        0.0011345221428200603,
    ],
    double: &[
        -0.3333333333333307,
        0.19999999999951748,
        -0.14285714282584783,
        0.11111111007146977,
        -0.09090907002802563,
        0.07692279814766025,
        -0.066664037029459,
        0.058805249071235986,
        -0.05253502442735092,
        0.04722257732864341,
        -0.042189861605110984,
        0.03663752819215329,
        -0.029896223438048066,
        0.02197466110320873,
        -0.013890217433419802,
        0.00718866560907605,
        -0.0028806231045493975,
        0.0008297137427851143,
        -0.00015179290401551272,
        1.318626085607883e-05,
    ],
};

/// `(asin(s) / s - 1) / s^2` in `s^2`, for `s` up to 1/2.
const ASIN: Coefs = Coefs {
    single: &[
        0.16666659712791443,
        0.07500521838665009,
        0.0445137545466423,
        0.031832437962293625,
        0.01435217633843422,
        0.037629034370183945,
    ],
    double: &[
        0.1666666666666676,
        0.07499999999970866,
        0.0446428571745613,
        0.030381942709826536,
        0.02237221493756325,
        0.01735161281467307,
        0.013980811853844905,
        0.011398977417088962,
        0.010779914753330067,
        0.0037075989284546876,
        0.021704730409959735,
        -0.020995435974654208,
        0.03262647427838836,
    ],
};

/// `(e^r - 1 - r) / r^2`, for `r` up to half of the logarithm of 2.
const EXPM1: Coefs = Coefs {
    single: &[
        0.5,
        0.16666635870933533,
        0.041666511446237564,
        0.008341507986187935,
        0.0013930543791502714,
        0.00015047899796627462,
    ],
    double: &[
        0.5,
        0.16666666666666674,
        0.04166666666666645,
        0.008333333333324519,
        0.0013888888888993907,
        0.000198412698778632,
        2.480158716378338e-05,
        2.7557252593954343e-06,
        2.7557348131309424e-07,
        2.5106248543884282e-08,
        2.091226617295085e-09,
    ],
};

/// `(2 * atanh(s) / s - 2) / s^2` in `s^2`, for `s` up to 0.1716.
const LOG1P: Coefs = Coefs {
    single: &[
        0.6666666269302368,
        0.40000972151756287,
        0.2849879562854767,
        0.24278685450553894,
    ],
    double: &[
        0.6666666666666735,
        0.3999999999940938,
        0.28571428743676985,
        0.2222219843020705,
        0.18183572279676619,
        0.15313834356398784,
        0.14798234366079394,
    ],
};

/// `erf(x) / x - 1` in `x^2`, for `x` up to 0.927.
const ERF: Coefs = Coefs {
    single: &[
        0.12837916612625122,
        -0.3761262893676758,
        0.11283622682094574,
        -0.02685532718896866,
        0.005190501920878887,
        -0.0008009308949112892,
        7.59847171138972e-05,
        1.4755675010746927e-06,
    ],
    double: &[
        0.1283791670955126,
        -0.3761263890318416,
        0.11283791670977224,
        -0.02686617064985013,
        0.005223977677615888,
        -0.0008548330432359559,
        0.00012055474341474132,
        -1.4929512186074476e-05,
        1.653252257142369e-06,
        -1.7213589924688629e-07,
        2.1272107120251505e-08,
        -4.048513071820751e-09,
        6.206258749555719e-10,
    ],
};

/// `log(1 - erf(x))`, for `x` from 0.92 to [`Math::far`].
const ERFC: Coefs = Coefs {
    single: &[
        0.0001758802100084722,
        -1.1295208930969238,
        -0.6333343982696533,
        -0.10829439014196396,
        0.02512904815375805,
        -0.004174870904535055,
        0.0004352836695034057,
        -2.1169464162085205e-05,
    ],
    double: &[
        -9.931764851576902e-10,
        -1.1283791926576014,
        -0.6366193966890956,
        -0.10277482924414671,
        0.019136432541570724,
        0.0001893353799001457,
        -0.001659581205757479,
        0.0005380364889965353,
        3.263119702967468e-05,
        -0.00011711326474162675,
        6.780333731908402e-05,
        -2.545967878729657e-05,
        7.151437578828391e-06,
        -1.5607793064989222e-06,
        2.6585851941143323e-07,
        -3.4838221934594824e-08,
        3.399793724694734e-09,
        -2.3291511577150005e-10,
        9.995990136667503e-12,
        -2.0214845708689768e-13,
    ],
};

/// `(sin(pi * r) / r - pi) / r^2` in `r^2`, for `r` up to 1/4.
const SINPI: Coefs = Coefs {
    single: &[
        -5.167712688446045,
        2.550154685974121,
        -0.5989812612533569,
        0.07915864884853363,
    ],
    double: &[
        -5.16771278004997,
        2.550164039877414,
        -0.5992645293276693,
        0.08214588692666762,
        -0.007370438142828798,
        0.0004663796648907742,
        -2.2162813260045596e-05,
    ],
};

/// `(cos(pi * r) - 1) / r^2` in `r^2`, for `r` up to 1/4.
const COSPI: Coefs = Coefs {
    single: &[
        -4.934802055358887,
        4.058696746826172,
        -1.3347581624984741,
        0.22898849844932556,
    ],
    double: &[
        -4.934802200544679,
        4.058712126416667,
        -1.3352627688435876,
        0.23533062979452438,
        -0.025806876131160852,
        0.0019293532775525517,
        -0.00010304813763701,
    ],
};

/// `((1 - e)^(-1/3) - 1) / e`, for `e` up to 0.104.
const CBRT: Coefs = Coefs {
    single: &[0.3333271827181756, 0.22352252785222876, 0.17477016372230875],
    double: &[
        0.3333333469420097,
        0.2222222594046262,
        0.1728292201787916,
        0.14401637105515472,
        0.12674139080249083,
        0.11317580806097885,
    ],
};

/// The coefficients of one polynomial.
struct Coefs {
    single: &'static [f64],
    double: &'static [f64],
}

macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident($($arg:ident),*);)*) => {
        $(
            $(#[$doc])*
            pub fn $name(b: &mut Builder, $($arg: Val,)* flags: Flags) -> Val {
                Math::run(b, [$($arg),*], flags, |m, [$($arg),*]| m.$name($($arg),*))
            }
        )*
    };
}

functions! {
    /// The inverse tangent.
    atan(x);
    /// The angle of the point `x, y`, from -pi to pi.
    atan2(y, x);
    /// The inverse sine.
    asin(x);
    /// The inverse cosine.
    acos(x);
    /// The tangent.
    tan(x);
    /// The sine of `pi * x`, which needs no reduction by an inexact period.
    sinpi(x);
    /// The cosine of `pi * x`.
    cospi(x);
    /// The hyperbolic sine.
    sinh(x);
    /// The hyperbolic cosine.
    cosh(x);
    /// `e^x - 1`, exact for small `x`.
    expm1(x);
    /// `log(1 + x)`, exact for small `x`.
    log1p(x);
    /// The error function.
    erf(x);
    /// The cube root.
    cbrt(x);
    /// The length of `x, y`, without overflow in between.
    hypot(x, y);
    /// `1 / sqrt(x)`. With [`Flags::FAST`] a CPU starts from an estimate, which is right
    /// for positive and normal numbers only.
    rsqrt(x);
    /// `1 / (1 + e^-x)`.
    sigmoid(x);
    /// `log(1 + e^x)`.
    softplus(x);
    /// `x` times the probability that a normal random number is less than `x`.
    gelu(x);
}

/// Appends operations on numbers of one type.
struct Math<'b> {
    b: &'b mut Builder,

    /// Single or double precision, with any lanes or shape.
    ty: Ty,

    /// The flags of the function.
    flags: Flags,
}

/// A number `2^n * (1 + q)`.
struct Power {
    /// The digits, less one.
    q: Val,

    /// An integer whose lower bits are `n`.
    n: Val,
}

/// The parts of a normal distribution.
struct Normal {
    /// Whether the magnitude is so large that `tail` holds.
    far: Val,

    /// The error function, unless `far`.
    near: Val,

    /// One less the error function of the magnitude, if `far`.
    tail: Val,
}

/// The format.
impl Math<'_> {
    /// Calls `f` with operands that have a type it can compute with.
    fn run<const N: usize>(
        b: &mut Builder,
        args: [Val; N],
        flags: Flags,
        f: impl FnOnce(&mut Math<'_>, [Val; N]) -> Val,
    ) -> Val {
        let elem = b.ty(args[0]).elem();
        assert!(elem.is_float(), "{elem} is not a floating-point type");

        let wide = if elem.bits() == 16 { Scalar::F32 } else { elem };
        let args = args.map(|v| b.cast(Op::FCast, v, wide));
        let ty = b.ty(args[0]);
        let out = f(&mut Math { b, ty, flags }, args);

        b.cast(Op::FCast, out, elem)
    }

    fn is_double(&self) -> bool {
        self.ty.elem() == Scalar::F64
    }

    /// Returns the first for single, the second for double precision.
    fn pick<T>(&self, single: T, double: T) -> T {
        if self.is_double() { double } else { single }
    }

    /// Returns the type of integers with the bits of a number.
    fn ints(&self) -> Ty {
        self.ty.with(self.pick(Scalar::I32, Scalar::I64))
    }

    /// Returns the number of bits of the mantissa.
    fn digits(&self) -> i64 {
        self.pick(23, 52)
    }

    /// Returns the exponent bits of 1.
    fn bias(&self) -> i64 {
        self.pick(127, 1023)
    }

    /// Returns the magnitude from which on the error function is one.
    fn far(&self) -> f64 {
        self.pick(3.95, 5.95)
    }

    /// Returns the rounded number, and what it lacks.
    fn split(&self, v: f64, rest: f64) -> (f64, f64) {
        if self.is_double() {
            return (v, rest);
        }

        let near = f64::from(v as f32);

        (near, v - near)
    }
}

/// Operations.
impl Math<'_> {
    fn real(&mut self, v: f64) -> Val {
        self.b.real(self.ty, v)
    }

    fn int(&mut self, v: i64) -> Val {
        self.b.int(self.ints(), v)
    }

    fn op(&mut self, op: Op, a: Val, b: Val) -> Val {
        self.b.binary(op, a, b)
    }

    /// Appends an operation whose second operand is a constant.
    fn with(&mut self, op: Op, a: Val, b: f64) -> Val {
        let b = self.real(b);

        self.op(op, a, b)
    }

    /// Appends an operation on integers whose second operand is a constant.
    fn with_int(&mut self, op: Op, a: Val, b: i64) -> Val {
        let b = self.int(b);

        self.op(op, a, b)
    }

    fn fma(&mut self, a: Val, b: Val, c: Val) -> Val {
        self.b.elem(Op::Fma, &[a, b, c], Flags::NONE)
    }

    fn abs(&mut self, x: Val) -> Val {
        self.b.unary(Op::FAbs, x)
    }

    /// Returns the bits of a number as an integer.
    fn bits(&mut self, x: Val) -> Val {
        let to = self.ints().elem();

        self.b.cast(Op::Bitcast, x, to)
    }

    /// Returns the number with the given bits.
    fn from_bits(&mut self, x: Val) -> Val {
        let to = self.ty.elem();

        self.b.cast(Op::Bitcast, x, to)
    }

    /// Gives a magnitude the sign of `x`. This is also how a zero keeps its sign.
    fn signed(&mut self, size: Val, x: Val) -> Val {
        self.op(Op::CopySign, size, x)
    }

    /// Returns the lesser of a number and a limit, and a NaN as it is.
    fn at_most(&mut self, x: Val, limit: f64) -> Val {
        let limit = self.real(limit);
        let over = self.op(Op::FLt, limit, x);

        self.b.select(over, limit, x)
    }

    /// Evaluates a polynomial.
    ///
    /// Halves with the even and the odd powers do not wait for each other, which matters
    /// more than the product that this adds, unless there are only a few.
    fn poly(&mut self, x: Val, coefs: &Coefs) -> Val {
        let list = self.pick(coefs.single, coefs.double);
        let list = list.iter().map(|&c| self.real(c)).collect();

        self.poly_of(x, list)
    }

    fn poly_of(&mut self, x: Val, coefs: Vec<Val>) -> Val {
        if coefs.len() <= 4 {
            let mut rest = coefs.into_iter().rev();
            let first = rest.next().expect("a polynomial has terms");

            return rest.fold(first, |out, c| self.fma(out, x, c));
        }

        let square = self.op(Op::FMul, x, x);
        let [even, odd] = [0, 1].map(|k| coefs.iter().copied().skip(k).step_by(2).collect());
        let even = self.poly_of(square, even);
        let odd = self.poly_of(square, odd);

        self.fma(odd, x, even)
    }
}

/// Exponentials and logarithms.
impl Math<'_> {
    /// Splits `e^x`. The exponent has to be small enough for an integer in the mantissa.
    fn power(&mut self, x: Val) -> Power {
        // Added to this number, `n` lands in the lowest bits.
        let shift = 1.5 * 2f64.powi(self.digits() as i32);
        let (scale, shift) = (self.real(LOG2_E), self.real(shift));
        let t = self.fma(x, scale, shift);
        let n = self.op(Op::FSub, t, shift);

        // Two steps keep the digits that cancel.
        let (hi, lo) = self.split(std::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);
        let (hi, lo) = (self.real(-hi), self.real(-lo));
        let r = self.fma(n, hi, x);
        let r = self.fma(n, lo, r);

        let square = self.op(Op::FMul, r, r);
        let p = self.poly(r, &EXPM1);
        let q = self.fma(square, p, r);

        Power { q, n: self.bits(t) }
    }

    /// Returns `2^(n + more)`, which has to be a normal number.
    fn scale(&mut self, n: Val, more: i64) -> Val {
        let bias = self.bias() + more;
        let e = self.with_int(Op::Add, n, bias);
        let digits = self.digits();
        let bits = self.with_int(Op::Shl, e, digits);

        self.from_bits(bits)
    }

    fn expm1(&mut self, x: Val) -> Val {
        // Beyond these limits the result is infinite and -1.
        let (least, most) = self.pick((-20.0, 89.0), (-40.0, 710.0));
        let y = self.at_most(x, most);
        let floor = self.real(least);
        let under = self.op(Op::FLt, y, floor);
        let y = self.b.select(under, floor, y);

        // Half of the result, since the greatest power of two is out of range.
        let Power { q, n } = self.power(y);
        let t = self.scale(n, -1);
        let rest = self.with(Op::FSub, t, 0.5);
        let half = self.fma(t, q, rest);
        let out = self.op(Op::FAdd, half, half);

        self.signed(out, x)
    }

    /// Splits the exponential of the magnitude of `x`, and returns a quarter of its power
    /// of two too. Infinity becomes a number for which the result overflows.
    fn quarter(&mut self, x: Val) -> (Val, Val) {
        let most = self.pick(89.5, 710.49);
        let size = self.abs(x);
        let size = self.at_most(size, most);
        let Power { q, n } = self.power(size);

        (q, self.scale(n, -2))
    }

    /// Returns `(e + e / (e + 1)) / 2` with `e = expm1(|x|)`.
    fn sinh(&mut self, x: Val) -> Val {
        let (q, t) = self.quarter(x);
        let rest = self.with(Op::FSub, t, 0.25);
        let e = self.fma(t, q, rest);

        // None of these is infinite, unless the result is.
        let half = self.op(Op::FAdd, e, e);
        let above = self.with(Op::FMul, e, 0.5);
        let below = self.with(Op::FAdd, e, 0.25);
        let more = self.op(Op::FDiv, above, below);
        let out = self.op(Op::FAdd, half, more);

        self.signed(out, x)
    }

    /// Returns `e^|x| / 2 + e^-|x| / 2`.
    fn cosh(&mut self, x: Val) -> Val {
        let (q, t) = self.quarter(x);
        let e = self.fma(t, q, t);

        let half = self.op(Op::FAdd, e, e);
        let eighth = self.real(0.125);
        let more = self.op(Op::FDiv, eighth, e);

        self.op(Op::FAdd, half, more)
    }

    /// Returns `e^-size`, also where it is below the normal range.
    fn decay(&mut self, size: Val) -> Val {
        let most = self.pick(104.0, 746.0);
        let size = self.at_most(size, most);
        let minus = self.b.unary(Op::FNeg, size);

        let Power { q, n } = self.power(minus);
        let t = self.scale(n, 64);
        let out = self.fma(t, q, t);

        self.with(Op::FMul, out, 2f64.powi(-64))
    }

    /// Returns `log(1 + x) = k * log(2) + log(1 + f)`, where `1 + f` lies between the
    /// roots of 1/2 and 2.
    fn log1p(&mut self, x: Val) -> Val {
        // The power of two that scales the greatest numbers is out of range.
        let limit = self.pick(2f64.powi(100), 2f64.powi(1000));
        let limit = self.real(limit);
        let big = self.op(Op::FLt, limit, x);
        let less = self.with(Op::FMul, x, 2f64.powi(-60));
        let y = self.b.select(big, less, x);

        // The distance to the root has the exponent `k` in its upper bits.
        let digits = self.digits();
        let one = self.real(1.0);
        let u = self.op(Op::FAdd, y, one);
        let u = self.bits(u);
        let root = self.pick(0x3F35_04F3, 0x3FE6_A09E_667F_3BCD);
        let t = self.with_int(Op::Sub, u, root);
        let upper = self.with_int(Op::And, t, -1 << digits);

        // `f = x * 2^-k + (2^-k - 1)` is rounded once.
        let unit = self.int(self.bias() << digits);
        let s = self.op(Op::Sub, unit, upper);
        let s = self.from_bits(s);
        let less = self.op(Op::FSub, s, one);
        let f = self.fma(y, s, less);

        let k = self.exponent(upper);
        let (zero, sixty) = (self.real(0.0), self.real(60.0));
        let more = self.b.select(big, sixty, zero);
        let k = self.op(Op::FAdd, k, more);

        let out = self.log_sum(k, f);
        let out = self.signed(out, x);

        self.log_limits(x, out)
    }

    /// Converts an integer in the place of the exponent, from -128 up.
    fn exponent(&mut self, upper: Val) -> Val {
        // The lower bits of a number of this size are an integer.
        let digits = self.digits();
        let size = 2f64.powi(digits as i32);
        let up = self.bias() + 1;

        let e = self.with_int(Op::Add, upper, up << digits);
        let e = self.with_int(Op::LShr, e, digits);
        let e = self.with_int(Op::Or, e, (self.bias() + digits) << digits);
        let e = self.from_bits(e);

        self.with(Op::FSub, e, size + up as f64)
    }

    /// Returns `k * log(2) + log(1 + f)`.
    fn log_sum(&mut self, k: Val, f: Val) -> Val {
        // The upper part has few digits, so that its product with `k` is exact.
        let (hi, lo) = self.pick(
            (0.693_138_122_558_593_8, 9.058_000_614_459_161e-6),
            (0.693_147_180_369_123_8, 1.908_214_929_270_587_7e-10),
        );

        let two = self.real(2.0);
        let below = self.op(Op::FAdd, two, f);
        let s = self.op(Op::FDiv, f, below);
        let z = self.op(Op::FMul, s, s);
        let p = self.poly(z, &LOG1P);
        let p = self.op(Op::FMul, p, z);

        // The terms are added from the least to the greatest.
        let half = self.with(Op::FMul, f, 0.5);
        let half = self.op(Op::FMul, half, f);
        let sum = self.op(Op::FAdd, half, p);
        let lo = self.real(lo);
        let low = self.op(Op::FMul, k, lo);
        let low = self.fma(s, sum, low);
        let rest = self.op(Op::FSub, half, low);
        let rest = self.op(Op::FSub, f, rest);
        let hi = self.real(hi);

        self.fma(k, hi, rest)
    }

    /// Corrects the logarithm of `1 + x` for infinity, and for `x` up to -1.
    fn log_limits(&mut self, x: Val, out: Val) -> Val {
        let mut out = out;

        if !self.flags.has(Flags::NINF) {
            let [minus, least, most] =
                [-1.0, f64::NEG_INFINITY, f64::INFINITY].map(|v| self.real(v));
            let pole = self.op(Op::FEq, x, minus);
            out = self.b.select(pole, least, out);

            let end = self.op(Op::FEq, x, most);
            out = self.b.select(end, most, out);
        }

        if !self.flags.has(Flags::NNAN) {
            let (minus, nan) = (self.real(-1.0), self.real(f64::NAN));
            let below = self.op(Op::FLt, x, minus);
            out = self.b.select(below, nan, out);
        }

        out
    }
}

/// Angles.
impl Math<'_> {
    /// Returns the inverse tangent of a number from 0 to 1.
    fn arc(&mut self, t: Val) -> Val {
        let z = self.op(Op::FMul, t, t);
        let p = self.poly(z, &ATAN);
        let cube = self.op(Op::FMul, z, t);

        self.fma(cube, p, t)
    }

    fn atan(&mut self, x: Val) -> Val {
        let size = self.abs(x);
        let (zero, one) = (self.real(0.0), self.real(1.0));
        let steep = self.op(Op::FLt, one, size);
        let inverse = self.op(Op::FDiv, one, size);
        let t = self.b.select(steep, inverse, size);
        let arc = self.arc(t);

        // Of a steep angle this is the rest of a quarter turn.
        let minus = self.b.unary(Op::FNeg, arc);
        let arc = self.b.select(steep, minus, arc);
        let [hi, lo] = self.turn(0.5).map(|v| self.real(v));
        let hi = self.b.select(steep, hi, zero);
        let lo = self.b.select(steep, lo, zero);
        let arc = self.op(Op::FAdd, arc, lo);
        let out = self.op(Op::FAdd, hi, arc);

        self.signed(out, x)
    }

    /// Returns two parts of `k * pi`, where `k` is a power of two.
    fn turn(&self, k: f64) -> [f64; 2] {
        let (hi, lo) = self.split(PI, 1.224_646_799_147_353_2e-16);

        [hi * k, lo * k]
    }

    fn atan2(&mut self, y: Val, x: Val) -> Val {
        let (a, b) = (self.abs(x), self.abs(y));
        let (zero, one) = (self.real(0.0), self.real(1.0));

        // A NaN is in one of the two, whatever the comparison says.
        let steep = self.op(Op::FLt, a, b);
        let most = self.b.select(steep, b, a);
        let least = self.b.select(steep, a, b);
        let t = self.op(Op::FDiv, least, most);

        // Two zeros and two infinities have no quotient.
        let same = self.op(Op::FEq, least, most);
        let some = self.op(Op::FNe, most, zero);
        let flat = self.b.select(some, one, zero);
        let t = self.b.select(same, flat, t);
        let arc = self.arc(t);

        // Even a zero tells the side by its sign.
        let bits = self.bits(x);
        let left = self.with_int(Op::Slt, bits, 0);
        let back = self.op(Op::Xor, steep, left);
        let minus = self.b.unary(Op::FNeg, arc);
        let arc = self.b.select(back, minus, arc);

        // The angle is counted from the nearest axis.
        let [half, quarter] = [1.0, 0.5].map(|k| self.turn(k).map(|v| self.real(v)));
        let [hi, lo] = [0, 1].map(|k| {
            let flat = self.b.select(left, half[k], zero);
            self.b.select(steep, quarter[k], flat)
        });
        let arc = self.op(Op::FAdd, arc, lo);
        let out = self.op(Op::FAdd, hi, arc);

        self.signed(out, y)
    }

    /// Returns whether the magnitude is above 1/2, `s`, and what the inverse sine of `s`
    /// adds to it. For magnitudes above 1/2, `s` is the sine of half of the inverse cosine.
    fn half_angle(&mut self, x: Val) -> (Val, Val, Val) {
        let size = self.abs(x);
        let half = self.real(0.5);
        let one = self.real(1.0);
        let big = self.op(Op::FLt, half, size);

        let rest = self.op(Op::FSub, one, size);
        let rest = self.op(Op::FMul, rest, half);
        let square = self.op(Op::FMul, x, x);
        let z = self.b.select(big, rest, square);

        let root = self.b.unary(Op::Sqrt, rest);
        let s = self.b.select(big, root, size);
        let p = self.poly(z, &ASIN);
        let cube = self.op(Op::FMul, s, z);

        (big, s, self.op(Op::FMul, cube, p))
    }

    fn asin(&mut self, x: Val) -> Val {
        let (big, s, more) = self.half_angle(x);
        let small = self.op(Op::FAdd, s, more);

        let [hi, lo] = self.turn(0.5).map(|v| self.real(v));
        let twice = self.op(Op::FAdd, s, s);
        let more = self.op(Op::FAdd, more, more);
        let more = self.op(Op::FSub, more, lo);
        let twice = self.op(Op::FAdd, twice, more);
        let large = self.op(Op::FSub, hi, twice);
        let out = self.b.select(big, large, small);

        self.signed(out, x)
    }

    fn acos(&mut self, x: Val) -> Val {
        let (big, s, more) = self.half_angle(x);
        let zero = self.real(0.0);
        let left = self.op(Op::FLt, x, zero);

        // Twice the half angle from the end, or the angle from the middle.
        let [half, quarter] = [1.0, 0.5].map(|k| self.turn(k).map(|v| self.real(v)));
        let [hi, lo] = [0, 1].map(|k| {
            let end = self.b.select(left, half[k], zero);
            self.b.select(big, end, quarter[k])
        });

        let [s, more] = [s, more].map(|v| {
            let twice = self.op(Op::FAdd, v, v);
            self.b.select(big, twice, v)
        });

        // The angle grows with `s` on the right end and on the left of the middle.
        let grows = self.op(Op::Ne, big, left);
        let [s, more] = [s, more].map(|v| {
            let minus = self.b.unary(Op::FNeg, v);
            self.b.select(grows, v, minus)
        });

        // The sum of `hi` and `s` is rounded, and `rest` is what it lacks.
        let sum = self.op(Op::FAdd, hi, s);
        let part = self.op(Op::FSub, sum, hi);
        let rest = self.op(Op::FSub, s, part);
        let more = self.op(Op::FAdd, more, lo);
        let more = self.op(Op::FAdd, more, rest);

        self.op(Op::FAdd, sum, more)
    }

    fn tan(&mut self, x: Val) -> Val {
        let [sin, cos] = [Op::Sin, Op::Cos].map(|op| self.b.elem(op, &[x], self.flags));

        self.b.elem(Op::FDiv, &[sin, cos], self.flags)
    }

    /// Returns the sine of `pi * x`, or that of a quarter turn more.
    fn wave(&mut self, x: Val, ahead: i64) -> Val {
        // Whole turns are left out exactly.
        let half = self.with(Op::FMul, x, 0.5);
        let turns = self.b.unary(Op::Round, half);
        let minus = self.real(-2.0);
        let y = self.fma(turns, minus, x);

        // The quarter that is nearest lands in the lowest bits of this sum.
        let shift = 1.5 * 2f64.powi(self.digits() as i32);
        let (two, shift) = (self.real(2.0), self.real(shift));
        let t = self.fma(y, two, shift);
        let n = self.op(Op::FSub, t, shift);
        let by = self.real(-0.5);
        let r = self.fma(n, by, y);
        let z = self.op(Op::FMul, r, r);

        let (hi, lo) = self.split(PI, 1.224_646_799_147_353_2e-16);
        let (hi, lo) = (self.real(hi), self.real(lo));
        let p = self.poly(z, &SINPI);
        let p = self.fma(p, z, lo);
        let p = self.op(Op::FMul, p, r);
        let sin = self.fma(r, hi, p);

        let p = self.poly(z, &COSPI);
        let one = self.real(1.0);
        let cos = self.fma(p, z, one);

        // Odd quarters take the cosine, and the second bit is the sign.
        let quarter = self.bits(t);
        let quarter = self.with_int(Op::Add, quarter, ahead);
        let odd = self.with_int(Op::And, quarter, 1);
        let odd = self.with_int(Op::Ne, odd, 0);
        let out = self.b.select(odd, cos, sin);

        let sign = self.with_int(Op::And, quarter, 2);
        let up = i64::from(self.ty.elem().bits()) - 2;
        let sign = self.with_int(Op::Shl, sign, up);
        let bits = self.bits(out);
        let bits = self.op(Op::Xor, bits, sign);

        self.from_bits(bits)
    }

    fn sinpi(&mut self, x: Val) -> Val {
        let out = self.wave(x, 0);
        let zero = self.real(0.0);
        let none = self.op(Op::FEq, out, zero);

        // Every zero has the sign of the argument.
        let signed = self.signed(zero, x);

        self.b.select(none, signed, out)
    }

    fn cospi(&mut self, x: Val) -> Val {
        let out = self.wave(x, 1);

        // Every zero is positive.
        self.with(Op::FAdd, out, 0.0)
    }
}

/// Roots.
impl Math<'_> {
    fn rsqrt(&mut self, x: Val) -> Val {
        let one = self.real(1.0);
        let root = self.b.elem(Op::Sqrt, &[x], self.flags);

        self.b.elem(Op::FDiv, &[one, root], self.flags)
    }

    /// Finds `y`, close to one divided by the root, from the bits, and improves `x * y^2`.
    /// This needs no division.
    fn cbrt(&mut self, x: Val) -> Val {
        // Numbers below the normal range are scaled into it.
        let size = self.abs(x);
        let least = self.pick(f64::from(f32::MIN_POSITIVE), f64::MIN_POSITIVE);
        let least = self.real(least);
        let small = self.op(Op::FLt, size, least);
        let scaled = self.with(Op::FMul, size, 2f64.powi(54));
        let a = self.b.select(small, scaled, size);

        // A third of the bits is a third of the logarithm, to four digits.
        let bits = self.bits(a);
        let y = if self.is_double() {
            // The upper half is enough, and has a product of 64 bits.
            let upper = self.with_int(Op::LShr, bits, 32);
            let third = self.with_int(Op::Mul, upper, 0x5555_5556);
            let third = self.with_int(Op::LShr, third, 32);
            let first = self.int(0x553E_E800);
            let y = self.op(Op::Sub, first, third);

            self.with_int(Op::Shl, y, 32)
        } else {
            let third = self.with_int(Op::MulHiU, bits, 0x5555_5556);
            let first = self.int(0x54A1_F000);

            self.op(Op::Sub, first, third)
        };
        let y = self.from_bits(y);

        // The polynomial corrects it by the error of its cube.
        let one = self.real(1.0);
        let square = self.op(Op::FMul, y, y);
        let near = self.op(Op::FMul, a, y);
        let minus = self.b.unary(Op::FNeg, near);
        let e = self.fma(minus, square, one);
        let p = self.poly(e, &CBRT);
        let p = self.op(Op::FMul, p, e);
        let y = self.fma(y, p, y);

        // One step of Newton, whose residual is computed with twice the digits.
        let square = self.op(Op::FMul, y, y);
        let c = self.op(Op::FMul, a, square);
        let c2 = self.op(Op::FMul, c, c);
        let minus = self.b.unary(Op::FNeg, c2);
        let c2_lo = self.fma(c, c, minus);
        let rest = self.fma(minus, c, a);
        let lost = self.b.unary(Op::FNeg, c2_lo);
        let rest = self.fma(lost, c, rest);
        let slope = self.with(Op::FMul, square, 1.0 / 3.0);
        let out = self.fma(rest, slope, c);

        let down = self.with(Op::FMul, out, 2f64.powi(-18));
        let out = self.b.select(small, down, out);
        let out = self.signed(out, x);

        // Zero, infinity and NaN are their own roots.
        let (zero, most) = (self.real(0.0), self.real(f64::INFINITY));
        let above = self.op(Op::FLt, zero, size);
        let below = self.op(Op::FLt, size, most);
        let usual = self.op(Op::And, above, below);

        self.b.select(usual, out, x)
    }

    fn hypot(&mut self, x: Val, y: Val) -> Val {
        let (a, b) = (self.abs(x), self.abs(y));
        let steep = self.op(Op::FLt, a, b);
        let most = self.b.select(steep, b, a);
        let least = self.b.select(steep, a, b);

        // Powers of two keep the squares within the range.
        let ([high, down], [low, up]) =
            self.pick(([60, -66], [-40, 88]), ([500, -600], [-400, 600]));
        let [high, low] = [high, low].map(|e| self.real(2f64.powi(e)));
        let big = self.op(Op::FLt, high, most);
        let small = self.op(Op::FLt, most, low);
        let one = self.real(1.0);

        let [scale, back] = [1, -1].map(|sign| {
            let [down, up] = [down, up].map(|e| self.real(2f64.powi(e * sign)));
            let some = self.b.select(small, up, one);
            self.b.select(big, down, some)
        });

        let [most, least] = [most, least].map(|v| self.op(Op::FMul, v, scale));
        let square = self.op(Op::FMul, least, least);
        let sum = self.fma(most, most, square);
        let root = self.b.unary(Op::Sqrt, sum);
        let out = self.op(Op::FMul, root, back);

        if self.flags.has(Flags::NNAN) || self.flags.has(Flags::NINF) {
            return out;
        }

        // An infinity is longer than anything, even a NaN.
        let end = self.real(f64::INFINITY);
        let [a, b] = [a, b].map(|v| self.op(Op::FEq, v, end));
        let any = self.op(Op::Or, a, b);

        self.b.select(any, end, out)
    }
}

/// Probabilities, and what neural networks make of them.
impl Math<'_> {
    fn normal(&mut self, x: Val) -> Normal {
        let size = self.abs(x);
        let z = self.op(Op::FMul, x, x);
        let p = self.poly(z, &ERF);
        let near = self.fma(p, x, x);

        let edge = self.real(0.925);
        let far = self.op(Op::FLt, edge, size);
        let most = self.far();
        let size = self.at_most(size, most);
        let p = self.poly(size, &ERFC);
        let Power { q, n } = self.power(p);
        let t = self.scale(n, 0);
        let tail = self.fma(t, q, t);

        Normal { far, near, tail }
    }

    fn erf(&mut self, x: Val) -> Val {
        let Normal { far, near, tail } = self.normal(x);
        let one = self.real(1.0);
        let large = self.op(Op::FSub, one, tail);
        let large = self.signed(large, x);

        self.b.select(far, large, near)
    }

    fn gelu(&mut self, x: Val) -> Val {
        let y = self.with(Op::FMul, x, FRAC_1_SQRT_2);
        let Normal { far, near, tail } = self.normal(y);

        // The tail of negative numbers is small, and keeps its digits.
        let half = self.real(0.5);
        let zero = self.real(0.0);
        let near = self.fma(near, half, half);
        let below = self.op(Op::FMul, tail, half);
        let one = self.real(1.0);
        let above = self.op(Op::FSub, one, below);
        let left = self.op(Op::FLt, x, zero);
        let large = self.b.select(left, below, above);
        let part = self.b.select(far, large, near);

        // The limits of the polynomial and of the type are not those of the function.
        let least = self.far() * -SQRT_2;
        let least = self.real(least);
        let none = self.op(Op::FLt, x, least);
        let part = self.b.select(none, zero, part);
        let out = self.op(Op::FMul, x, part);

        if self.flags.has(Flags::NINF) {
            return out;
        }

        let end = self.real(f64::NEG_INFINITY);
        let end = self.op(Op::FEq, x, end);
        let zero = self.real(-0.0);

        self.b.select(end, zero, out)
    }

    fn sigmoid(&mut self, x: Val) -> Val {
        // The exponential of a negative number cannot overflow.
        let size = self.abs(x);
        let e = self.decay(size);
        let (zero, one) = (self.real(0.0), self.real(1.0));
        let below = self.op(Op::FAdd, one, e);
        let left = self.op(Op::FLt, x, zero);
        let above = self.b.select(left, e, one);

        self.op(Op::FDiv, above, below)
    }

    fn softplus(&mut self, x: Val) -> Val {
        let size = self.abs(x);
        let e = self.decay(size);

        // The exponential is a number from 0 to 1, unless `x` is a NaN.
        let special = self.flags;
        self.flags = Flags::NNAN | Flags::NINF;
        let log = self.log1p(e);
        self.flags = special;

        let zero = self.real(0.0);
        let left = self.op(Op::FLt, x, zero);
        let line = self.b.select(left, zero, x);

        self.op(Op::FAdd, line, log)
    }
}
