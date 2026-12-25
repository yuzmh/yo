//! Functions with about 100 correct bits, to measure the errors of others.
//!
//! A number is the sum of two of double precision. The functions reduce their operand as
//! others do, but then add the terms of a series until they vanish.

use std::{
    f64::consts,
    ops::{Add, Div, Mul, Neg, Sub},
};

/// The digits of `2 / pi` after the point.
const TWO_OVER_PI: [u32; 48] = [
    0xA2F9_836E,
    0x4E44_1529,
    0xFC27_57D1,
    0xF534_DDC0,
    0xDB62_9599,
    0x3C43_9041,
    0xFE51_63AB,
    0xDEBB_C561,
    0xB724_6E3A,
    0x424D_D2E0,
    0x0649_2EEA,
    0x09D1_921C,
    0xFE1D_EB1C,
    0xB129_A73E,
    0xE882_35F5,
    0x2EBB_4484,
    0xE99C_7026,
    0xB45F_7E41,
    0x3991_D639,
    0x8353_39F4,
    0x9C84_5F8B,
    0xBDF9_283B,
    0x1FF8_97FF,
    0xDE05_980F,
    0xEF2F_118B,
    0x5A0A_6D1F,
    0x6D36_7ECF,
    0x27CB_09B7,
    0x4F46_3F66,
    0x9E5F_EA2D,
    0x7527_BAC7,
    0xEBE5_F17B,
    0x3D07_39F7,
    0x8A52_92EA,
    0x6BFB_5FB1,
    0x1F8D_5D08,
    0x5603_3046,
    0xFC7B_6BAB,
    0xF0CF_BC20,
    0x9AF4_361D,
    0xA9E3_9161,
    0x5EE6_1B08,
    0x6599_855F,
    0x14A0_6840,
    0x8DFF_D880,
    0x4D73_2731,
    0x0606_1556,
    0xCA73_A8C9,
];

const HALF_PI: Pair = Pair(consts::FRAC_PI_2, 6.123_233_995_736_766e-17);
const LN_2: Pair = Pair(consts::LN_2, 2.319_046_813_846_299_6e-17);

/// What [`LN_2`] lacks.
const LN_2_REST: f64 = 5.707_708_438_416_212e-34;

/// The sum of a number and a much smaller one.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Pair(pub f64, pub f64);

impl Pair {
    /// Returns the exact sum of two numbers.
    fn sum(a: f64, b: f64) -> Self {
        let sum = a + b;
        let part = sum - a;

        Self(sum, (a - (sum - part)) + (b - part))
    }
}

impl From<f64> for Pair {
    fn from(v: f64) -> Self {
        Self(v, 0.0)
    }
}

impl Neg for Pair {
    type Output = Self;

    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}

impl Add for Pair {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let (hi, lo) = (Self::sum(self.0, other.0), Self::sum(self.1, other.1));
        let sum = Self::sum(hi.0, hi.1 + lo.0);

        Self::sum(sum.0, sum.1 + lo.1)
    }
}

impl Sub for Pair {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Mul for Pair {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let hi = self.0 * other.0;
        let lo = self.0.mul_add(other.0, -hi) + (self.0 * other.1 + self.1 * other.0);

        Self::sum(hi, lo)
    }
}

impl Div for Pair {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        let first = self.0 / other.0;
        let rest = self - other * first.into();
        let second = rest.0 / other.0;
        let rest = rest - other * second.into();

        Pair::sum(first, second) + (rest.0 / other.0).into()
    }
}

/// A number that may be beyond the range of double precision.
#[derive(Clone, Copy, Debug)]
pub struct Wide {
    /// The digits. Zeros, infinities and NaNs have them in the first part.
    pub digits: Pair,

    /// The power of two that they are multiplied by.
    pub exp: i32,
}

impl From<Pair> for Wide {
    fn from(digits: Pair) -> Self {
        Self { digits, exp: 0 }
    }
}

impl From<f64> for Wide {
    fn from(v: f64) -> Self {
        Pair::from(v).into()
    }
}

/// Returns `1 + x / 1 * (1 + x / 2 * (1 + ...))`, where `divisor` gives the numbers below
/// the terms.
fn series(x: Pair, divisor: impl Fn(f64) -> f64) -> Pair {
    let one = Pair::from(1.0);

    (1..=30)
        .rev()
        .fold(one, |sum, k| one + x * sum / divisor(f64::from(k)).into())
}

/// Returns `e^x`.
fn power(x: Pair) -> Wide {
    let n = (x.0 / LN_2.0).round();
    let less = Pair::from(n) * LN_2;
    let r = x - less - (n * LN_2_REST).into();

    Wide {
        digits: series(r, |k| k),
        exp: n as i32,
    }
}

pub fn exp(x: f64) -> Wide {
    // Far beyond the range, any such number does.
    if x.is_nan() {
        x.into()
    } else {
        power(x.clamp(-1e4, 1e4).into())
    }
}

pub fn exp2(x: f64) -> Wide {
    if x.is_nan() {
        return x.into();
    }

    let x = x.clamp(-1e4, 1e4);
    let n = x.round();

    Wide {
        digits: series(Pair::from(x - n) * LN_2, |k| k),
        exp: n as i32,
    }
}

/// Returns the exponent and logarithm of the rest of a positive number.
fn parts(x: f64) -> (f64, Pair) {
    let (x, less) = if x < f64::MIN_POSITIVE {
        (x * 2f64.powi(60), 60)
    } else {
        (x, 0)
    };

    let root = consts::FRAC_1_SQRT_2.to_bits();
    let n = (x.to_bits().cast_signed() - root.cast_signed()) >> 52;
    let m = f64::from_bits((x.to_bits().cast_signed() - (n << 52)).cast_unsigned());

    // Twice the inverse hyperbolic tangent.
    let q = Pair::from(m - 1.0) / Pair::sum(m, 1.0);
    let square = q * q;

    let sum = (0..=24).rev().fold(Pair::from(0.0), |sum, k| {
        sum * square + Pair::from(2.0) / f64::from(2 * k + 1).into()
    });

    ((n - less) as f64, q * sum)
}

pub fn log(x: f64) -> Wide {
    if !(x > 0.0 && x < f64::INFINITY) {
        return x.ln().into();
    }

    let (n, rest) = parts(x);

    (LN_2 * n.into() + rest).into()
}

pub fn log2(x: f64) -> Wide {
    if !(x > 0.0 && x < f64::INFINITY) {
        return x.log2().into();
    }

    let (n, rest) = parts(x);

    (Pair::from(n) + rest / LN_2).into()
}

/// Returns `x^y` for a positive and finite `x`.
pub fn pow(x: f64, y: f64) -> Wide {
    let l = log(x).digits;

    // Far beyond the range, where the product may even be infinite.
    if (l.0 * y).abs() > 1e4 {
        return exp(l.0 * y);
    }

    power(l * y.into())
}

/// Returns the quarter turns in a finite angle, and the angle that is left.
fn turn(x: f64) -> (u32, Pair) {
    let bits = x.abs().to_bits();
    let (exp, digits) = ((bits >> 52) as i32 - 1075, bits & (1 << 52) - 1 | 1 << 52);

    if x.abs() < 0.7 {
        return (0, x.into());
    }

    // Eight words of the product, whose first two bits count quarters. The digits before
    // them give multiples of four quarters.
    let digit = |k: i32| {
        let at = exp - 2 + k;
        let word = TWO_OVER_PI.get((at >> 5) as usize).copied().unwrap_or(0);

        word >> (31 - (at & 31)) & 1
    };
    let mut words = [0u32; 8];

    for (n, factor) in [digits as u32, (digits >> 32) as u32]
        .into_iter()
        .enumerate()
    {
        let mut carry = 0;

        for k in (n..8).rev() {
            // The second word of the factor belongs one place higher.
            let word = (0..32).fold(0, |w, j| w << 1 | digit(k as i32 * 32 + j));
            let at = k - n;
            let all = u64::from(word) * u64::from(factor) + u64::from(words[at]) + carry;

            (words[at], carry) = (all as u32, all >> 32);
        }
    }

    // More than half of a quarter counts from the next one.
    let turns = (words[0] >> 29).div_ceil(2);
    let over = words[0] >> 29 & 1 == 1;
    words[0] &= 0x3FFF_FFFF;

    if over {
        words = words.map(|w| !w);
        words[0] &= 0x3FFF_FFFF;
    }

    let rest = (0..8).rev().fold(Pair::from(0.0), |sum, k| {
        sum + (f64::from(words[k]) * 2f64.powi(-30 - 32 * k as i32)).into()
    });
    let rest = rest * HALF_PI;
    let rest = if over { -rest } else { rest };

    if x < 0.0 {
        (turns.wrapping_neg() & 3, -rest)
    } else {
        (turns & 3, rest)
    }
}

/// Returns the sine, or that of `i * x` divided by `i` if the square is so.
fn odd(x: Pair, square: Pair) -> Pair {
    x * series(square, |k| 2.0 * k * (2.0 * k + 1.0))
}

/// Returns the cosine of the number with this square, which is negated.
fn even(square: Pair) -> Pair {
    series(square, |k| 2.0 * k * (2.0 * k - 1.0))
}

/// Returns the sine of an angle some quarter turns ahead.
fn wave(x: f64, ahead: u32) -> Wide {
    if !x.is_finite() {
        return f64::NAN.into();
    }

    let (turns, r) = turn(x);
    let square = -(r * r);

    let out = match (turns + ahead) % 4 {
        0 => odd(r, square),
        1 => even(square),
        2 => -odd(r, square),
        _ => -even(square),
    };

    out.into()
}

pub fn sin(x: f64) -> Wide {
    wave(x, 0)
}

pub fn cos(x: f64) -> Wide {
    wave(x, 1)
}

pub fn tanh(x: f64) -> Wide {
    if x.is_nan() {
        return x.into();
    }

    if x.abs() < 1.0 {
        let square = Pair::from(x) * x.into();

        return (odd(x.into(), square) / even(square)).into();
    }

    let power = power((2.0 * x.abs().min(50.0)).into());
    let scale = 2f64.powi(power.exp).into();
    let one = Pair::from(1.0);
    let out = one - Pair::from(2.0) / (power.digits * scale + one);

    (if x < 0.0 { -out } else { out }).into()
}
