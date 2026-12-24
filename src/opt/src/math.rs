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
//! where a function may be approximated (`afn`), two are cheaper:
//!
//! - Sine and cosine keep these digits up to angles of 2^20. Beyond, the reduction
//!   loses digits. From about 2^24 on the results mean nothing, and may even be
//!   greater than 1.
//! - The relative error of a power grows with the exponent of the result, to about 250
//!   units for the greatest and least numbers.
//!
//! The expansions rely on the exact rounding of each operation. Only their users have
//! flags that permit a backend to regroup them.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// All functions.
    pub static MATH: f;

    let LOG2_E = 1.442_695_040_888_963_4;

    // The logarithm of 2 in two parts. The upper one has few digits, so that its product
    // with an exponent is exact.
    let LN2_HI = 0.693_359_375;
    let LN2_LO = -2.121_944_4e-4;

    let bits(x) = bitcast.i32(x);

    // The least and greatest numbers stay, and a NaN gives `b`.
    let clamp(x, a, b) = max(min(x, b), a);

    // `y`, but a NaN if `x` is one.
    let known(x, y) = x !=same x ? x : y;

    // Without NaNs, such tests go away.
    x !=nnan x => 0;
    0 ? x : y => y;

    // `v * 2^n` for an integer `n` of up to twice the exponent range. One factor could
    // not reach the least and greatest numbers.
    let power(n) = bitcast.f32(n +u 127 <<u 23);
    let scale(v, n) = let h = n >>s 1, v * power(h) * power(n -u h);

    // `e^x = 2^n * e^r`, where `x = n * log(2) + r`. Two steps keep the digits that
    // cancel. Beyond the limits the result is 0 or infinite anyway.
    let exp_of(x) =
        let y = clamp(x, -104.0, 89.0), n = round(y * LOG2_E),
        let r = fma(n, -LN2_LO, fma(n, -LN2_HI, y)),
        let p = poly(
            r, 1.987_569_15e-4, 1.398_199_950_7e-3, 8.333_451_907_3e-3, 4.166_579_589_4e-2,
            1.666_666_545_9e-1, 5.000_000_120_1e-1, 1.0, 1.0,
        ),
        known(x, scale(p, ftos.i32(n)));

    exp(x) if x: f32 => exp_of(x);

    // `2^x = 2^n * 2^r`, where `x = n + r`.
    let exp2_near(y) = clamp(y, -151.0, 129.0);
    let exp2_part(n, r) =
        let p = poly(
            r, 1.535_336_188_319_5e-4, 1.339_887_440_266_574e-3, 9.618_437_357_674_64e-3,
            5.550_332_471_162_809e-2, 2.402_264_791_363_012e-1, 6.931_472_028_550_42e-1, 1.0,
        ),
        scale(p, ftos.i32(n));

    let exp2_of(x) =
        let y = exp2_near(x), n = round(y),
        known(x, exp2_part(n, y - n));

    exp2(x) if x: f32 => exp2_of(x);

    // A positive number is `2^expo * (1 + mant)`, where `1 + mant` lies between the roots
    // of 1/2 and 2. The distance to the root has the exponent in its upper bits. Numbers
    // below the normal range are scaled into it.
    let ROOT = 0x3F35_04F3;
    let is_tiny(x) = x < 1.175_494_350_822_287_5e-38;
    let far_bits(x) = bits(is_tiny(x) ? x * 8_388_608.0 : x) -u ROOT;
    let expo(x) = stof.f32((far_bits(x) >>s 23) +u (is_tiny(x) ? -23 : 0));
    let mant(x) = bitcast.f32((far_bits(x) & 0x7F_FFFF) +u ROOT) - 1.0;

    // `log(1 + m) - m + m^2 / 2`.
    let log_tail(m) =
        let p = poly(
            m, 7.037_683_629_2e-2, -1.151_461_031e-1, 1.167_699_874e-1, -1.242_014_084_6e-1,
            1.424_932_278_7e-1, -1.666_805_766_5e-1, 2.000_071_476_5e-1, -2.499_999_399_3e-1,
            3.333_333_117_4e-1,
        ),
        p * m * (m * m);

    // The logarithm `y` of zero, infinity, NaN and negative numbers.
    let poles(x, y) = x == 0.0 ? -inf : (x < inf ? y : x);
    let limits(x, y) = x < 0.0 ? nan : poles(x, y);

    // The terms are added from the least to the greatest.
    log(x) if x: f32 =>
        let e = expo(x), m = mant(x),
        let y = fma(-0.5, m * m, fma(e, LN2_LO, log_tail(m))),
        limits(x, fma(e, LN2_HI, m + y));

    // The factor for the binary logarithm is 1 plus `k`, so that the leading terms stay
    // exact.
    let log2_of(x) =
        let m = mant(x), y = fma(-0.5, m * m, log_tail(m)), k = 0.442_695_040_888_963_4,
        fma(m, k, y * k) + y + m + expo(x);

    log2(x) if x: f32 => limits(x, log2_of(x));

    // Half of pi in three parts reduces angles of up to 2^18. Beyond, the number of
    // quadrants is so inexact that the rest may leave the range of the polynomials.
    let quadrant(x) = round(x * 0.636_619_772_367_581_4);
    let near_q(x) = ftos.i32(quadrant(x));
    let near_r(x) =
        let n = quadrant(x),
        let r = fma(n, -1.570_796_251_296_997, x),
        let r = fma(n, -7.549_789_415_861_596e-8, r),
        fma(n, -5.390_302_529_957_765e-15, r);

    // Greater angles go by the method of Payne and Hanek. The angle is an integer of 32
    // bits times a power of two. The product of that power with `2 / pi` is a shift of
    // its binary digits. Those that give multiples of four turns are dropped, and of the
    // others 96 are enough for all angles.
    //
    // The upper bits of the exponent pick four words of digits. The lower ones, which are
    // left of the mantissa, shift them.
    let word(b, d0, d1, d2, d3) =
        let two = (b & 0x2000_0000) !=u 0,
        (b & 0x1000_0000) !=u 0 ? (two ? d3 : d1) : (two ? d2 : d0);

    let digits(b, d0, d1, d2, d3, d4) =
        fshl(word(b, d0, d1, d2, d3), word(b, d1, d2, d3, d4), b >> 23);
    let digits_0(b) = digits(b, 0, 0xA2F9_836E, 0x4E44_1529, 0xFC27_57D1, 0xF534_DDC0);
    let digits_1(b) = digits(b, 0xA2F9_836E, 0x4E44_1529, 0xFC27_57D1, 0xF534_DDC0, 0xDB62_9599);
    let digits_2(b) =
        digits(b, 0x4E44_1529, 0xFC27_57D1, 0xF534_DDC0, 0xDB62_9599, 0x3C43_9041);

    // The upper 64 bits of the product, without those that overflow.
    let whole(b) = b <<u 8 | 0x8000_0000;
    let carry(b) = mulhi(whole(b), digits_2(b));
    let product_lo(b) = whole(b) *u digits_1(b) +u carry(b);
    let product_hi(b) =
        let m = whole(b),
        m *u digits_0(b) +u mulhi(m, digits_1(b)) +u zext.i32(product_lo(b) <u carry(b));

    // The upper two bits count quadrants, and negative angles turn the other way.
    let far_q(x) =
        let b = bits(x), minus = b >>s 31, q = product_hi(b) +u 0x2000_0020 >> 30,
        (q ^ minus) -u minus;

    // The rest is a fraction, which is split at the nearest multiple of 2^-24 to be
    // converted without error. The first part of the factor back to an angle has the
    // digits of a number of single precision. An infinite angle gives NaN.
    let far_r(x) =
        let b = bits(x), hi = product_hi(b),
        let first = stof.f32((hi +u 32 & -64) <<u 2),
        let second = stof.f32(fshl(hi, product_lo(b), 26)),
        let r = fma(second, 2.179_917_811_255_395e-17, first * -1.017_735_108_339_571_6e-17),
        let r = fma(first, 3.657_295_299_941_41e-10, r),
        bitcast.f32(bits(r) ^ (b & 0x8000_0000)) + (x -same x);

    // The sine of `r + q * pi / 2`, for `r` up to a quarter of pi. Odd quadrants take the
    // cosine, and the second bit of the quadrant is the sign.
    let wave(r, q) =
        let z = r * r,
        let sin = poly(z, -1.951_529_589_1e-4, 8.332_160_873_6e-3, -1.666_665_461_1e-1),
        let cos = poly(
            z, 2.443_315_711_809_948e-5, -1.388_731_625_493_765e-3, 4.166_664_568_298_827e-2,
            -0.5, 1.0,
        ),
        let v = (q & 1) !=u 0 ? cos : fma(sin * z, r, r),
        bitcast.f32(bits(v) ^ ((q & 2) <<u 30));

    // Great angles are rare, but their reduction takes
    // thrice as long as the whole function. So a vector only computes it if it has one,
    // which costs about 15 %.
    let sin_near(x) = wave(near_r(x), near_q(x));
    let cos_near(x) = wave(near_r(x), near_q(x) +u 1);
    let is_far(x) = 262_144.0 < fabs(x);
    let sin_any(x) = lazy(is_far(x), wave(far_r(x), far_q(x)), sin_near(x));

    // The sums of the reduction turn -0 into +0.
    let keep_zero(x, y) = x == 0.0 ? x : y;

    sin.afn.nsz(x) if x: f32 => sin_near(x);
    sin.afn(x) if x: f32 => keep_zero(x, sin_near(x));
    sin.nsz(x) if x: f32 => sin_any(x);
    sin(x) if x: f32 => keep_zero(x, sin_any(x));

    // The cosine is the sine one quadrant later.
    cos.afn(x) if x: f32 => cos_near(x);
    cos(x) if x: f32 =>
        lazy(is_far(x), wave(far_r(x), far_q(x) +u 1), cos_near(x));

    // A polynomial for small numbers, and `1 - 2 / (e^2x + 1)` for others. Both have the
    // sign of `x` already or none, except for the small one of -0.
    tanh(x) if x: f32 =>
        let a = fabs(x), z = x * x,
        let p = poly(
            z, -5.704_988_727_45e-3, 2.063_908_879_54e-2, -5.373_971_555_31e-2,
            1.333_144_220_36e-1, -3.333_328_194_22e-1,
        ),
        let large = -2.0 / (exp_of(a + a) + 1.0) + 1.0,
        copysign(a < 0.625 ? fma(p * z, x, x) : large, x);

    // What a rounded product `p` or sum lacks, exactly. The first term of the sum is zero
    // or has the greater magnitude.
    let lack(a, b, p) = fma(a, b, -p);
    let rest(a, b) = b - (a + b - a);

    // The binary logarithm of a positive and finite number in two parts, which have about
    // 30 correct digits. That of `1 + m` is twice the inverse hyperbolic tangent of
    // `q = m / (2 + m)`. Its square `z`, cube `c` and series `p` need a second part too.
    let atanh_q(m) = m * (1.0 / (m + 2.0));
    let atanh_tail(m) =
        let q = atanh_q(m), z = q * q, c = z * q,
        let q_lo = fma(-q, m, fma(q, -2.0, m)) * (1.0 / (m + 2.0)),
        let z_lo = fma(q, q_lo + q_lo, lack(q, q, z)),
        let c_lo = fma(z, q_lo, fma(z_lo, q, lack(z, q, c))),
        let third = 0.333_333_313_5,
        let p = poly(z, 0.121_400_050_8, 0.142_493_829_1, 0.200_004_860_8) * z,
        let sum = third + p,
        fma(c, sum, fma(c, rest(third, p), fma(c_lo, sum, q_lo)));

    // The factor turns it into a binary logarithm. The exponent is zero, or greater than
    // what is added.
    let TWICE = 2.885_390_043_258_667;
    let log2_hi(m) = atanh_q(m) * TWICE;
    let log2_lo(m) =
        let q = atanh_q(m),
        fma(atanh_tail(m), TWICE, fma(q, 3.851_925_978_182_18e-8, lack(q, TWICE, log2_hi(m))));

    let log2_rest(x) = let e = expo(x), m = mant(x), rest(e, log2_hi(m)) + log2_lo(m);
    let log2_sum(x) = expo(x) + log2_hi(mant(x));

    // Any number to the power of 0 is 1, and so is 1 to the power of any number. Even
    // infinity and NaN count as such.
    let unless_one(y, l, out) = y == 0.0 || l == 0.0 ? 1.0 : out;

    // Odd numbers keep the sign, even that of zero. Half of them is no integer.
    let is_whole(y) = round(y) == y;
    let signed(x, y, out) =
        let h = y * 0.5,
        round(h) != h && is_whole(y) ? copysign(out, x) : out;

    // Negative numbers have no powers between the integers. Infinity is large enough to
    // have them.
    let limited(x, y, out) =
        let sign = signed(x, y, out),
        x < 0.0 && fabs(x) < inf ? (is_whole(y) ? sign : nan) : sign;

    // `x^y = 2^(y * log2(x))`. The exponent of the result has up to 8 digits before the
    // point, so a logarithm of single precision leaves few behind it.
    let cheap(x, y) =
        let size = fabs(x), l = poles(size, log2_of(size)),
        unless_one(y, l, exp2_of(y * l));

    // The second part of the exponent is within its limits, or may be anything.
    let exact(x, y) =
        let size = fabs(x), hi = log2_sum(size), lo = log2_rest(size),
        let l = poles(size, hi + lo), p = y * l,
        let more = fma(y, rest(hi, lo), lack(y, l, p)),
        let e = exp2_near(p), n = round(e),
        unless_one(y, l, known(p, exp2_part(n, e - n + clamp(more, -6e-5, 6e-5))));

    pow.afn.nnan(x, y) if x: f32 => signed(x, y, cheap(x, y));
    pow.afn(x, y) if x: f32 => limited(x, y, cheap(x, y));
    pow.nnan(x, y) if x: f32 => signed(x, y, exact(x, y));
    pow(x, y) if x: f32 => limited(x, y, exact(x, y));

    /// Powers of devices that have exponentials and logarithms.
    pub static NATIVE: f;

    let native(x, y) =
        let size = fabs(x), l = poles(size, log2.same(size)), p = y * l,
        unless_one(y, l, known(p, exp2.same(p)));

    pow.afn.nnan(x, y) if x: f32 => signed(x, y, native(x, y));
    pow.afn(x, y) if x: f32 => limited(x, y, native(x, y));
}
