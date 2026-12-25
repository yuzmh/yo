//! Functions of single and double precision from basic operations.
//!
//! Each function reduces its argument to a small interval, evaluates a polynomial
//! there, and rebuilds the result from both. Backends turn them into vector code, where
//! a call into the C library would work on one element, and GPUs have no library.
//!
//! The reductions and minimax polynomials of single precision are those of the Cephes
//! library by Stephen L. Moshier, evaluated with fused operations. Double precision has
//! the reductions of single precision, and polynomials of three libraries: SLEEF by Naoki
//! Shibata for the exponentials and the power, FDLIBM by Sun Microsystems for the
//! logarithms, the sine and the cosine, and Cephes for the hyperbolic tangent.
//!
//! `tests/math.rs` compares a sample of all numbers with a higher precision, and has a
//! bound for the error of each function. All of them give what the C standard says for
//! zeros, infinities and NaNs, and are exact to two units in the last place. Only
//! where a function may be approximated (`afn`), two are cheaper:
//!
//! - Sine and cosine keep these digits up to angles of 2^20, and of 2^40 in double
//!   precision. Beyond, the reduction loses digits. From about 2^24 and 2^51 on the
//!   results mean nothing, and may even be greater than 1.
//! - The relative error of a power grows with the exponent of the result, to about 250
//!   units for the greatest and least numbers, and to about 1,900 in double precision.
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

    // The logarithm of `2^e * (1 + m)`, given that of 2 in two parts. The terms are added
    // from the least to the greatest.
    let log_sum(e, m, tail, hi, lo) =
        fma(e, hi, m + fma(-0.5, m * m, fma(e, lo, tail)));

    log(x) if x: f32 =>
        let m = mant(x),
        limits(x, log_sum(expo(x), m, log_tail(m), LN2_HI, LN2_LO));

    // The factor for the binary logarithm is 1 plus `k`, so that the leading terms stay
    // exact.
    let log2_sum(e, m, tail) =
        let y = fma(-0.5, m * m, tail), k = 0.442_695_040_888_963_4,
        fma(m, k, y * k) + y + m + e;
    let log2_of(x) = let m = mant(x), log2_sum(expo(x), m, log_tail(m));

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

    // The upper two words of the product of a word and three, without what overflows.
    let words_lo(m, d1, d2) = m *u d1 +u mulhi(m, d2);
    let words_hi(m, d0, d1, d2) =
        let more = words_lo(m, d1, d2) <u mulhi(m, d2),
        m *u d0 +u mulhi(m, d1) +u (more ? 1 : 0);

    let whole(b) = b <<u 8 | 0x8000_0000;
    let product_lo(b) = words_lo(whole(b), digits_1(b), digits_2(b));
    let product_hi(b) = words_hi(whole(b), digits_0(b), digits_1(b), digits_2(b));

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

    // Great angles are rare, but their reduction takes thrice as long as the whole
    // function. So a vector only computes it if it has one, which costs about 15 %.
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
    let atanh_q_lo(m) =
        let q = atanh_q(m),
        fma(-q, m, fma(q, -2.0, m)) * (1.0 / (m + 2.0));
    let cube(m) = let q = atanh_q(m), q * q * q;
    let cube_lo(m) =
        let q = atanh_q(m), q_lo = atanh_q_lo(m), z = q * q,
        let z_lo = fma(q, q_lo + q_lo, lack(q, q, z)),
        fma(z, q_lo, fma(z_lo, q, lack(z, q, cube(m))));

    let atanh_tail(m) =
        let q = atanh_q(m), z = q * q, c = cube(m), third = 0.333_333_313_5,
        let p = poly(z, 0.121_400_050_8, 0.142_493_829_1, 0.200_004_860_8) * z,
        let sum = third + p,
        fma(c, sum, fma(c, rest(third, p), fma(cube_lo(m), sum, atanh_q_lo(m))));

    // The factor turns it into a binary logarithm. The exponent is zero, or greater than
    // what is added.
    let TWICE = 2.885_390_043_258_667;
    let log2_hi(m) = atanh_q(m) * TWICE;
    let log2_lo(m) =
        let q = atanh_q(m),
        fma(atanh_tail(m), TWICE, fma(q, 3.851_925_978_182_18e-8, lack(q, TWICE, log2_hi(m))));

    let binary_lo(x) = let e = expo(x), m = mant(x), rest(e, log2_hi(m)) + log2_lo(m);
    let binary_hi(x) = expo(x) + log2_hi(mant(x));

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

    // What the product of `y` and the rounded sum `l` of two parts lacks. It means nothing
    // if the product is infinite or no number.
    let less(y, l, hi, lo) = fma(y, rest(hi, lo), lack(y, l, y * l));

    // The second part of the exponent is within its limits, or may be anything.
    let exact(x, y) =
        let size = fabs(x), hi = binary_hi(size), lo = binary_lo(size),
        let l = poles(size, hi + lo), p = y * l, more = less(y, l, hi, lo),
        let e = exp2_near(p), n = round(e),
        unless_one(y, l, known(p, exp2_part(n, e - n + clamp(more, -6e-5, 6e-5))));

    pow.afn.nnan(x, y) if x: f32 => signed(x, y, cheap(x, y));
    pow.afn(x, y) if x: f32 => limited(x, y, cheap(x, y));
    pow.nnan(x, y) if x: f32 => signed(x, y, exact(x, y));
    pow(x, y) if x: f32 => limited(x, y, exact(x, y));

    // Double precision. What follows is as above, but some vectors have no conversions
    // between numbers and integers of 64 bits, nor shifts that keep the sign.

    let bits_64(x) = bitcast.i64(x);

    // A sum with this number has no room for a fraction, and its lower bits are the
    // integer next to what is added.
    let SHIFT = 6_755_399_441_055_744.0;

    // `v * 2^n` for the lower bits `n` of such a sum.
    let power_64(n) = bitcast.f64(n +u 1023 <<u 52);
    let scale_64(v, t) =
        let n = bits_64(t), h = n >>u 1,
        v * power_64(h) * power_64(n -u h);

    let LN2_HI_64 = 0.693_147_180_559_945_3;
    let LN2_LO_64 = 2.319_046_813_846_299_6e-17;

    // Long polynomials have halves with the even and the odd powers, which do not wait for
    // each other. On a CPU that is faster by about a tenth, despite one more product.
    let join(x, odd, even) = fma(odd, x, even);

    let exp_of_64(x) =
        let y = clamp(x, -746.0, 710.0), t = fma(y, LOG2_E, SHIFT), n = t - SHIFT,
        let r = fma(n, -LN2_LO_64, fma(n, -LN2_HI_64, y)),
        let z = r * r,
        let even = poly(
            z, 2.081_276_378_237_164_5e-9, 2.755_762_628_169_491e-7, 2.480_158_687_479_686_3e-5,
            1.388_888_888_914_497_8e-3, 4.166_666_666_666_660_3e-2, 0.5,
        ),
        let odd = poly(
            z, 2.511_210_703_042_288e-8, 2.755_723_402_025_388_2e-6, 1.984_126_989_855_865_9e-4,
            8.333_333_333_314_938e-3, 1.666_666_666_666_669e-1,
        ),
        known(x, scale_64(poly(r, join(r, odd, even), 1.0, 1.0), t));

    exp(x) if x: f64 => exp_of_64(x);

    // The power for the integer in `t` and the rest `r`.
    let exp2_near_64(y) = clamp(y, -1076.0, 1025.0);
    let exp2_part_64(t, r) =
        let z = r * r,
        let odd = poly(
            z, 4.434_359_082_926_529_5e-10, 1.017_819_260_921_760_5e-7,
            1.525_273_353_517_584_7e-5, 1.333_355_814_670_499e-3, 5.550_410_866_482_046_6e-2,
        ),
        let even = poly(
            z, 7.073_164_598_085_707_4e-9, 1.321_543_872_511_327_6e-6,
            1.540_353_045_101_147_8e-4, 9.618_129_107_597_6e-3, 2.402_265_069_591_012_2e-1,
        ),
        scale_64(poly(r, join(r, odd, even), 6.931_471_805_599_453e-1, 1.0), t);

    let exp2_of_64(x) =
        let y = exp2_near_64(x), t = y + SHIFT,
        known(x, exp2_part_64(t, y - (t - SHIFT)));

    exp2(x) if x: f64 => exp2_of_64(x);

    // The sum with the distance of 1 to the root keeps the exponent positive. In the
    // mantissa of 2^52 it becomes a number.
    let is_tiny_64(x) = x < 2.225_073_858_507_201_4e-308;
    let far_bits_64(x) =
        bits_64(is_tiny_64(x) ? x * 18_014_398_509_481_984.0 : x) +u 0x9_5F61_9980_C433;
    let expo_64(x) =
        let bias = is_tiny_64(x) ? 4_503_599_627_371_573.0 : 4_503_599_627_371_519.0,
        bitcast.f64(far_bits_64(x) >>u 52 | 0x4330_0000_0000_0000) - bias;
    let mant_64(x) =
        let upper = far_bits_64(x) & 0xF_FFFF_FFFF_FFFF,
        bitcast.f64(upper +u 0x3FE6_A09E_667F_3BCD) - 1.0;

    // The same tail as a series in `q = m / (2 + m)`, which has fewer terms.
    let log_tail_64(m) =
        let q = m / (m + 2.0), z = q * q,
        let p = poly(
            z, 1.479_819_860_511_658_6e-1, 1.531_383_769_920_937_3e-1, 1.818_357_216_161_805e-1,
            2.222_219_843_214_978_4e-1, 2.857_142_874_366_239e-1, 3.999_999_999_940_942e-1,
            6.666_666_666_666_735e-1,
        ),
        q * fma(z, p, 0.5 * (m * m));

    log(x) if x: f64 =>
        let m = mant_64(x),
        limits(x, log_sum(expo_64(x), m, log_tail_64(m), LN2_HI_64, LN2_LO_64));

    let log2_of_64(x) = let m = mant_64(x), log2_sum(expo_64(x), m, log_tail_64(m));

    log2(x) if x: f64 => limits(x, log2_of_64(x));

    // The first of the three parts leaves an exact rest for angles of up to 2^40 and
    // more, and the others have enough digits for the angles next to a multiple.
    let near_t(x) = fma(x, 0.636_619_772_367_581_4, SHIFT);
    let near_q_64(x) = bits_64(near_t(x));
    let near_r_64(x) =
        let n = near_t(x) - SHIFT,
        let r = fma(n, -1.570_796_326_794_896_6, x),
        let r = fma(n, -6.123_233_995_736_766e-17, r),
        fma(n, 1.497_384_904_859_169_8e-33, r);

    // The digits of `2 / pi` for greater angles have words of 64 bits. Four of the upper
    // bits of the exponent pick them, the highest one first, so that the choices are
    // common to neighbors.
    let pick(b, bit, x, y) = (b & bit) !=u 0 ? y : x;
    let of_4(b, d0, d4, d8, d12) =
        let high = 0x2000_0000_0000_0000, low = 0x1000_0000_0000_0000,
        pick(b, low, pick(b, high, d0, d8), pick(b, high, d4, d12));
    let word_64(b, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15) =
        let high = 0x800_0000_0000_0000, low = 0x400_0000_0000_0000,
        let even = pick(b, high, of_4(b, d0, d4, d8, d12), of_4(b, d2, d6, d10, d14)),
        let odd = pick(b, high, of_4(b, d1, d5, d9, d13), of_4(b, d3, d7, d11, d15)),
        pick(b, low, even, odd);

    let digits_64(b, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15, d16) =
        fshl(
            word_64(b, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15),
            word_64(b, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15, d16),
            b >> 52,
        );
    let digits_0_64(b) =
        digits_64(
            b, 0, 0xA2F9_836E_4E44_1529, 0xFC27_57D1_F534_DDC0, 0xDB62_9599_3C43_9041,
            0xFE51_63AB_DEBB_C561, 0xB724_6E3A_424D_D2E0, 0x0649_2EEA_09D1_921C,
            0xFE1D_EB1C_B129_A73E, 0xE882_35F5_2EBB_4484, 0xE99C_7026_B45F_7E41,
            0x3991_D639_8353_39F4, 0x9C84_5F8B_BDF9_283B, 0x1FF8_97FF_DE05_980F,
            0xEF2F_118B_5A0A_6D1F, 0x6D36_7ECF_27CB_09B7, 0x4F46_3F66_9E5F_EA2D,
            0x7527_BAC7_EBE5_F17B,
        );
    let digits_1_64(b) =
        digits_64(
            b, 0xA2F9_836E_4E44_1529, 0xFC27_57D1_F534_DDC0, 0xDB62_9599_3C43_9041,
            0xFE51_63AB_DEBB_C561, 0xB724_6E3A_424D_D2E0, 0x0649_2EEA_09D1_921C,
            0xFE1D_EB1C_B129_A73E, 0xE882_35F5_2EBB_4484, 0xE99C_7026_B45F_7E41,
            0x3991_D639_8353_39F4, 0x9C84_5F8B_BDF9_283B, 0x1FF8_97FF_DE05_980F,
            0xEF2F_118B_5A0A_6D1F, 0x6D36_7ECF_27CB_09B7, 0x4F46_3F66_9E5F_EA2D,
            0x7527_BAC7_EBE5_F17B, 0x3D07_39F7_8A52_92EA,
        );
    let digits_2_64(b) =
        digits_64(
            b, 0xFC27_57D1_F534_DDC0, 0xDB62_9599_3C43_9041, 0xFE51_63AB_DEBB_C561,
            0xB724_6E3A_424D_D2E0, 0x0649_2EEA_09D1_921C, 0xFE1D_EB1C_B129_A73E,
            0xE882_35F5_2EBB_4484, 0xE99C_7026_B45F_7E41, 0x3991_D639_8353_39F4,
            0x9C84_5F8B_BDF9_283B, 0x1FF8_97FF_DE05_980F, 0xEF2F_118B_5A0A_6D1F,
            0x6D36_7ECF_27CB_09B7, 0x4F46_3F66_9E5F_EA2D, 0x7527_BAC7_EBE5_F17B,
            0x3D07_39F7_8A52_92EA, 0x6BFB_5FB1_1F8D_5D08,
        );

    let whole_64(b) = b <<u 11 | 0x8000_0000_0000_0000;
    let product_lo_64(b) = words_lo(whole_64(b), digits_1_64(b), digits_2_64(b));
    let product_hi_64(b) =
        words_hi(whole_64(b), digits_0_64(b), digits_1_64(b), digits_2_64(b));

    let far_q_64(x) =
        let b = bits_64(x), minus = 0 -u (b >>u 63),
        let q = product_hi_64(b) +u 0x2000_0000_0000_0080 >>u 62,
        (q ^ minus) -u minus;

    // The first part has the upper 54 bits of the fraction with its sign, and the second
    // one what follows.
    let far_r_64(x) =
        let b = bits_64(x), hi = product_hi_64(b),
        let first = stof.f64((hi +u 128 & -256) <<u 2),
        let second = stof.f64(fshl(hi, product_lo_64(b), 56)),
        let r = fma(second, 4.726_943_253_605_89e-36, first * 3.319_411_800_407_449e-36),
        let r = fma(first, 8.515_303_950_216_386e-20, r),
        bitcast.f64(bits_64(r) ^ (b & 0x8000_0000_0000_0000)) + (x -same x);

    let wave_64(r, q) =
        let z = r * r,
        let sin = poly(
            z, 1.589_690_995_211_550_1e-10, -2.505_076_025_340_686_3e-8,
            2.755_731_370_707_006_8e-6, -1.984_126_982_985_795e-4, 8.333_333_333_322_49e-3,
            -1.666_666_666_666_663_2e-1,
        ),
        let cos = poly(
            z, -1.135_964_755_778_819_5e-11, 2.087_572_321_298_175e-9, -2.755_731_435_139_066_3e-7,
            2.480_158_728_947_673e-5, -1.388_888_888_887_411e-3, 4.166_666_666_666_66e-2, -0.5,
            1.0,
        ),
        let v = (q & 1) !=u 0 ? cos : fma(sin * z, r, r),
        bitcast.f64(bits_64(v) ^ ((q & 2) <<u 62));

    let sin_near_64(x) = wave_64(near_r_64(x), near_q_64(x));
    let cos_near_64(x) = wave_64(near_r_64(x), near_q_64(x) +u 1);
    let is_far_64(x) = 1_099_511_627_776.0 < fabs(x);
    let sin_any_64(x) =
        lazy(is_far_64(x), wave_64(far_r_64(x), far_q_64(x)), sin_near_64(x));

    sin.afn.nsz(x) if x: f64 => sin_near_64(x);
    sin.afn(x) if x: f64 => keep_zero(x, sin_near_64(x));
    sin.nsz(x) if x: f64 => sin_any_64(x);
    sin(x) if x: f64 => keep_zero(x, sin_any_64(x));

    cos.afn(x) if x: f64 => cos_near_64(x);
    cos(x) if x: f64 =>
        lazy(is_far_64(x), wave_64(far_r_64(x), far_q_64(x) +u 1), cos_near_64(x));

    // A quotient of polynomials for small numbers. Both cases use one division, since that
    // takes the longest.
    tanh(x) if x: f64 =>
        let a = fabs(x), z = x * x, is_small = a < 0.625,
        let p = poly(
            z, -9.643_991_794_250_523e-1, -9.928_772_310_019_185_9e1, -1.614_687_684_417_084_5e3,
        ),
        let q = poly(
            z, 1.0, 1.128_116_784_916_329_3e2, 2.235_488_390_601_004_5e3,
            4.844_063_053_251_255e3,
        ),
        let above = is_small ? p * z * a : -2.0, below = is_small ? q : exp_of_64(a + a) + 1.0,
        copysign(above / below + (is_small ? a : 1.0), x);

    // The binary logarithm in two parts, which have about 64 correct digits. So the product
    // `t` of the cube and the series needs a second part as well.
    let THIRD = 0.333_333_333_333_333_3;
    let series_64(m) =
        let q = atanh_q(m), z = q * q,
        let even = poly(
            z * z, 5.812_776_203_996_752e-2, 5.887_740_470_623_2e-2, 7.692_311_355_725_613e-2,
            1.111_111_111_150_417_8e-1, 2.000_000_000_000_000_4e-1,
        ),
        let odd = poly(
            z * z, 5.161_984_045_053_647_6e-2, 6.666_490_543_423_137e-2,
            9.090_909_042_502_539e-2, 1.428_571_428_571_245_9e-1,
        ),
        join(z, odd, even) * z;
    let atanh_t(m) = cube(m) * (THIRD + series_64(m));
    let atanh_hi(m) = atanh_q(m) + atanh_t(m);
    let atanh_lo(m) =
        let t = atanh_t(m), c = cube(m), p = series_64(m), sum = THIRD + p,
        let small = rest(THIRD, p) + 1.902_774_812_712_060_3e-17,
        let t_lo = fma(c, small, fma(cube_lo(m), sum, lack(c, sum, t))),
        rest(atanh_q(m), t) + (t_lo + atanh_q_lo(m));

    let TWICE_64 = 2.885_390_081_777_926_8;
    let log2_hi_64(m) = atanh_hi(m) * TWICE_64;
    let log2_lo_64(m) =
        let hi = atanh_hi(m),
        let more = fma(hi, 4.071_054_748_186_206_6e-17, lack(hi, TWICE_64, log2_hi_64(m))),
        fma(atanh_lo(m), TWICE_64, more);

    let binary_lo_64(x) =
        let e = expo_64(x), m = mant_64(x),
        rest(e, log2_hi_64(m)) + log2_lo_64(m);
    let binary_hi_64(x) = expo_64(x) + log2_hi_64(mant_64(x));

    let cheap_64(x, y) =
        let size = fabs(x), l = poles(size, log2_of_64(size)),
        unless_one(y, l, exp2_of_64(y * l));

    let exact_64(x, y) =
        let size = fabs(x), hi = binary_hi_64(size), lo = binary_lo_64(size),
        let l = poles(size, hi + lo), p = y * l, more = less(y, l, hi, lo),
        let e = exp2_near_64(p), t = e + SHIFT,
        let r = e - (t - SHIFT) + clamp(more, -1e-12, 1e-12),
        unless_one(y, l, known(p, exp2_part_64(t, r)));

    pow.afn.nnan(x, y) if x: f64 => signed(x, y, cheap_64(x, y));
    pow.afn(x, y) if x: f64 => limited(x, y, cheap_64(x, y));
    pow.nnan(x, y) if x: f64 => signed(x, y, exact_64(x, y));
    pow(x, y) if x: f64 => limited(x, y, exact_64(x, y));

    /// Powers of devices that have exponentials and logarithms.
    pub static NATIVE: f;

    let native(x, y) =
        let size = fabs(x), l = poles(size, log2.same(size)), p = y * l,
        unless_one(y, l, known(p, exp2.same(p)));

    pow.afn.nnan(x, y) if x: f32 => signed(x, y, native(x, y));
    pow.afn(x, y) if x: f32 => limited(x, y, native(x, y));
}
