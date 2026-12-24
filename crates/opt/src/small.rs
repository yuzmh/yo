//! Conversions of floating-point numbers of 16 bits by means of single precision.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Conversions, and operations that single precision would round twice.
    pub static SMALL: f;

    // The bits of bfloat16 are the upper half.
    fcast(x) if x: bf16, root: f32 => bitcast.f32(zext.i32(bitcast.i16(x)) <<u 16);

    // Adding just below one half rounds up, and an odd result makes ties round to even.
    // The sum could carry a NaN into the sign.
    fcast(x) if x: f32, root: bf16 =>
        let b = bitcast.i32(x), sum = b +u 0x7FFF +u (b >> 16 & 1),
        bitcast.bf16(trunc.i16(x != x ? 0x7FC0 : sum >> 16));

    // The number `x` of single precision, rounded to odd: the last bit of an inexact
    // result is one. So a small float never takes it for a number half way between two
    // others, and rounding again gives what rounding once does. `less` tells whether the
    // exact number has a lesser magnitude.
    let odd(x, inexact, less) =
        bitcast.f32(bitcast.i32(x) -u zext.i32(inexact && less) | zext.i32(inexact));

    for t in [f16, bf16] {
        fcast(x) if x: f64, root: t =>
            let y = fcast.f32(x), back = fcast.f64(y),
            fcast.t(odd(y, x != back, fabs(x) < fabs(back)));

        // The sum of a product, which is exact in single precision, and a number. Its
        // error is the sum of the errors of both. It is neither zero nor the NaN that
        // infinity gives if the result is inexact.
        fma.contract(x, y, z) if x: t =>
            fcast.t(fma.same(fcast.f32(x), fcast.f32(y), fcast.f32(z)));
        fma(x, y, z) if x: t =>
            let a = fcast.f32(x), b = fcast.f32(y), c = fcast.f32(z),
            let sum = fma(a, b, c), part = sum - c,
            let error = c - (sum - part) + fma(a, b, -part),
            fcast.t(odd(sum, 0.0 < fabs(error), (bitcast.i32(error) ^ bitcast.i32(sum)) <s 0));
    }

    // Integers that single precision does not hold are infinite in half precision.
    utof(x) if root: bf16, 24 < |x| =>
        let y = utof.f32(x), back = ftou.x(y),
        fcast.bf16(odd(y, x !=u back, x <u back));
    stof(x) if root: bf16, 24 < |x| =>
        let y = stof.f32(x), back = ftos.x(y),
        fcast.bf16(odd(y, x !=u back, (x -u back ^ x) <s 0));
}
