//! The narrow floating-point formats, which Rust does not have.

/// Returns the bits of `v` in a format with `exp` exponent bits and `man` mantissa bits,
/// rounded to nearest, ties to even. The range has to be far smaller than that of doubles.
pub(crate) fn narrow(v: f64, exp: u32, man: u32) -> u64 {
    let bits = v.to_bits();
    let sign = (bits >> 63) << (exp + man);
    let max = (1u64 << exp) - 1;
    let bias = (1i64 << (exp - 1)) - 1;

    if v.is_nan() {
        return sign | max << man | 1 << (man - 1);
    }
    if v.is_infinite() {
        return sign | max << man;
    }

    let e = (bits >> 52 & 0x7FF) as i64;

    if e == 0 {
        // Doubles below the normal range are far below the format.
        return sign;
    }

    let e = e - 1023 + bias;
    let full = bits & ((1 << 52) - 1) | 1 << 52;

    // Values below the normal range lose more bits, and have no implicit one.
    let shift = 52 - i64::from(man) + (1 - e).max(0);

    if shift > 54 {
        return sign;
    }

    let kept = full >> shift;
    let rest = full & ((1 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let up = u64::from(rest > half || rest == half && kept & 1 == 1);

    // A carry moves into the exponent, which is the right result.
    let base = if e >= 1 { ((e - 1) as u64) << man } else { 0 };
    let out = base + kept + up;

    sign | out.min(max << man)
}

/// Returns the number with the given bits of half precision.
pub(crate) fn widen(bits: u16) -> f64 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let e = i32::from(bits >> 10 & 31);
    let m = f64::from(bits & 1023);

    sign * match e {
        0 => m * 2f64.powi(-24),
        31 if m == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + m) * 2f64.powi(e - 25),
    }
}
