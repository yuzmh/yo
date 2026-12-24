//! Conversions between floating-point formats, rounded to nearest, ties to even.

/// Rounds `v` to a format with `exp` exponent bits and `man` mantissa bits. The
/// range has to be far smaller than that of doubles.
fn narrow(v: f64, exp: u32, man: u32) -> u64 {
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

/// Converts double to half precision.
pub fn f64_to_f16(v: f64) -> u16 {
    narrow(v, 5, 10) as u16
}

/// Converts single to half precision.
pub fn f32_to_f16(v: f32) -> u16 {
    narrow(f64::from(v), 5, 10) as u16
}

/// Converts single precision to bfloat16.
pub fn f32_to_bf16(v: f32) -> u16 {
    narrow(f64::from(v), 8, 7) as u16
}

/// Converts double precision to bfloat16.
pub(crate) fn f64_to_bf16(v: f64) -> u16 {
    narrow(v, 8, 7) as u16
}

/// Converts half to single precision, exactly.
pub fn f16_to_f32(v: u16) -> f32 {
    let sign = if v >> 15 == 1 { -1.0f32 } else { 1.0 };
    let e = i32::from(v >> 10 & 31);
    let m = f32::from(v & 1023);

    sign * match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024.0 + m) * 2f32.powi(e - 25),
    }
}
