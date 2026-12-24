//! Floating-point arithmetic.
//!
//! Rules without flags are exact: they keep every rounding, zero and infinity. The
//! others name what they need. NaNs have no payload that counts.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Sums, products, functions and comparisons.
    pub static REAL: f;

    let square(x) = x *reassoc.nnan x;

    // Neutral operands.
    x + -0.0 => x;
    x - 0.0 => x;
    x -nsz -0.0 => x;
    x +nsz 0.0 => x;
    x + 0.0 if 0.0 < x => x;
    x * 1.0 => x;
    x * -1.0 => -x;
    x / 1.0 => x;
    x / -1.0 => -x;

    // Signs of signs.
    --x => x;
    fabs(-x) => fabs(x);
    fabs(fabs(x)) => fabs(x);
    fabs(x * x) => x * x;
    fabs(x) if 0.0 < x => x;

    // Negation and differences.
    x + -y => x - y;
    x - -y => x + y;
    -0.0 - x => -x;
    0.0 -nsz x => -x;
    -nsz(x -nsz y) => y - x;

    // Signs in products and quotients.
    for o in [*, /] {
        -x o -y => x o y;
        -x o C => x o -C;
        -(x o C) => x o -C;
        fabs(x) o fabs(y) => fabs(x o y);
    }

    fabs(x) * fabs(x) => x * x;

    // A sum of equal values.
    x + x => x * 2.0;

    // Signs of other numbers.
    copysign(-x, y) => copysign(x, y);
    copysign(fabs(x), y) => copysign(x, y);
    copysign(x, x) => x;
    copysign(x, -x) => -x;
    fabs(copysign(x, y)) => fabs(x);
    copysign(copysign(x, y), z) => copysign(x, z);
    copysign(1.0, x) * fabs(x) => x;

    // Minimum and maximum.
    for (min, max) in [(min, max), (max, min)] {
        min(x, x) => x;
        min(-x, -y) => -max(x, y);
        min(x, min(x, y)) => min(x, y);
        min(min(x, C), D) => min(x, min(C, D));
    }

    max(x, -x) => fabs(x);

    // Choices that are a minimum or maximum.
    for o in [<, <=] {
        x o y ?nnan.nsz x : y => min(x, y);
        x o y ?nnan.nsz y : x => max(x, y);
    }

    // Rounding of whole numbers.
    for whole in [floor(x), ceil(x), round(x), ftrunc(x), stof(x), utof(x)] {
        floor(whole) => whole;
        ceil(whole) => whole;
        round(whole) => whole;
        ftrunc(whole) => whole;
    }

    // Rounding of negated numbers.
    floor(-x) => -ceil(x);
    ceil(-x) => -floor(x);
    round(-x) => -round(x);
    ftrunc(-x) => -ftrunc(x);

    // Complements of comparisons.
    !(x == y) => x != y;
    !(x != y) => x == y;

    // Comparisons of negated numbers.
    -x == -y => x == y;
    -x < -y => y < x;
    -x <= -y => y <= x;
    -x < C => -C < x;
    C < -x => x < -C;

    // Comparisons of magnitudes, and of a number with itself.
    fabs(x) == 0.0 => x == 0.0;
    fabs(x) < 0.0 => 0;
    x ==nnan x => 1;
    x !=nnan x => 0;

    // Logic between comparisons.
    x != y && x == y => 0;
    x < y || x == y => x <= y;
    x <= y && y <= x => x == y;

    // Division by a power of two is a product, in every precision.
    for (c, inverse) in [(2.0, 0.5), (0.5, 2.0), (4.0, 0.25), (8.0, 0.125), (16.0, 0.0625)] {
        x / c => x * inverse;
    }

    // Finite arithmetic.
    x -nnan x => 0.0;
    x *nnan.nsz 0.0 => 0.0;
    x /nnan x => 1.0;
    0.0 /nnan.nsz x => 0.0;

    // A product and a sum with one rounding instead of two.
    under contract {
        x * y + z => fma(x, y, z);
        x * y - z => fma(x, y, -z);
        z - x * y => fma(-x, y, z);
    }

    // Products and sums that are simpler alone.
    fma(x, 1.0, z) => x + z;
    fma(x, y, -0.0) => x * y;
    fma.nsz(x, y, 0.0) => x * y;
    fma(-x, -y, z) => fma(x, y, z);
    fma(-x, C, z) => fma(x, -C, z);
    fma.nnan.nsz(x, 0.0, z) => z;
    fma.reassoc.nsz(x, C, x) => x * (C + 1.0);

    // Regrouping of constants.
    under reassoc {
        for o in [+, *] {
            (x o C) o D => x o (C o D);
            (x o C) o y => (x o y) o C;
        }

        x * C /arcp D => x * (C / D);
        (x /arcp C) *arcp D => x * (D / C);
        x /arcp C / D => x / (C * D);
    }

    // Regrouping that cancels.
    under reassoc.nsz.nnan {
        (x + y) - y => x;
        (x - y) + y => x;
    }

    // Common factors.
    under reassoc.nsz {
        x * y + x * z => x * (y + z);
        x * y - x * z => x * (y - z);
        x * C + x => x * (C + 1.0);
    }

    // Quotients.
    x *reassoc.nnan y /reassoc.nnan y => x;
    x /arcp C if C != 0.0 => x * (1.0 / C);

    under reassoc.arcp {
        x / z + y / z => (x + y) / z;
        x / y / z => x / (y * z);
        x / (y / z) => x * z / y;
    }

    // Square roots.
    under reassoc.nnan {
        sqrt(x * x) => fabs(x);
        sqrt(x) * sqrt(x) => x;
        sqrt(x) * sqrt(y) => sqrt(x * y);
    }

    // Exponentials and logarithms.
    under reassoc.afn {
        exp(x) * exp(y) => exp(x + y);
        exp(x) / exp(y) => exp(x - y);
        1.0 / exp(x) => exp(-x);
        log(exp(x)) => x;
        log2(exp2(x)) => x;
        exp(x * 0.6931471805599453) => exp2(x);
    }

    under reassoc.afn.nnan {
        exp(log(x)) => x;
        exp2(log2(x)) => x;
        log(x) + log(y) => log(x * y);
        log(x) - log(y) => log(x / y);
    }

    // Powers.
    pow(x, 1.0) => x;
    pow(x, 0.0) => 1.0;
    pow(x, 2.0) => x * x;
    pow(x, -1.0) => 1.0 / x;
    pow.afn.nsz.ninf(x, 0.5) => sqrt(x);
    pow.afn(x, 3.0) => x * x * x;
    pow.afn.reassoc(x, 4.0) => let t = x * x, t * t;
    pow(2.0, x) => exp2(x);

    // Trigonometric and hyperbolic functions.
    square(sin.afn.nnan(x)) +reassoc.nnan square(cos.afn.nnan(x)) => 1.0;
    cos(-x) => cos(x);
    cos(fabs(x)) => cos(x);
    sin(-x) => -sin(x);
    tanh(-x) => -tanh(x);
}
