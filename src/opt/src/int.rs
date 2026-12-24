//! Integer arithmetic modulo a power of two.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Sums, products, quotients and remainders.
    pub static INT;

    let pow2(c) = popcnt(c) == 1;

    // Neutral operands, and operations on a value and itself.
    x + 0 => x;
    x - 0 => x;
    x - x => 0;
    x * 1 => x;
    x * -1 => -x;

    for s in [u, s] {
        x /s 1 => x;
        x /s x => 1;
        x %s x => 0;
        0 /s x => 0;
        0 %s x => 0;
    }

    x %s -1 => 0;
    mulhi.u(x, 1) => 0;
    mulhi.s(x, 1) if 1 < |x| => x >>s |x| - 1;

    // Arithmetic of Booleans is logic.
    x + y if |root| == 1 => x ^ y;
    x - y if |root| == 1 => x ^ y;
    x * y if |root| == 1 => x & y;

    // Constants of sums gather at the end.
    x - C => x + (0 - C);
    (x + C) + D => x + (C + D);
    (x + C) + y => (x + y) + C;
    (x + C) - y => (x - y) + C;
    x - (y + C) => (x - y) + (0 - C);
    (C - x) + D => (C + D) - x;
    C - (D - x) => x + (C - D);
    C - (x + D) => (C - D) - x;
    (C - x) + y => (y - x) + C;

    // Constants of products gather at the end.
    (x * C) * D => x * (C * D);
    (x * C) * y => (x * y) * C;
    (x + C) * D => x * D + C * D;
    (x << C) * D => x * (D << C);
    (x << C) * y => (x * y) << C;
    (x * C) << D => x * (C << D);

    // Sums and differences that cancel.
    (x - y) + y => x;
    (x + y) - y => x;
    x - (x - y) => y;
    (x - y) - x => -y;
    x - (x + y) => -y;
    (x + y) - (x + z) => y - z;
    (x - y) - (x - z) => z - y;
    (x - z) - (y - z) => x - y;
    (x - y) + (y - z) => x - z;

    // Negation moves into its user.
    x + -y => x - y;
    x - -y => x + y;
    -(x - y) => y - x;
    -(x * C) => x * -C;
    -x * C => x * -C;
    -x * -y => x * y;
    -((x - y) * z) => (y - x) * z;

    // The complement is the negation less one.
    ~x + 1 => -x;
    ~-x => x + -1;
    ~(x - y) => (y - x) + -1;
    ~(x + C) => ~C - x;
    -1 - x => ~x;
    ~x - ~y => y - x;
    x + ~x => -1;
    x - ~y => (x + y) + 1;

    // Common factors and shifts.
    x + x if 1 < |x| => x << 1;
    x * y + x * z => x * (y + z);
    x * y - x * z => x * (y - z);
    x * y + x => x * (y + 1);
    x * y - x => x * (y + -1);
    x - x * C => x * (1 - C);

    for o in [+, -] {
        (x << z) o (y << z) => (x o y) << z;
    }

    // Binomials.
    x * x - y * y => (x + y) * (x - y);
    x * x + y * y + (x * y << 1) => let t = x + y, t * t;

    // Products with powers of two and their neighbors.
    x * C if pow2(C) => x << ctz(C);
    x * C if pow2(-C) => -(x << ctz(C));
    x * C if pow2(C - 1), 2 < C => (x << ctz(C - 1)) + x;
    x * C if pow2(C + 1), 2 < C => (x << ctz(C + 1)) - x;
    (1 << x) * y => y << x;

    // Quotients and remainders by powers of two.
    x / C if pow2(C) => x >> ctz(C);
    x / (1 << y) => x >> y;
    x / (C <<nuw y) if pow2(C) => x >> y + ctz(C);
    x % C if pow2(C) => x & C - 1;
    x % (1 << y) => x & (1 << y) + -1;

    // Operands whose order is known.
    x / y if x < y => 0;
    x % y if x < y => x;
    x / C if C <s 0, 1 < |x| => x < C ? 0 : 1;

    // Quotients of quotients.
    x / C / D if C != 0, D != 0, mulhi(C, D) == 0 => x / (C * D);
    x / C / D if C != 0, D != 0, mulhi(C, D) != 0 => 0;
    (x >> C) / D if D != 0, C < |x|, D << C >> C == D => x / (D << C);

    // Quotients and remainders of products that did not wrap.
    x *nuw y / y => x;
    x *nuw y % y => 0;
    x *nuw C / D if D != 0, C % D == 0 => x *nuw (C / D);
    x *nuw C / D if C != 0, D % C == 0 => x / (D / C);
    x *nuw C % D if D != 0, C % D == 0 => 0;
    (x *nuw C +nuw y) / C if y < C => x;
    (x *nuw C +nuw y) % C if C != 0 => y % C;
    ((x <<nuw C) +nuw y) >> C if y >> C == 0 => x;

    // Remainders of remainders.
    for s in [u, s] {
        x %s y %s y => x %s y;
    }

    x % C % D if D != 0, C % D == 0 => x % D;
    x % y / y => 0;

    // Signed quotients and remainders.
    x *nsw y /s y => x;
    x *nsw y %s y => 0;
    x /s y if 0 <=s x, 0 <=s y => x / y;
    x %s y if 0 <=s x, 0 <=s y => x % y;
    x %s C if C <s 0, C != -C => x %s -C;
    -nsw x /s C if C != -C => x /s -C;

    // Quotient and remainder of the same operands.
    for s in [u, s] {
        (x /s y) * y + x %s y => x;
        x - (x /s y) * y => x %s y;
    }

    x - x % y => (x / y) * y;

    // Differences from a part of the same bits.
    x - (x >> C << C) if C < |x| => x & (1 << C) + -1;
    x - (x & y) => x & ~y;
    (x & y) - x => -(x & ~y);
    (x | y) - x => y & ~x;
}
