//! Integer arithmetic modulo a power of two.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Sums, products, quotients and remainders.
    pub static INT;

    let pow2(c) = popcnt(c) == 1;

    // Neutral operands, and operations on a value and itself.
    x + 0 => x;
    x - x => 0;
    x * 1 => x;

    for s in [u, s] {
        x /s 1 => x;
        x /s x => 1;
    }

    // Without sign, the limits of these are known.
    x %s -1 => 0;
    x /s -1 => -nsw x;

    // Constants of sums gather at the end.
    x - C if C != -C => x +s -C;
    x - C => x + -C;
    (x + C) + D if add_sat.s(C, D) == C + D => x +us (C + D);
    (x + C) + D => x +uw (C + D);
    (x + C) + y => (x +uw y) +uw C;
    (x |disjoint C) + y => (x +uw y) +uw C;
    C - (x + D) => (C - D) -uw x;
    (C - x) + y => (y - x) + C;

    // Constants of products gather at the end.
    (x + C) * D => x *uw D +uw C * D;
    (x << C) * D => x *uw (D << C);
    (x << C) * y => (x *us y) <<us C;
    (x * C) << D => x *uw (C << D);

    // Negation moves into its user.
    x + -y => x -us y;
    x - -y => x +us y;

    // Common factors and shifts.
    x + x if 1 < |x| => x <<us 1;
    x * y + x * z => x *uw (y + z);
    x * y - x * z => x *uw (y - z);

    // Products with powers of two and their neighbors.
    x * C if pow2(C), 0 <s C => x <<us ctz(C);
    x * C if pow2(C) => x <<u ctz(C);
    x * C if pow2(-C) => -(x <<u ctz(C));
    x * C if pow2(C - 1), 2 < C => (x <<u ctz(C - 1)) +uw x;
    x * C if pow2(C + 1), 2 < C => (x << ctz(C + 1)) - x;

    // Quotients and remainders by powers of two.
    x / C if pow2(C) => x >> ctz(C);
    x / (1 << y) => x >> y;
    x / (C <<nuw y) if pow2(C) => x >> y +us ctz(C);
    x % C if pow2(C) => x & C - 1;
    x % (1 << y) => x & (1 <<us y) + -1;

    // Operands whose order is known.
    x % y if x < y => x;
    x / C if C <s 0, 1 < |x| => x < C ? 0 : 1;
    x % C if C <s 0, 1 < |x| => x < C ? x : x - C;

    // Quotients of quotients.
    x / C / D if C != 0, D != 0, mulhi(C, D) == 0 => x / (C * D);
    (x >> C) / D if D != 0, C < |x|, D << C >> C == D => x / (D << C);

    // Quotients and remainders of products that did not wrap.
    x *nuw y / y => x;
    x *nuw y % y => 0;
    x *nuw C / D if D != 0, C % D == 0 => x *nuw.s (C / D);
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

    // Differences from a part of the same bits.
    (x & y) - x => -us (x & ~y);
    (x | y) - x => y & ~x;
}
