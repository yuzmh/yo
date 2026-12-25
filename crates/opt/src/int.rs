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
    x * -1 => -s x;

    for s in [u, s] {
        x /s 1 => x;
        x /s x => 1;
        x %s x => 0;
        0 /s x => 0;
        0 %s x => 0;
    }

    x %s -1 => 0;
    x /s -1 => -nsw x;
    mulhi.u(x, 1) => 0;
    mulhi.s(x, 1) if 1 < |x| => x >>s |x| - 1;
    mulhi.s(x, y) if |x| == 1 => 0;
    mulhi.s(x, 0) => 0;

    // Arithmetic of Booleans is logic.
    x + y if |root| == 1 => x ^ y;
    x - y if |root| == 1 => x ^ y;
    x * y if |root| == 1 => x & y;

    // Constants of sums gather at the end.
    x - C if C != -C => x +s -C;
    x - C => x + -C;
    (x + C) + D if add_sat.s(C, D) == C + D => x +us (C + D);
    (x + C) + D => x +u (C + D);
    (x + C) + y => (x +u y) +u C;
    (x |disjoint C) + y => (x +u y) +u C;
    (x + C) - y => (x - y) + C;
    x - (y + C) => (x -u y) + -C;
    (C - x) + D => (C + D) - x;
    C - (D - x) => x + (C - D);
    C - (x + D) => (C - D) -u x;
    (C - x) + y => (y - x) + C;

    // Constants of products gather at the end.
    (x * C) * D if mulhi.s(C, D) == C * D >>s |x| - 1 => x *us (C * D);
    (x * C) * D => x *u (C * D);
    (x * C) * y => (x * y) *u C;
    (x + C) * D => x *u D +u C * D;
    (x << C) * D => x *u (D << C);
    (x << C) * y => (x *us y) <<us C;
    (x * C) << D => x *u (C << D);

    // Sums and differences that cancel.
    (x - y) + y => x;
    (x + y) - y => x;
    x - (x - y) => y;
    (x - y) - x => -us y;
    x - (x + y) => -us y;
    (x + y) - (x + z) => y -us z;
    (x - y) - (x - z) => z -us y;
    (x - z) - (y - z) => x -us y;
    (x - y) + (y - z) => x -us z;

    // Negation moves into its user.
    x + -y => x -us y;
    x - -y => x +us y;
    -(x - y) => y -us x;
    -(x * C) => x *us -C;
    -x * C => x *u -C;
    -x * -y => x *us y;
    -((x - y) * z) => (y - x) *us z;

    // The complement is the negation less one.
    ~x + 1 => -x;
    ~-x => x +us -1;
    ~(x - y) => (y - x) + -1;
    ~(x + C) => ~C -us x;
    -1 - x => ~x;
    ~x - ~y => y -us x;
    x + ~x => -1;
    x - ~y => (x + y) + 1;

    // Common factors and shifts.
    x + x if 1 < |x| => x <<us 1;
    x * y + x * z => x *u (y + z);
    x * y - x * z => x *u (y - z);
    x * y + x => x *u (y + 1);
    x * y - x => x *us (y + -1);
    x - x * C => x *u (1 - C);

    for o in [+, -] {
        (x << z) o (y << z) => (x o.us y) <<us z;
    }

    // Binomials.
    x * x - y * y => (x + y) *us (x -u y);
    x * x + y * y + (x * y << 1) => let t = x +us y, t *us t;

    // Products with powers of two and their neighbors.
    x * C if pow2(C), 0 <s C => x <<us ctz(C);
    x * C if pow2(C) => x <<u ctz(C);
    x * C if pow2(-C) => -(x <<u ctz(C));
    x * C if pow2(C - 1), 2 < C => (x <<u ctz(C - 1)) +u x;
    x * C if pow2(C + 1), 2 < C => (x << ctz(C + 1)) - x;
    (1 << x) * y => y <<us x;
    mulhi(x, C) if pow2(C), 1 < C => x >> |x| - ctz(C);

    // Quotients and remainders by powers of two.
    x / C if pow2(C) => x >> ctz(C);
    x / (1 << y) => x >> y;
    x / (C <<nuw y) if pow2(C) => x >> y +us ctz(C);
    x % C if pow2(C) => x & C - 1;
    x % (1 << y) => x & (1 <<us y) + -1;

    // Operands whose order is known.
    x / y if x < y => 0;
    x % y if x < y => x;
    x / C if C <s 0, 1 < |x| => x < C ? 0 : 1;
    x % C if C <s 0, 1 < |x| => x < C ? x : x - C;

    // Quotients of quotients.
    x / C / D if C != 0, D != 0, mulhi(C, D) == 0 => x / (C * D);
    x / C / D if C != 0, D != 0, mulhi(C, D) != 0 => 0;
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

    x - x % y => (x / y) *u y;

    // Differences from a part of the same bits.
    x - (x >> C << C) if C < |x| => x & (1 << C) + -1;
    x - (x & y) => x & ~y;
    (x & y) - x => -us (x & ~y);
    (x | y) - x => y & ~x;
}
