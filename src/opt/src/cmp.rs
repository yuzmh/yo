//! Comparisons of integers.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Equality, order, and the logic between them.
    pub static CMP;

    let pow2(c) = popcnt(c) == 1;
    let sign(x) = 1 << |x| - 1;

    // The complement of a comparison is a comparison.
    !(x == y) => x != y;
    !(x != y) => x == y;

    for s in [u, s] {
        !(x <s y) => y <=s x;
        !(x <=s y) => y <s x;
    }

    // Equality of Booleans.
    x == 1 if |x| == 1 => x;
    x == 0 if |x| == 1 => !x;
    x != 0 if |x| == 1 => x;
    x != y if |x| == 1 => x ^ y;
    x == y if |x| == 1 => !(x ^ y);
    x <s 0 if |x| == 1 => x;
    0 <=s x if |x| == 1 => !x;
    -1 <s x if |x| == 1 => !x;

    // The limits of the type.
    x <= 0 => x == 0;
    0 < x => x != 0;
    x < 1 if 1 < |x| => x == 0;
    1 <= x if 1 < |x| => x != 0;
    x < -1 => x != -1;
    -1 <= x => x == -1;

    // Constants prefer strict comparisons.
    x <= C if C != -1 => x < C + 1;
    C <= x if C != 0 => C - 1 < x;
    x <=s C if 1 < |x|, C != ~sign(x) => x <s C + 1;
    C <=s x if 1 < |x|, C != sign(x) => C - 1 <s x;

    // Order without sign, where both signs are known.
    x <s y if 0 <=s x, 0 <=s y => x < y;
    x <=s y if 0 <=s x, 0 <=s y => x <= y;

    for e in [==, !=] {
        // Equality of sums and differences.
        x + C e D => x e D - C;
        x + z e y + z => x e y;
        x + y e x => y e 0;
        x - y e 0 => x e y;
        C - x e D => x e C - D;
        x - y e x => y e 0;
        -x e -y => x e y;

        // Equality of `xor`.
        x ^ C e D => x e C ^ D;
        x ^ y e 0 => x e y;
        x ^ z e y ^ z => x e y;
        x ^ y e x => y e 0;

        // Equality of products, shifts and reversals.
        x * C e 0 if C & 1 == 1 => x e 0;
        x *nuw C e 0 if C != 0 => x e 0;
        x <<nuw C e 0 => x e 0;
        bitrev(x) e bitrev(y) => x e y;

        bitrev(x) e C => x e bitrev(C);
        x %s C e 0 if pow2(C) => x & C - 1 e 0;

        // Counts and limits that are zero.
        popcnt(x) e 0 => x e 0;
        max(x, y) e 0 => x | y e 0;
        x | y e x => y & ~x e 0;
    }

    // Equality that is an order.
    for (e, o) in [(==, <), (!=, >=)] {
        x >> C e 0 if C < |x| => x o 1 << C;
        clz(x) e 0 => x o.s 0;
        x / y e 0 => x o y;
    }

    sub_sat(x, y) == 0 => x <= y;
    sub_sat(x, y) != 0 => y < x;

    // Order of leading zeros is order of the numbers.
    C < clz(x) if C < |x| => x < 1 << |x| - 1 - C;
    clz(x) < C if 0 < C, C < |x| => -1 >> C < x;

    // One bit compared with zero or itself.
    for (e, not) in [(==, !=), (!=, ==)] {
        x & C e C if pow2(C) => x & C not 0;
        ctz(x) e 0 => x & 1 not 0;
    }

    x & C == 0 if C == sign(x) => 0 <=s x;
    x & C != 0 if C == sign(x) => x <s 0;

    // Order after arithmetic that does not wrap.
    for (s, nw) in [(u, nuw), (s, nsw)] {
        for o in [<s, <=s] {
            x +nw z o y +nw z => x o y;
        }
    }

    x +nsw C <s D if 1 < |x|, C != -C, add_sat.s(D, -C) == D - C => x <s D - C;
    x +nuw C < D if C <= D => x < D - C;
    x *nuw C < y *nuw C if C != 0 => x < y;
    x <<nuw z < y <<nuw z => x < y;

    // Order of a sum or difference tells whether it wrapped.
    x + y < x => ~x < y;
    x < x - y => x < y;
    x -nsw y <s 0 => x <s y;

    // Complements turn the order around.
    for s in [u, s] {
        ~x <s ~y => y <s x;
    }

    // Results that are never above or below an operand.
    for low in [
        x & y, x >> y, x / y, x % y, min(x, y), sub_sat(x, y), mulhi(x, y), popcnt(x),
    ] {
        low <= x => 1;
        x < low => 0;
        max(x, low) => x;
        sub_sat(low, x) => 0;
    }

    for high in [x | y, max(x, y), add_sat(x, y)] {
        x <= high => 1;
        high < x => 0;
        min(x, high) => x;
        sub_sat(x, high) => 0;
    }

    min.s(x, y) <=s x => 1;
    x <=s max.s(x, y) => 1;
    x <s min.s(x, y) => 0;
    max.s(x, y) <s x => 0;
    x % y < y => 1;

    // Equality with an operand.
    for s in [u, s] {
        min.s(x, y) == x => x <=s y;
        max.s(x, y) == x => y <=s x;
    }

    // Logic between comparisons of the same values.
    x == y && x != y => 0;
    x == y || x != y => 1;

    for s in [u, s] {
        x <=s y && y <=s x => x == y;
        x <s y || y <s x => x != y;
        x <s y || x == y => x <=s y;
        x <=s y && x != y => x <s y;
        x <s y && y <s x => 0;
        x <=s y || y <=s x => 1;
        x <s y && x != y => x <s y;
        x <s y && x == y => 0;
        x <s y || x != y => x != y;

        // Bounds that hold for several values.
        x <s y && x <s z => x <s min.s(y, z);
        x <s z && y <s z => max.s(x, y) <s z;
        x <s y || x <s z => x <s max.s(y, z);
        x <s z || y <s z => min.s(x, y) <s z;
    }

    // The same comparison of two values with zero.
    x == 0 && y == 0 if |x| == |y| => x | y == 0;
    x != 0 || y != 0 if |x| == |y| => x | y != 0;
    0 <=s x && 0 <=s y if |x| == |y| => 0 <=s x | y;
    x <s 0 || y <s 0 if |x| == |y| => x | y <s 0;

    // Bounds from both sides.
    0 <=s x && x <s y if 0 <=s y => x < y;
    -1 <s x && x <s y if 0 <=s y => x < y;
    x <s 0 || y <=s x if 0 <=s y => y <= x;
    x <s 0 || y <s x if 0 <=s y => y < x;

    for s in [u, s] {
        C <=s x && x <s D if C <s D => x - C < D - C;
        C <s x && x <s D if C <s D => x - (C + 1) < D - (C + 1);
    }
}
