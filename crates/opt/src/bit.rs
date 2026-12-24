//! Boolean algebra, masks, shifts and bit counts.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Boolean algebra on words.
    pub static BIT;

    let pow2(c) = popcnt(c) == 1;

    // Neutral operands, and a value with itself.
    x & -1 => x;
    x & x => x;
    x | 0 => x;
    x | x => x;
    x ^ 0 => x;
    x ^ x => 0;

    // Complements and absorption.
    (x ^ C) ^ D => x ^ (C ^ D);
    x & ~x => 0;
    x | ~x => -1;
    x & (x ^ y) => x & ~y;
    x | (x ^ y) => x | y;

    for (a, o) in [(&, |), (|, &)] {
        x a (x o y) => x;
        x a (x a y) => x a y;
        x a (~x o y) => x a y;
        ~x a ~y => ~(x o y);
        ~(~x a y) => x o ~y;
        (x a y) o (x a z) => x a (y o z);
        (x a C) a D => x a (C a D);
        (x a C) a y => (x a y) a C;
    }

    // Exclusive or cancels, or becomes a mask.
    x ^ (x ^ y) => y;
    (x ^ y) ^ (x ^ z) => y ^ z;
    (x ^ C) ^ y => (x ^ y) ^ C;
    x ^ (x & y) => x & ~y;
    x ^ (x | y) => y & ~x;
    (x & y) ^ (x & z) => x & (y ^ z);
    (x | y) ^ (x | z) => (y ^ z) & ~x;

    // Logic, sums and differences of the same values.
    (x & y) ^ (x | y) => x ^ y;
    (x & y) | (x ^ y) => x | y;
    (x & y) ^ (x ^ y) => x | y;
    (x | y) & ~(x & y) => x ^ y;
    (x | y) - (x & y) => x ^ y;
    (x & y) + (x | y) => x +us y;
    (x ^ y) + (x & y) => x | y;
    (x ^ y) + ((x & y) << 1) => x +us y;
    (x + y) - (x & y) => x | y;
    (x + y) - (x | y) => x & y;
    (x | y) - (x ^ y) => x & y;

    // Unions and intersections with a complement.
    x & ~y | y & ~x => x ^ y;
    x & y | ~(x | y) => ~(x ^ y);
    x & y | x & ~y => x;
    (x | y) & (x | ~y) => x;

    // Consensus, majority and the bitwise choice.
    x & y | ~x & z | y & z => x & y | ~x & z;
    x & y | x & z | y & z => x & (y | z) | y & z;
    x & y | ~x & z => (y ^ z) & x ^ z;

    // Masks move inwards, or make a part vanish.
    (x | y) & z if y & z == 0 => x & z;
    (x | C) & D => x & D | C & D;
    (x & C) | D if C | D == -1 => x | D;
    (x ^ C) & D if C & D == 0 => x & D;

    // Masks that known bits decide.
    x & y if x | ~y == -1 => y;
    x | y if ~x & y == 0 => x;

    // The lower bits of sums and products.
    (x + C) & D if clz(D) != 0, C & (1 << |x| - clz(D)) - 1 == 0 => x & D;
    -x & 1 => x & 1;
    x * C & 1 if C & 1 == 1 => x & 1;
    x * x & 1 => x & 1;
    x * x & 2 if 1 < |x| => 0;

    // Sums without carries, in the form that addresses like.
    x ^ C if 1 < |x|, C == 1 << |x| - 1 => x + C;
    x + C if x & C == 0 => x |disjoint C;
    x ^ y if x & y == 0 => x |disjoint y;
}

rules! {
    use crate::lang;
    /// Shifts, rotations and counts of bits.
    pub static SHIFT;

    // Shifts by zero, and of ones.
    for o in [<<, >>, >>s] {
        x o 0 => x;
    }

    -1 >>s x => -1;

    // Two shifts in the same direction.
    for (o, end) in [(<<us, 0), (>>, 0), (>>s, x >>s |x| - 1)] {
        x o C o D if C < |x|, D < |x|, C < |x| - D => x o C + D;
        x o C o D if C < |x|, D < |x|, C >= |x| - D => end;
    }

    // Arithmetic shifts that need no sign.
    (x >>s y) >> C if C == |x| - 1 => x >> C;
    x >>s y if 0 <=s x => x >> y;

    // Shifts back and forth by the same distance leave a mask.
    x >> C << C => x & -1 << C;
    x >>s C << C => x & -1 << C;
    x << C >> C => x & -1 >> C;
    x <<nuw y >> y => x;
    x <<nsw y >>s y => x;
    x >>exact y << y => x;

    // Shifts back and forth by different distances.
    x >> C << D if C < |x|, D < C => (x >> C - D) & -1 << D;
    x >> C << D if D < |x|, C < D => (x <<us D - C) & -1 << D;
    x << C >> D if C < |x|, D < C => (x <<us C - D) & -1 >> D;
    x << C >> D if D < |x|, C < D => (x >> D - C) & -1 >> D;

    // Logic with a constant moves out of shifts, where masks meet.
    for o in [&, |, ^] {
        (x o C) >> D if D < |x| => (x >> D) o (C >> D);
        (x >> z) o (y >> z) => (x o y) >> z;
        (x << z) o (y << z) => (x o y) <<us z;
    }

    for (o, s) in [(&, <<), (|, <<u), (^, <<)] {
        (x o C) << D if D < |x| => (x s D) o (C s D);
    }

    (x + C) << D if D < |x| => (x <<u D) +u (C << D);

    // Rotations.
    x << C | y >> D if C != 0, C < |x|, D == |x| - C => fshl(x, y, C);
    x << z | y >> C - z if C == |x| => fshl(x, y, z);
    x << (z & C) | x >> (-z & C) if C == |x| - 1, popcnt(|x|) == 1 => fshl(x, x, z);
    fshl(x, y, 0) => x;

    let turn(x, n) = fshl(x, x, n);

    turn(turn(x, C), D) if C < |x|, D < |x|, C < |x| - D => turn(x, C + D);
    turn(turn(x, C), D) if C < |x|, D < |x|, C >= |x| - D => turn(x, C - (|x| - D));

    for o in [&, |, ^] {
        turn(x, z) o turn(y, z) => turn(x o y, z);
        bitrev(x) o bitrev(y) => bitrev(x o y);
    }

    // Reversals.
    bitrev(bitrev(x)) => x;
    ctz(bitrev(x)) => clz(x);
    clz(bitrev(x)) => ctz(x);

    // Numbers of ones.
    popcnt(bitrev(x)) => popcnt(x);
    popcnt(turn(x, y)) => popcnt(x);
    popcnt(x & y) + popcnt(x & ~y) => popcnt(x);
    popcnt(x & y) + popcnt(x | y) => popcnt(x) +u popcnt(y);
    popcnt(x) + popcnt(~x) => |x|;
    popcnt(~x & x + -1) => ctz(x);
    popcnt(x) if x <= 1 => x;

    // Trailing zeros.
    ctz(-x) => ctz(x);
    ctz(x & -x) => ctz(x);
}
