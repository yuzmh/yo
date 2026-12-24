//! Choices, minimum, maximum and saturation.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Choices between integers, and what they often stand for.
    pub static SEL;

    // Known conditions and equal choices.
    1 ? x : y => x;
    0 ? x : y => y;
    c ? x : x => x;
    !c ? x : y => c ? y : x;
    c ? c : x => c ? 1 : x;
    c ? x : c => c ? x : 0;

    // Between Booleans, a choice is logic. The other operand is only evaluated where
    // it is chosen, so it must be free of poison, which loads and comparisons are.
    c ? 1 : 0 if |root| == 1 => c;
    c ? 0 : 1 if |root| == 1 => !c;

    // Nested choices on the same condition.
    c ? (c ? x : y) : z => c ? x : z;
    c ? x : (c ? y : z) => c ? x : z;
    c ? (d ? x : y) : y => (c ? d : 0) ? x : y;

    // Conditions on equality.
    x == y ? x : y => y;
    x != y ? x : y => x;
    x == 0 ? 0 : x * y => x *us y;

    // An operation on one arm moves out if the other is neutral for it.
    for (o, id) in [(+us, 0), (-us, 0), (|, 0), (^, 0), (&, -1)] {
        c ? x o y : x => x o (c ? y : id);
    }

    for o in [+us, *us] {
        c ? x o y : x o z => x o (c ? y : z);
    }

    for s in [u, s] {
        // Choices that are a minimum or maximum.
        for o in [<, <=] {
            x o.s y ? x : y => min.s(x, y);
            x o.s y ? y : x => max.s(x, y);
        }

        for (min, max, o) in [(min.s, max.s, <=s), (max.s, min.s, >=s)] {
            // Values whose order is known, or that are the same.
            min(x, x) => x;
            min(x, y) if x o y => x;

            // Constants gather at the end.
            min(min(x, C), D) => min(x, min(C, D));

            // Absorption, and limits that exclude each other.
            min(x, min(x, y)) => min(x, y);
            min(max(x, C), D) if D o C => D;

            // Common operands and complements move out.
            max(min(x, y), min(x, z)) => min(x, max(y, z));
            min(~x, ~y) => ~max(x, y);
        }

        min.s(x, y) + max.s(x, y) => x +us y;
    }

    // The same without sign is among the comparisons.
    min.s(x, max.s(x, y)) => x;
    max.s(x, min.s(x, y)) => x;

    // Order without sign, where both signs are known.
    for min in [min, max] {
        min.s(x, y) if 0 <=s x, 0 <=s y => min(x, y);
        min(x +nuw z, y +nuw z) => min(x, y) +us z;
        min.s(x +nsw z, y +nsw z) => min.s(x, y) +us z;
    }

    // The limits of the type.
    min(x, -1) => x;
    max(x, 0) => x;

    // Saturation with zero, and that never or always happens.
    for s in [u, s] {
        add_sat.s(x, 0) => x;
        sub_sat.s(x, 0) => x;
        sub_sat.s(x, x) => 0;
    }

    sub_sat(x, y) if y <= x => x - y;
    sub_sat(x, y) if x <= y => 0;
    add_sat(x, y) if x <= ~y => x + y;
    ~x < y ? -1 : x + y => add_sat(x, y);
    C < x ? -1 : x + D if C == ~D => add_sat(x, D);

    // Constants of saturated sums gather at the end.
    add_sat(add_sat(x, C), D) => add_sat(x, add_sat(C, D));
    sub_sat(sub_sat(x, C), D) => sub_sat(x, add_sat(C, D));

    // Differences that stop at zero.
    max(x, y) - y => sub_sat(x, y);
    x - min(x, y) => sub_sat(x, y);

    for o in [<, <=] {
        y o x ? x - y : 0 => sub_sat(x, y);
        x o y ? 0 : x - y => sub_sat(x, y);
    }

    // Sums and differences with a saturated difference.
    sub_sat(x, y) + y => max(x, y);
    x - sub_sat(x, y) => min(x, y);

    // Absolute value and sign.
    max.s(-x, --x) => max.s(x, -us x);
    x <s 0 ? -x : x => max.s(x, -s x);
    -1 <s x ? x : -x => max.s(x, -s x);
    0 <=s x ? x : -x => max.s(x, -s x);
    x <s 0 ? -1 : 0 if |x| == |root| => x >>s |x| - 1;
}
