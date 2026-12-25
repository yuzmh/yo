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

    // Nested choices on the same condition.
    c ? (c ? x : y) : z => c ? x : z;
    c ? x : (c ? y : z) => c ? x : z;
    c ? (d ? x : y) : y => (c ? d : 0) ? x : y;

    // Conditions on equality.
    x == y ? x : y => y;
    x != y ? x : y => x;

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
            // Values whose order is known, as with the limits of the type, or that are
            // the same.
            min(x, x) => x;
            min(x, y) if x o y => x;

            // Common operands and complements move out.
            max(min(x, y), min(x, z)) => min(x, max(y, z));
            min(~x, ~y) => ~max(x, y);
        }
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

    // Saturation that never or always happens.
    for s in [u, s] {
        sub_sat.s(x, x) => 0;
    }

    sub_sat(x, y) if y <= x => x - y;
    add_sat(x, y) if x <= ~y => x + y;
    C < x ? -1 : x + D if C == ~D => add_sat(x, D);

    for o in [<, <=] {
        y o x ? x - y : 0 => sub_sat(x, y);
        x o y ? 0 : x - y => sub_sat(x, y);
    }

    // Absolute value.
    x <s 0 ? -x : x => max.s(x, -s x);
    -1 <s x ? x : -x => max.s(x, -s x);
}
