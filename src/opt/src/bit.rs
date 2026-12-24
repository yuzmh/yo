//! Boolean algebra, masks, shifts and bit counts.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Boolean algebra on words.
    pub static BIT;

    // Neutral and absorbing operands.
    and_zero { and(x, 0) => 0 }
    and_ones { and(x, -1) => x }
    and_self { and(x, x) => x }
    or_zero { or(x, 0) => x }
    or_ones { or(x, -1) => -1 }
    or_self { or(x, x) => x }
    xor_zero { xor(x, 0) => x }
    xor_self { xor(x, x) => 0 }

    // Complements and absorption.
    not_not { xor(xor(x, #c), #d) => xor(x, xor(#c, #d)) }
    and_not_self { and(x, xor(x, -1)) => 0 }
    or_not_self { or(x, xor(x, -1)) => -1 }
    and_or { and(x, or(x, y)) => x }
    or_and { or(x, and(x, y)) => x }
    and_not_or { and(x, or(xor(x, -1), y)) => and(x, y) }
    or_not_and { or(x, and(xor(x, -1), y)) => or(x, y) }
    and_xor { and(x, xor(x, y)) => and(x, xor(y, -1)) }
    or_xor { or(x, xor(x, y)) => or(x, y) }

    // De Morgan.
    demorgan_and { and(xor(x, -1), xor(y, -1)) => xor(or(x, y), -1) }
    demorgan_or { or(xor(x, -1), xor(y, -1)) => xor(and(x, y), -1) }
    not_and_not { xor(and(xor(x, -1), y), -1) => or(x, xor(y, -1)) }
    not_or_not { xor(or(xor(x, -1), y), -1) => and(x, xor(y, -1)) }

    // Repeated operands.
    and_and_self { and(x, and(x, y)) => and(x, y) }
    or_or_self { or(x, or(x, y)) => or(x, y) }

    // Exclusive or cancels, or becomes a mask.
    xor_xor { xor(x, xor(x, y)) => y }
    xor_xors { xor(xor(x, y), xor(x, z)) => xor(y, z) }
    xor_not_out { xor(xor(x, #c), y) => xor(xor(x, y), #c) }
    xor_and { xor(x, and(x, y)) => and(x, xor(y, -1)) }
    xor_or { xor(x, or(x, y)) => and(y, xor(x, -1)) }

    // Logic of `and`, `or` and `xor` of the same values.
    xor_and_or { xor(and(x, y), or(x, y)) => xor(x, y) }
    or_and_xor { or(and(x, y), xor(x, y)) => or(x, y) }
    xor_and_xor { xor(and(x, y), xor(x, y)) => or(x, y) }
    and_or_nand { and(or(x, y), xor(and(x, y), -1)) => xor(x, y) }

    // Sums and differences of the same three.
    or_minus_and { sub(or(x, y), and(x, y)) => xor(x, y) }
    add_and_or { add(and(x, y), or(x, y)) => add(x, y) }
    add_xor_and { add(xor(x, y), and(x, y)) => or(x, y) }
    add_xor_and2 { add(xor(x, y), shl(and(x, y), 1)) => add(x, y) }
    sub_add_and { sub(add(x, y), and(x, y)) => or(x, y) }
    sub_add_or { sub(add(x, y), or(x, y)) => and(x, y) }
    sub_or_xor { sub(or(x, y), xor(x, y)) => and(x, y) }

    // Unions and intersections with a complement.
    or_andn_andn { or(and(x, xor(y, -1)), and(y, xor(x, -1))) => xor(x, y) }
    or_and_nor { or(and(x, y), xor(or(x, y), -1)) => xor(xor(x, y), -1) }
    or_and_andn { or(and(x, y), and(x, xor(y, -1))) => x }
    and_or_orn { and(or(x, y), or(x, xor(y, -1))) => x }

    // Common factors.
    factor_and_or { or(and(x, y), and(x, z)) => and(x, or(y, z)) }
    factor_or_and { and(or(x, y), or(x, z)) => or(x, and(y, z)) }
    factor_and_xor { xor(and(x, y), and(x, z)) => and(x, xor(y, z)) }
    factor_or_xor { xor(or(x, y), or(x, z)) => and(xor(y, z), xor(x, -1)) }

    // Consensus, majority and the bitwise choice.
    consensus {
        or(or(and(x, y), and(xor(x, -1), z)), and(y, z))
        => or(and(x, y), and(xor(x, -1), z))
    }

    majority { or(or(and(x, y), and(x, z)), and(y, z)) => or(and(x, or(y, z)), and(y, z)) }
    choose { or(and(x, y), and(xor(x, -1), z)) => xor(and(xor(y, z), x), z) }

    // Constants gather at the end.
    and_and { and(and(x, #c), #d) => and(x, and(#c, #d)) }
    or_or { or(or(x, #c), #d) => or(x, or(#c, #d)) }
    and_out { and(and(x, #c), y) => and(and(x, y), #c) }
    or_out { or(or(x, #c), y) => or(or(x, y), #c) }

    // Masks move inwards, or make a part vanish.
    and_or_const { and(or(x, #c), #d) => or(and(x, #d), and(#c, #d)) }
    and_or_drop { and(or(x, #c), #d) if [eq(and(#c, #d), 0)] => and(x, #d) }
    or_and_const { or(and(x, #c), #d) if [eq(or(#c, #d), -1)] => or(x, #d) }
    or_and_cover { or(and(x, #c), and(x, #d)) => and(x, or(#c, #d)) }
    xor_and_const { and(xor(x, #c), #d) if [eq(and(#c, #d), 0)] => and(x, #d) }

    // Masks that known bits decide.
    and_known { and(x, y) if [eq(or(x, xor(y, -1)), -1)] => y }
    and_useless { and(x, #c) if [eq(and(x, xor(#c, -1)), 0)] => x }
    or_useless { or(x, #c) if [eq(and(xor(x, -1), #c), 0)] => x }
    and_apart { and(x, y) if [eq(and(x, y), 0)] => 0 }

    // The lower bits of sums and products.
    and_add_high {
        and(add(x, #c), #d)
        if [eq(and(#c, sub(shl(1, sub(bits(x), clz(#d))), 1)), 0), ne(clz(#d), 0)]
        => and(x, #d)
    }

    and_neg_one { and(sub(0, x), 1) => and(x, 1) }
    and_mul_odd { and(mul(x, #c), 1) if [eq(and(#c, 1), 1)] => and(x, 1) }
    and_square { and(mul(x, x), 1) => and(x, 1) }
    and_square2 { and(mul(x, x), 2) if [ult(1, bits(x))] => 0 }

    // Sums without carries, in the form that addresses like.
    xor_sign { xor(x, #c) if [eq(#c, shl(1, sub(bits(x), 1))), ult(1, bits(x))] => add(x, #c) }
    add_to_or { add(x, #c) if [eq(and(x, #c), 0)] => or.disjoint(x, #c) }
    xor_to_or { xor(x, y) if [eq(and(x, y), 0)] => or.disjoint(x, y) }

    // Clears the lowest one.
    and_minus_low { sub(x, and(x, sub(0, x))) => and(x, add(x, -1)) }
}

rules! {
    use crate::lang;
    /// Shifts, rotations and counts of bits.
    pub static SHIFT;

    // Shifts by zero, and of zeros and ones.
    shl_zero { shl(x, 0) => x }
    lshr_zero { lshr(x, 0) => x }
    ashr_zero { ashr(x, 0) => x }
    zero_shl { shl(0, x) => 0 }
    zero_lshr { lshr(0, x) => 0 }
    zero_ashr { ashr(0, x) => 0 }
    ones_ashr { ashr(-1, x) => -1 }

    // Two shifts in the same direction.
    shl_shl {
        shl(shl(x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, bits(x)), ult(#c, sub(bits(x), #d))]
        => shl(x, add(#c, #d))
    }

    shl_shl_out {
        shl(shl(x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, bits(x)), ule(sub(bits(x), #d), #c)]
        => 0
    }

    lshr_lshr {
        lshr(lshr(x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, bits(x)), ult(#c, sub(bits(x), #d))]
        => lshr(x, add(#c, #d))
    }

    lshr_lshr_out {
        lshr(lshr(x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, bits(x)), ule(sub(bits(x), #d), #c)]
        => 0
    }

    ashr_ashr {
        ashr(ashr(x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, bits(x)), ult(#c, sub(bits(x), #d))]
        => ashr(x, add(#c, #d))
    }

    ashr_ashr_out {
        ashr(ashr(x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, bits(x)), ule(sub(bits(x), #d), #c)]
        => ashr(x, sub(bits(x), 1))
    }

    // Arithmetic shifts that need no sign.
    ashr_lshr_sign { lshr(ashr(x, y), #c) if [eq(#c, sub(bits(x), 1))] => lshr(x, #c) }
    ashr_nonneg { ashr(x, y) if [sle(0, x)] => lshr(x, y) }

    // Shifts back and forth by the same distance leave a mask.
    shl_lshr { shl(lshr(x, #c), #c) => and(x, shl(-1, #c)) }
    shl_ashr { shl(ashr(x, #c), #c) => and(x, shl(-1, #c)) }
    lshr_shl { lshr(shl(x, #c), #c) => and(x, lshr(-1, #c)) }
    lshr_shl_nuw { lshr(shl.nuw(x, y), y) => x }
    ashr_shl_nsw { ashr(shl.nsw(x, y), y) => x }
    shl_lshr_exact { shl(lshr.exact(x, y), y) => x }

    // Shifts back and forth by different distances.
    shl_lshr_less {
        shl(lshr(x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, #c)]
        => and(lshr(x, sub(#c, #d)), shl(-1, #d))
    }

    shl_lshr_more {
        shl(lshr(x, #c), #d)
        if [ult(#d, bits(x)), ult(#c, #d)]
        => and(shl(x, sub(#d, #c)), shl(-1, #d))
    }

    lshr_shl_less {
        lshr(shl(x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, #c)]
        => and(shl(x, sub(#c, #d)), lshr(-1, #d))
    }

    lshr_shl_more {
        lshr(shl(x, #c), #d)
        if [ult(#d, bits(x)), ult(#c, #d)]
        => and(lshr(x, sub(#d, #c)), lshr(-1, #d))
    }

    // Logic with a constant moves out of shifts, where masks meet.
    lshr_and { lshr(and(x, #c), #d) if [ult(#d, bits(x))] => and(lshr(x, #d), lshr(#c, #d)) }
    shl_and { shl(and(x, #c), #d) if [ult(#d, bits(x))] => and(shl(x, #d), shl(#c, #d)) }
    shl_or { shl(or(x, #c), #d) if [ult(#d, bits(x))] => or(shl(x, #d), shl(#c, #d)) }
    lshr_or { lshr(or(x, #c), #d) if [ult(#d, bits(x))] => or(lshr(x, #d), lshr(#c, #d)) }
    shl_xor { shl(xor(x, #c), #d) if [ult(#d, bits(x))] => xor(shl(x, #d), shl(#c, #d)) }
    lshr_xor { lshr(xor(x, #c), #d) if [ult(#d, bits(x))] => xor(lshr(x, #d), lshr(#c, #d)) }
    shl_add { shl(add(x, #c), #d) if [ult(#d, bits(x))] => add(shl(x, #d), shl(#c, #d)) }

    // Logic of values shifted alike.
    shifts_and { and(shl(x, z), shl(y, z)) => shl(and(x, y), z) }
    shifts_or { or(shl(x, z), shl(y, z)) => shl(or(x, y), z) }
    shifts_xor { xor(shl(x, z), shl(y, z)) => shl(xor(x, y), z) }
    shifts_and_r { and(lshr(x, z), lshr(y, z)) => lshr(and(x, y), z) }
    shifts_or_r { or(lshr(x, z), lshr(y, z)) => lshr(or(x, y), z) }
    shifts_xor_r { xor(lshr(x, z), lshr(y, z)) => lshr(xor(x, y), z) }

    // Rotations.
    rotate {
        or(shl(x, #c), lshr(x, #d))
        if [ne(#c, 0), ult(#c, bits(x)), eq(#d, sub(bits(x), #c))]
        => fshl(x, x, #c)
    }

    funnel {
        or(shl(x, #c), lshr(y, #d))
        if [ne(#c, 0), ult(#c, bits(x)), eq(#d, sub(bits(x), #c))]
        => fshl(x, y, #c)
    }

    fshl_zero { fshl(x, y, 0) => x }

    fshl_fshl {
        fshl(fshl(x, x, #c), fshl(x, x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, bits(x)), ult(#c, sub(bits(x), #d))]
        => fshl(x, x, add(#c, #d))
    }

    fshl_fshl_wrap {
        fshl(fshl(x, x, #c), fshl(x, x, #c), #d)
        if [ult(#c, bits(x)), ult(#d, bits(x)), ule(sub(bits(x), #d), #c)]
        => fshl(x, x, sub(#c, sub(bits(x), #d)))
    }

    // Logic of values rotated alike.
    rotate_and { and(fshl(x, x, z), fshl(y, y, z)) => fshl(and(x, y), and(x, y), z) }
    rotate_xor { xor(fshl(x, x, z), fshl(y, y, z)) => fshl(xor(x, y), xor(x, y), z) }

    // Reversals.
    bitrev_bitrev { bitrev(bitrev(x)) => x }
    bitrev_and { and(bitrev(x), bitrev(y)) => bitrev(and(x, y)) }
    bitrev_or { or(bitrev(x), bitrev(y)) => bitrev(or(x, y)) }
    bitrev_xor { xor(bitrev(x), bitrev(y)) => bitrev(xor(x, y)) }

    // Numbers of ones.
    popcnt_bitrev { popcnt(bitrev(x)) => popcnt(x) }
    popcnt_rotate { popcnt(fshl(x, x, y)) => popcnt(x) }
    popcnt_split { add(popcnt(and(x, y)), popcnt(and(x, xor(y, -1)))) => popcnt(x) }
    popcnt_union { add(popcnt(and(x, y)), popcnt(or(x, y))) => add(popcnt(x), popcnt(y)) }
    popcnt_not_add { add(popcnt(x), popcnt(xor(x, -1))) => bits(x) }

    // Zeros at either end.
    ctz_bitrev { ctz(bitrev(x)) => clz(x) }
    clz_bitrev { clz(bitrev(x)) => ctz(x) }
    ctz_neg { ctz(sub(0, x)) => ctz(x) }
    ctz_low { ctz(and(x, sub(0, x))) => ctz(x) }

    // Counts that are simpler as another one.
    popcnt_low { popcnt(and(xor(x, -1), add(x, -1))) => ctz(x) }
    popcnt_bool { popcnt(x) if [ule(x, 1)] => x }
}
