//! Choices, minimum, maximum and saturation.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Choices between integers, and what they often stand for.
    pub static SELECT;

    // Known conditions and equal choices.
    select_true { select(1, x, y) => x }
    select_false { select(0, x, y) => y }
    select_same { select(c, x, x) => x }
    select_not { select(xor(c, 1), x, y) => select(c, y, x) }

    // Between Booleans, a choice is logic. The other operand is only evaluated where
    // it is chosen, so it must be free of poison, which loads and comparisons are.
    select_bool { select(c, 1, 0) if [bits(root) == 1] => c }
    select_bool_not { select(c, 0, 1) if [bits(root) == 1] => xor(c, 1) }

    // Nested choices on the same condition.
    select_select_then { select(c, select(c, x, y), z) => select(c, x, z) }
    select_select_else { select(c, x, select(c, y, z)) => select(c, x, z) }
    select_and { select(c, select(d, x, y), y) => select(select(c, d, 0), x, y) }

    // Conditions on equality.
    select_eq { select(eq(x, y), x, y) => y }
    select_ne { select(ne(x, y), x, y) => x }
    select_eq_flip { select(eq(x, y), y, x) => x }
    select_ne_flip { select(ne(x, y), y, x) => y }
    select_eq_zero_mul { select(eq(x, 0), 0, mul(x, y)) => mul(x, y) }

    // An operation on one arm moves out if the other is neutral for it.
    select_add { select(c, add(x, y), x) => add(x, select(c, y, 0)) }
    select_sub { select(c, sub(x, y), x) => sub(x, select(c, y, 0)) }
    select_or { select(c, or(x, y), x) => or(x, select(c, y, 0)) }
    select_xor { select(c, xor(x, y), x) => xor(x, select(c, y, 0)) }
    select_and_ones { select(c, and(x, y), x) => and(x, select(c, y, -1)) }
    select_adds { select(c, add(x, y), add(x, z)) => add(x, select(c, y, z)) }
    select_muls { select(c, mul(x, y), mul(x, z)) => mul(x, select(c, y, z)) }

    // Choices that are a minimum or maximum.
    select_umin { select(ult(x, y), x, y) => umin(x, y) }
    select_umin_le { select(ule(x, y), x, y) => umin(x, y) }
    select_umax { select(ult(x, y), y, x) => umax(x, y) }
    select_umax_le { select(ule(x, y), y, x) => umax(x, y) }
    select_smin { select(slt(x, y), x, y) => smin(x, y) }
    select_smin_le { select(sle(x, y), x, y) => smin(x, y) }
    select_smax { select(slt(x, y), y, x) => smax(x, y) }
    select_smax_le { select(sle(x, y), y, x) => smax(x, y) }

    // Minimum and maximum of a value and itself, or a limit of the type.
    umin_self { umin(x, x) => x }
    umax_self { umax(x, x) => x }
    smin_self { smin(x, x) => x }
    smax_self { smax(x, x) => x }
    umin_zero { umin(x, 0) => 0 }
    umin_ones { umin(x, -1) => x }
    umax_zero { umax(x, 0) => x }
    umax_ones { umax(x, -1) => -1 }

    // Minimum and maximum of values whose order or sign is known.
    umin_known { umin(x, y) if [ule(x, y)] => x }
    umax_known { umax(x, y) if [ule(x, y)] => y }
    smin_known { smin(x, y) if [sle(x, y)] => x }
    smax_known { smax(x, y) if [sle(x, y)] => y }
    smin_nonneg { smin(x, y) if [sle(0, x), sle(0, y)] => umin(x, y) }
    smax_nonneg { smax(x, y) if [sle(0, x), sle(0, y)] => umax(x, y) }

    // Constants gather at the end.
    umin_umin { umin(umin(x, #c), #d) => umin(x, umin(#c, #d)) }
    umax_umax { umax(umax(x, #c), #d) => umax(x, umax(#c, #d)) }
    smin_smin { smin(smin(x, #c), #d) => smin(x, smin(#c, #d)) }
    smax_smax { smax(smax(x, #c), #d) => smax(x, smax(#c, #d)) }

    // Absorption.
    umin_absorb { umin(x, umin(x, y)) => umin(x, y) }
    umax_absorb { umax(x, umax(x, y)) => umax(x, y) }
    smin_absorb { smin(x, smin(x, y)) => smin(x, y) }
    smax_absorb { smax(x, smax(x, y)) => smax(x, y) }
    umin_umax { umin(x, umax(x, y)) => x }
    umax_umin { umax(x, umin(x, y)) => x }
    smin_smax { smin(x, smax(x, y)) => x }
    smax_smin { smax(x, smin(x, y)) => x }

    // Limits that exclude each other.
    smin_smax_const { smin(smax(x, #c), #d) if [sle(#d, #c)] => #d }
    smax_smin_const { smax(smin(x, #c), #d) if [sle(#c, #d)] => #d }
    umin_umax_const { umin(umax(x, #c), #d) if [ule(#d, #c)] => #d }
    umax_umin_const { umax(umin(x, #c), #d) if [ule(#c, #d)] => #d }

    // Common operands.
    umin_factor { umax(umin(x, y), umin(x, z)) => umin(x, umax(y, z)) }
    umax_factor { umin(umax(x, y), umax(x, z)) => umax(x, umin(y, z)) }
    umin_plus_umax { add(umin(x, y), umax(x, y)) => add(x, y) }
    smin_plus_smax { add(smin(x, y), smax(x, y)) => add(x, y) }

    // Complements and sums of a common value move out.
    umin_not { umin(xor(x, -1), xor(y, -1)) => xor(umax(x, y), -1) }
    umax_not { umax(xor(x, -1), xor(y, -1)) => xor(umin(x, y), -1) }
    smin_not { smin(xor(x, -1), xor(y, -1)) => xor(smax(x, y), -1) }
    smax_not { smax(xor(x, -1), xor(y, -1)) => xor(smin(x, y), -1) }
    umin_add { umin(add.nuw(x, z), add.nuw(y, z)) => add(umin(x, y), z) }
    smin_add { smin(add.nsw(x, z), add.nsw(y, z)) => add(smin(x, y), z) }
    smax_add { smax(add.nsw(x, z), add.nsw(y, z)) => add(smax(x, y), z) }

    // Saturation with zero, a limit, or itself.
    usub_sat_zero { usub_sat(x, 0) => x }
    zero_usub_sat { usub_sat(0, x) => 0 }
    usub_sat_self { usub_sat(x, x) => 0 }
    uadd_sat_zero { uadd_sat(x, 0) => x }
    uadd_sat_ones { uadd_sat(x, -1) => -1 }
    sadd_sat_zero { sadd_sat(x, 0) => x }
    ssub_sat_zero { ssub_sat(x, 0) => x }
    ssub_sat_self { ssub_sat(x, x) => 0 }

    // Saturation that never or always happens.
    usub_sat_known { usub_sat(x, y) if [ule(y, x)] => sub(x, y) }
    usub_sat_less { usub_sat(x, y) if [ule(x, y)] => 0 }
    uadd_sat_known { uadd_sat(x, y) if [ule(x, xor(y, -1))] => add(x, y) }

    // Constants of saturated sums gather at the end.
    uadd_sat_uadd_sat { uadd_sat(uadd_sat(x, #c), #d) => uadd_sat(x, uadd_sat(#c, #d)) }
    usub_sat_usub_sat { usub_sat(usub_sat(x, #c), #d) => usub_sat(x, uadd_sat(#c, #d)) }

    // Differences that stop at zero.
    umax_minus { sub(umax(x, y), y) => usub_sat(x, y) }
    minus_umin { sub(x, umin(x, y)) => usub_sat(x, y) }
    select_usub_sat { select(ult(y, x), sub(x, y), 0) => usub_sat(x, y) }
    select_usub_sat_le { select(ule(y, x), sub(x, y), 0) => usub_sat(x, y) }
    select_usub_sat_not { select(ult(x, y), 0, sub(x, y)) => usub_sat(x, y) }

    // Sums and differences with a saturated difference.
    usub_sat_plus { add(usub_sat(x, y), y) => umax(x, y) }
    minus_usub_sat { sub(x, usub_sat(x, y)) => umin(x, y) }

    // Absolute value and sign.
    abs_neg { smax(sub(0, x), sub(0, sub(0, x))) => smax(x, sub(0, x)) }
    select_abs { select(slt(x, 0), sub(0, x), x) => smax(x, sub(0, x)) }
    select_abs_ge { select(slt(-1, x), x, sub(0, x)) => smax(x, sub(0, x)) }
    select_abs_le { select(sle(0, x), x, sub(0, x)) => smax(x, sub(0, x)) }

    select_sign {
        select(slt(x, 0), -1, 0)
        if [bits(x) == bits(root)]
        => ashr(x, sub(bits(x), 1))
    }
}
