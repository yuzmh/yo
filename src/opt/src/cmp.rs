//! Comparisons of integers.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Equality, order, and the logic between them.
    pub static CMP;

    // A value and itself.
    eq_self { eq(x, x) => 1 }
    ne_self { ne(x, x) => 0 }
    ult_self { ult(x, x) => 0 }
    ule_self { ule(x, x) => 1 }
    slt_self { slt(x, x) => 0 }
    sle_self { sle(x, x) => 1 }

    // The complement of a comparison is a comparison.
    not_eq { xor(eq(x, y), 1) => ne(x, y) }
    not_ne { xor(ne(x, y), 1) => eq(x, y) }
    not_ult { xor(ult(x, y), 1) => ule(y, x) }
    not_ule { xor(ule(x, y), 1) => ult(y, x) }
    not_slt { xor(slt(x, y), 1) => sle(y, x) }
    not_sle { xor(sle(x, y), 1) => slt(y, x) }

    // Equality of Booleans.
    eq_bool_one { eq(x, 1) if [bits(x) == 1] => x }
    eq_bool_zero { eq(x, 0) if [bits(x) == 1] => xor(x, 1) }
    ne_bool_zero { ne(x, 0) if [bits(x) == 1] => x }
    ne_bool { ne(x, y) if [bits(x) == 1] => xor(x, y) }
    eq_bool { eq(x, y) if [bits(x) == 1] => xor(xor(x, y), 1) }

    // The limits of the type.
    ult_zero { ult(x, 0) => 0 }
    ule_zero { ule(x, 0) => eq(x, 0) }
    zero_ult { ult(0, x) => ne(x, 0) }
    zero_ule { ule(0, x) => 1 }
    ult_one { ult(x, 1) if [ult(1, bits(x))] => eq(x, 0) }
    one_ule { ule(1, x) if [ult(1, bits(x))] => ne(x, 0) }
    ule_ones { ule(x, -1) => 1 }
    ult_ones { ult(x, -1) => ne(x, -1) }
    ones_ule { ule(-1, x) => eq(x, -1) }

    // Constants prefer strict comparisons.
    ule_const { ule(x, #c) if [ne(#c, -1)] => ult(x, add(#c, 1)) }
    const_ule { ule(#c, x) if [ne(#c, 0)] => ult(sub(#c, 1), x) }

    sle_const {
        sle(x, #c)
        if [slt(#c, sub(lshr(-1, 1), 0)), ult(1, bits(x))]
        => slt(x, add(#c, 1))
    }

    const_sle {
        sle(#c, x)
        if [slt(add(shl(1, sub(bits(x), 1)), 0), #c), ult(1, bits(x))]
        => slt(sub(#c, 1), x)
    }

    // Order without sign, where both signs are known.
    slt_nonneg { slt(x, y) if [sle(0, x), sle(0, y)] => ult(x, y) }
    sle_nonneg { sle(x, y) if [sle(0, x), sle(0, y)] => ule(x, y) }

    // Equality of sums and differences.
    eq_add { eq(add(x, #c), #d) => eq(x, sub(#d, #c)) }
    ne_add { ne(add(x, #c), #d) => ne(x, sub(#d, #c)) }
    eq_add_same { eq(add(x, z), add(y, z)) => eq(x, y) }
    ne_add_same { ne(add(x, z), add(y, z)) => ne(x, y) }
    eq_add_self { eq(add(x, y), x) => eq(y, 0) }
    ne_add_self { ne(add(x, y), x) => ne(y, 0) }
    eq_sub_zero { eq(sub(x, y), 0) => eq(x, y) }
    ne_sub_zero { ne(sub(x, y), 0) => ne(x, y) }
    eq_sub_const { eq(sub(#c, x), #d) => eq(x, sub(#c, #d)) }
    ne_sub_const { ne(sub(#c, x), #d) => ne(x, sub(#c, #d)) }
    eq_sub_self { eq(sub(x, y), x) => eq(y, 0) }
    eq_neg { eq(sub(0, x), sub(0, y)) => eq(x, y) }

    // Equality of `xor`.
    eq_xor { eq(xor(x, #c), #d) => eq(x, xor(#c, #d)) }
    ne_xor { ne(xor(x, #c), #d) => ne(x, xor(#c, #d)) }
    eq_xor_zero { eq(xor(x, y), 0) => eq(x, y) }
    ne_xor_zero { ne(xor(x, y), 0) => ne(x, y) }
    eq_xor_same { eq(xor(x, z), xor(y, z)) => eq(x, y) }
    eq_xor_self { eq(xor(x, y), x) => eq(y, 0) }

    // Equality of products, reversals and shifts.
    eq_mul_odd { eq(mul(x, #c), 0) if [eq(and(#c, 1), 1)] => eq(x, 0) }
    ne_mul_odd { ne(mul(x, #c), 0) if [eq(and(#c, 1), 1)] => ne(x, 0) }
    eq_mul_nuw { eq(mul.nuw(x, #c), 0) if [ne(#c, 0)] => eq(x, 0) }
    eq_bitrev { eq(bitrev(x), bitrev(y)) => eq(x, y) }
    eq_shl_nuw { eq(shl.nuw(x, #c), 0) => eq(x, 0) }
    ne_shl_nuw { ne(shl.nuw(x, #c), 0) => ne(x, 0) }
    eq_lshr { eq(lshr(x, #c), 0) if [ult(#c, bits(x))] => ult(x, shl(1, #c)) }
    ne_lshr { ne(lshr(x, #c), 0) if [ult(#c, bits(x))] => ule(shl(1, #c), x) }

    // Logic compared with a constant.
    eq_or_zero { eq(or(x, y), 0) if [bits(x) == 1] => xor(or(x, y), 1) }
    eq_and_pow2 { eq(and(x, #c), #c) if [eq(popcnt(#c), 1)] => ne(and(x, #c), 0) }
    ne_and_pow2 { ne(and(x, #c), #c) if [eq(popcnt(#c), 1)] => eq(and(x, #c), 0) }
    eq_and_sign { eq(and(x, #c), 0) if [eq(#c, shl(1, sub(bits(x), 1)))] => sle(0, x) }
    ne_and_sign { ne(and(x, #c), 0) if [eq(#c, shl(1, sub(bits(x), 1)))] => slt(x, 0) }

    // Counts and quotients that are zero.
    eq_popcnt_zero { eq(popcnt(x), 0) => eq(x, 0) }
    ne_popcnt_zero { ne(popcnt(x), 0) => ne(x, 0) }
    eq_ctz_zero { eq(ctz(x), 0) => ne(and(x, 1), 0) }
    eq_clz_zero { eq(clz(x), 0) => slt(x, 0) }
    eq_udiv_zero { eq(udiv(x, y), 0) => ult(x, y) }
    eq_umax_zero { eq(umax(x, y), 0) => eq(or(x, y), 0) }

    // Order after arithmetic that does not wrap.
    ult_add_same { ult(add.nuw(x, z), add.nuw(y, z)) => ult(x, y) }
    ule_add_same { ule(add.nuw(x, z), add.nuw(y, z)) => ule(x, y) }
    slt_add_same { slt(add.nsw(x, z), add.nsw(y, z)) => slt(x, y) }
    sle_add_same { sle(add.nsw(x, z), add.nsw(y, z)) => sle(x, y) }

    slt_add_const {
        slt(add.nsw(x, #c), #d)
        if [ult(1, bits(x)), eq(sadd_sat(#d, sub(0, #c)), sub(#d, #c)), ne(#c, sub(0, #c))]
        => slt(x, sub(#d, #c))
    }

    ult_add_const { ult(add.nuw(x, #c), #d) if [ule(#c, #d)] => ult(x, sub(#d, #c)) }
    ult_mul_same { ult(mul.nuw(x, #c), mul.nuw(y, #c)) if [ne(#c, 0)] => ult(x, y) }
    ult_shl_same { ult(shl.nuw(x, z), shl.nuw(y, z)) => ult(x, y) }

    // Order of a sum or difference tells whether it wrapped.
    ult_add_wrap { ult(add(x, y), x) => ult(xor(x, -1), y) }
    ult_sub_wrap { ult(x, sub(x, y)) => ult(x, y) }
    slt_sub_zero { slt(sub.nsw(x, y), 0) => slt(x, y) }

    // Complements turn the order around.
    slt_not { slt(xor(x, -1), xor(y, -1)) => slt(y, x) }
    ult_not { ult(xor(x, -1), xor(y, -1)) => ult(y, x) }

    // Results that are never above or below an operand.
    ult_and { ult(x, and(x, y)) => 0 }
    ule_and { ule(and(x, y), x) => 1 }
    ule_or { ule(x, or(x, y)) => 1 }
    ult_or { ult(or(x, y), x) => 0 }
    ule_lshr { ule(lshr(x, y), x) => 1 }
    ule_udiv { ule(udiv(x, y), x) => 1 }
    ult_urem { ult(urem(x, y), y) => 1 }
    ule_urem { ule(urem(x, y), x) => 1 }
    ule_umin { ule(umin(x, y), x) => 1 }
    ule_umax { ule(x, umax(x, y)) => 1 }
    sle_smin { sle(smin(x, y), x) => 1 }
    sle_smax { sle(x, smax(x, y)) => 1 }
    ult_umin { ult(x, umin(x, y)) => 0 }
    ult_umax { ult(umax(x, y), x) => 0 }
    slt_smin { slt(x, smin(x, y)) => 0 }
    slt_smax { slt(smax(x, y), x) => 0 }

    // Equality with an operand.
    eq_umin { eq(umin(x, y), x) => ule(x, y) }
    eq_umax { eq(umax(x, y), x) => ule(y, x) }
    eq_smin { eq(smin(x, y), x) => sle(x, y) }
    eq_smax { eq(smax(x, y), x) => sle(y, x) }
    eq_or_self { eq(or(x, y), x) => eq(and(y, xor(x, -1)), 0) }

    // Logic between comparisons of the same values.
    and_eq_ne { and(eq(x, y), ne(x, y)) => 0 }
    or_eq_ne { or(eq(x, y), ne(x, y)) => 1 }
    and_ule_uge { and(ule(x, y), ule(y, x)) => eq(x, y) }
    and_sle_sge { and(sle(x, y), sle(y, x)) => eq(x, y) }
    or_ult_ugt { or(ult(x, y), ult(y, x)) => ne(x, y) }
    or_slt_sgt { or(slt(x, y), slt(y, x)) => ne(x, y) }
    or_ult_eq { or(ult(x, y), eq(x, y)) => ule(x, y) }
    or_slt_eq { or(slt(x, y), eq(x, y)) => sle(x, y) }
    and_ule_ne { and(ule(x, y), ne(x, y)) => ult(x, y) }
    and_sle_ne { and(sle(x, y), ne(x, y)) => slt(x, y) }
    and_ult_ugt { and(ult(x, y), ult(y, x)) => 0 }
    and_slt_sgt { and(slt(x, y), slt(y, x)) => 0 }
    or_ule_uge { or(ule(x, y), ule(y, x)) => 1 }
    or_sle_sge { or(sle(x, y), sle(y, x)) => 1 }
    and_ult_ne { and(ult(x, y), ne(x, y)) => ult(x, y) }
    and_slt_ne { and(slt(x, y), ne(x, y)) => slt(x, y) }
    and_ult_eq { and(ult(x, y), eq(x, y)) => 0 }
    or_ult_ne { or(ult(x, y), ne(x, y)) => ne(x, y) }

    // The same comparison of two values with zero.
    and_eq_zero { and(eq(x, 0), eq(y, 0)) if [bits(x) == bits(y)] => eq(or(x, y), 0) }
    or_ne_zero { or(ne(x, 0), ne(y, 0)) if [bits(x) == bits(y)] => ne(or(x, y), 0) }
    and_nonneg { and(sle(0, x), sle(0, y)) if [bits(x) == bits(y)] => sle(0, or(x, y)) }
    or_neg { or(slt(x, 0), slt(y, 0)) if [bits(x) == bits(y)] => slt(or(x, y), 0) }

    // Bounds that hold for several values.
    and_ult_ult { and(ult(x, y), ult(x, z)) => ult(x, umin(y, z)) }
    and_ult_ult_left { and(ult(x, z), ult(y, z)) => ult(umax(x, y), z) }
    or_ult_ult { or(ult(x, y), ult(x, z)) => ult(x, umax(y, z)) }
    and_slt_slt { and(slt(x, y), slt(x, z)) => slt(x, smin(y, z)) }
    and_slt_slt_left { and(slt(x, z), slt(y, z)) => slt(smax(x, y), z) }
    or_slt_slt { or(slt(x, y), slt(x, z)) => slt(x, smax(y, z)) }

    // Bounds from both sides.
    in_bounds { and(sle(0, x), slt(x, y)) if [sle(0, y)] => ult(x, y) }
    in_bounds_gt { and(slt(-1, x), slt(x, y)) if [sle(0, y)] => ult(x, y) }
    out_of_bounds { or(slt(x, 0), sle(y, x)) if [sle(0, y)] => ule(y, x) }

    in_range {
        and(sle(#c, x), slt(x, #d))
        if [slt(#c, #d)]
        => ult(sub(x, #c), sub(#d, #c))
    }

    in_range_u {
        and(ule(#c, x), ult(x, #d))
        if [ult(#c, #d)]
        => ult(sub(x, #c), sub(#d, #c))
    }

    in_range_u_gt {
        and(ult(#c, x), ult(x, #d))
        if [ult(#c, #d), ne(#c, -1)]
        => ult(sub(x, add(#c, 1)), sub(#d, add(#c, 1)))
    }
}
