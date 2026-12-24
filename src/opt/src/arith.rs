//! Integer arithmetic modulo a power of two.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Sums, products, quotients and remainders.
    pub static ARITH;

    // Neutral and absorbing operands.
    add_zero { add(x, 0) => x }
    sub_zero { sub(x, 0) => x }
    sub_self { sub(x, x) => 0 }
    mul_zero { mul(x, 0) => 0 }
    mul_one { mul(x, 1) => x }
    mul_ones { mul(x, -1) => sub(0, x) }

    // Quotients and remainders by one, by itself, and of zero.
    udiv_one { udiv(x, 1) => x }
    sdiv_one { sdiv(x, 1) => x }
    urem_one { urem(x, 1) => 0 }
    srem_one { srem(x, 1) => 0 }
    srem_ones { srem(x, -1) => 0 }
    udiv_self { udiv(x, x) => 1 }
    sdiv_self { sdiv(x, x) => 1 }
    urem_self { urem(x, x) => 0 }
    srem_self { srem(x, x) => 0 }
    udiv_zero { udiv(0, x) => 0 }
    sdiv_zero { sdiv(0, x) => 0 }
    urem_zero { urem(0, x) => 0 }
    srem_zero { srem(0, x) => 0 }

    // The upper half of small products.
    mulhi_u_zero { mulhi_u(x, 0) => 0 }
    mulhi_u_one { mulhi_u(x, 1) => 0 }
    mulhi_s_zero { mulhi_s(x, 0) => 0 }
    mulhi_s_one { mulhi_s(x, 1) if [ult(1, bits(x))] => ashr(x, sub(bits(x), 1)) }

    // Arithmetic of Booleans is logic.
    add_bool { add(x, y) if [bits(x) == 1] => xor(x, y) }
    sub_bool { sub(x, y) if [bits(x) == 1] => xor(x, y) }
    mul_bool { mul(x, y) if [bits(x) == 1] => and(x, y) }

    // Constants of sums gather at the end.
    sub_const { sub(x, #c) => add(x, sub(0, #c)) }
    add_add { add(add(x, #c), #d) => add(x, add(#c, #d)) }
    add_add_out { add(add(x, #c), y) => add(add(x, y), #c) }
    sub_add_out { sub(add(x, #c), y) => add(sub(x, y), #c) }
    sub_out_add { sub(x, add(y, #c)) => add(sub(x, y), sub(0, #c)) }
    add_sub_const { add(sub(#c, x), #d) => sub(add(#c, #d), x) }
    sub_sub_const { sub(#c, sub(#d, x)) => add(x, sub(#c, #d)) }
    sub_const_add { sub(#c, add(x, #d)) => sub(sub(#c, #d), x) }
    add_const_sub { add(sub(#c, x), y) => add(sub(y, x), #c) }

    // Constants of products gather at the end.
    mul_mul { mul(mul(x, #c), #d) => mul(x, mul(#c, #d)) }
    mul_mul_out { mul(mul(x, #c), y) => mul(mul(x, y), #c) }
    mul_add_const { mul(add(x, #c), #d) => add(mul(x, #d), mul(#c, #d)) }
    mul_shl { mul(shl(x, #c), #d) => mul(x, shl(#d, #c)) }
    mul_shl_out { mul(shl(x, #c), y) => shl(mul(x, y), #c) }
    shl_mul { shl(mul(x, #c), #d) => mul(x, shl(#c, #d)) }

    // Sums and differences that cancel.
    add_sub { add(sub(x, y), y) => x }
    sub_add { sub(add(x, y), y) => x }
    sub_sub { sub(x, sub(x, y)) => y }
    sub_sub_left { sub(sub(x, y), x) => sub(0, y) }
    sub_add_right { sub(x, add(x, y)) => sub(0, y) }
    sub_adds { sub(add(x, y), add(x, z)) => sub(y, z) }
    sub_subs { sub(sub(x, y), sub(x, z)) => sub(z, y) }
    sub_subs_right { sub(sub(x, z), sub(y, z)) => sub(x, y) }
    add_subs { add(sub(x, y), sub(y, z)) => sub(x, z) }

    // Negation moves into its user.
    add_neg { add(x, sub(0, y)) => sub(x, y) }
    sub_neg { sub(x, sub(0, y)) => add(x, y) }
    neg_sub { sub(0, sub(x, y)) => sub(y, x) }
    neg_mul { sub(0, mul(x, #c)) => mul(x, sub(0, #c)) }
    mul_neg { mul(sub(0, x), #c) => mul(x, sub(0, #c)) }
    mul_neg_neg { mul(sub(0, x), sub(0, y)) => mul(x, y) }
    neg_mul_sub { sub(0, mul(sub(x, y), z)) => mul(sub(y, x), z) }

    // The complement is the negation less one.
    add_not { add(xor(x, -1), 1) => sub(0, x) }
    not_neg { xor(sub(0, x), -1) => add(x, -1) }
    not_sub { xor(sub(x, y), -1) => add(sub(y, x), -1) }
    not_add { xor(add(x, #c), -1) => sub(sub(-1, #c), x) }
    sub_ones { sub(-1, x) => xor(x, -1) }
    sub_not { sub(xor(x, -1), xor(y, -1)) => sub(y, x) }
    add_self_not { add(x, xor(x, -1)) => -1 }
    sub_add_not { sub(x, xor(y, -1)) => add(add(x, y), 1) }

    // Common factors of sums.
    add_same { add(x, x) if [ult(1, bits(x))] => shl(x, 1) }
    factor_add { add(mul(x, y), mul(x, z)) => mul(x, add(y, z)) }
    factor_sub { sub(mul(x, y), mul(x, z)) => mul(x, sub(y, z)) }
    factor_sub_right { sub(mul(y, x), mul(z, x)) => mul(x, sub(y, z)) }
    factor_one { add(mul(x, #c), x) => mul(x, add(#c, 1)) }
    factor_one_sub { sub(mul(x, #c), x) => mul(x, sub(#c, 1)) }
    factor_sub_one { sub(x, mul(x, #c)) => mul(x, sub(1, #c)) }
    factor_var_one { add(mul(x, y), x) => mul(x, add(y, 1)) }
    factor_var_one_sub { sub(mul(x, y), x) => mul(x, add(y, -1)) }

    // Common shifts.
    factor_shl { add(shl(x, #c), shl(y, #c)) => shl(add(x, y), #c) }
    factor_shl_sub { sub(shl(x, #c), shl(y, #c)) => shl(sub(x, y), #c) }
    factor_shl_var { add(shl(x, z), shl(y, z)) => shl(add(x, y), z) }

    // Binomials.
    diff_square { sub(mul(x, x), mul(y, y)) => mul(add(x, y), sub(x, y)) }
    square_sum { add(add(mul(x, x), mul(y, y)), shl(mul(x, y), 1)) => mul(add(x, y), add(x, y)) }

    // Products with powers of two and their neighbors.
    mul_pow2 { mul(x, #c) if [eq(popcnt(#c), 1)] => shl(x, ctz(#c)) }
    mul_neg_pow2 { mul(x, #c) if [eq(popcnt(sub(0, #c)), 1)] => sub(0, shl(x, ctz(#c))) }

    mul_pow2_plus {
        mul(x, #c)
        if [eq(popcnt(sub(#c, 1)), 1), ult(2, #c)]
        => add(shl(x, ctz(sub(#c, 1))), x)
    }

    mul_pow2_minus {
        mul(x, #c)
        if [eq(popcnt(add(#c, 1)), 1), ult(2, #c)]
        => sub(shl(x, ctz(add(#c, 1))), x)
    }

    mul_shl_one { mul(shl(1, x), y) => shl(y, x) }

    // Quotients and remainders by powers of two.
    udiv_pow2 { udiv(x, #c) if [eq(popcnt(#c), 1)] => lshr(x, ctz(#c)) }
    udiv_shl_one { udiv(x, shl(1, y)) => lshr(x, y) }
    udiv_shl { udiv(x, shl.nuw(#c, y)) if [eq(popcnt(#c), 1)] => lshr(x, add(y, ctz(#c))) }
    urem_pow2 { urem(x, #c) if [eq(popcnt(#c), 1)] => and(x, sub(#c, 1)) }
    urem_shl_one { urem(x, shl(1, y)) => and(x, add(shl(1, y), -1)) }

    // Operands whose order is known.
    udiv_less { udiv(x, y) if [ult(x, y)] => 0 }
    urem_less { urem(x, y) if [ult(x, y)] => x }
    udiv_large { udiv(x, #c) if [slt(#c, 0), ult(1, bits(x))] => select(ult(x, #c), 0, 1) }

    // Quotients of quotients.
    udiv_udiv {
        udiv(udiv(x, #c), #d)
        if [ne(#c, 0), ne(#d, 0), eq(mulhi_u(#c, #d), 0)]
        => udiv(x, mul(#c, #d))
    }

    udiv_udiv_zero {
        udiv(udiv(x, #c), #d)
        if [ne(#c, 0), ne(#d, 0), ne(mulhi_u(#c, #d), 0)]
        => 0
    }

    udiv_lshr {
        udiv(lshr(x, #c), #d)
        if [ne(#d, 0), ult(#c, bits(x)), eq(lshr(shl(#d, #c), #c), #d)]
        => udiv(x, shl(#d, #c))
    }

    // Quotients of products that did not wrap.
    udiv_mul { udiv(mul.nuw(x, y), y) => x }

    udiv_mul_const {
        udiv(mul.nuw(x, #c), #d)
        if [ne(#d, 0), eq(urem(#c, #d), 0)]
        => mul.nuw(x, udiv(#c, #d))
    }

    udiv_const_mul {
        udiv(mul.nuw(x, #c), #d)
        if [ne(#c, 0), eq(urem(#d, #c), 0)]
        => udiv(x, udiv(#d, #c))
    }

    udiv_add_mul { udiv(add.nuw(mul.nuw(x, #c), y), #c) if [ult(y, #c)] => x }
    udiv_add_shl { lshr(add.nuw(shl.nuw(x, #c), y), #c) if [eq(lshr(y, #c), 0)] => x }

    // Remainders of products that did not wrap.
    urem_mul { urem(mul.nuw(x, y), y) => 0 }
    urem_mul_const { urem(mul.nuw(x, #c), #d) if [ne(#d, 0), eq(urem(#c, #d), 0)] => 0 }
    urem_add_mul { urem(add.nuw(mul.nuw(x, #c), y), #c) if [ult(y, #c)] => y }
    urem_add_mul_any { urem(add.nuw(mul.nuw(x, #c), y), #c) if [ne(#c, 0)] => urem(y, #c) }

    // Remainders of remainders.
    urem_urem { urem(urem(x, y), y) => urem(x, y) }
    urem_urem_const { urem(urem(x, #c), #d) if [ne(#d, 0), eq(urem(#c, #d), 0)] => urem(x, #d) }
    udiv_urem { udiv(urem(x, y), y) => 0 }

    // Signed quotients and remainders.
    sdiv_mul { sdiv(mul.nsw(x, y), y) => x }
    srem_mul { srem(mul.nsw(x, y), y) => 0 }
    srem_srem { srem(srem(x, y), y) => srem(x, y) }
    sdiv_nonneg { sdiv(x, y) if [sle(0, x), sle(0, y)] => udiv(x, y) }
    srem_nonneg { srem(x, y) if [sle(0, x), sle(0, y)] => urem(x, y) }
    srem_neg { srem(x, #c) if [slt(#c, 0), ne(#c, sub(0, #c))] => srem(x, sub(0, #c)) }
    sdiv_neg_neg { sdiv(sub.nsw(0, x), #c) if [ne(#c, sub(0, #c))] => sdiv(x, sub(0, #c)) }

    // Quotient and remainder of the same operands.
    div_rem_u { add(mul(udiv(x, y), y), urem(x, y)) => x }
    div_rem_s { add(mul(sdiv(x, y), y), srem(x, y)) => x }
    rem_of_div_u { sub(x, mul(udiv(x, y), y)) => urem(x, y) }
    rem_of_div_s { sub(x, mul(sdiv(x, y), y)) => srem(x, y) }
    div_of_rem_u { sub(x, urem(x, y)) => mul(udiv(x, y), y) }

    // Differences from a part of the same bits.
    shr_shl_sub {
        sub(x, shl(lshr(x, #c), #c))
        if [ult(#c, bits(x))]
        => and(x, add(shl(1, #c), -1))
    }

    sub_mask { sub(x, and(x, y)) => and(x, xor(y, -1)) }
    sub_and_self { sub(and(x, y), x) => sub(0, and(x, xor(y, -1))) }
    sub_mask_nested { sub(or(x, y), x) => and(y, xor(x, -1)) }
}
