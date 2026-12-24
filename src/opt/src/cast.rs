//! Conversions between integer widths, and of Booleans.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Extensions, truncations and what moves through them.
    pub static CAST;

    // Conversions of conversions, and of numbers without sign.
    zext_zext { zext(zext(x)) => zext(x) }
    sext_sext { sext(sext(x)) => sext(x) }
    sext_zext { sext(zext(x)) => zext(x) }
    trunc_trunc { trunc(trunc(x)) => trunc(x) }
    sext_nonneg { sext(x) if [sle(0, x)] => zext(x) }

    // Widening and cutting again.
    trunc_zext_same { trunc(zext(x)) if [bits(x) == bits(root)] => x }
    trunc_sext_same { trunc(sext(x)) if [bits(x) == bits(root)] => x }
    trunc_zext_wide { trunc(zext(x)) if [bits(x) < bits(root)] => zext(x) }
    trunc_sext_wide { trunc(sext(x)) if [bits(x) < bits(root)] => sext(x) }
    trunc_zext_narrow { trunc(zext(x)) if [bits(root) < bits(x)] => trunc(x) }
    trunc_sext_narrow { trunc(sext(x)) if [bits(root) < bits(x)] => trunc(x) }

    // Narrow arithmetic where only the lower bits matter.
    trunc_and {
        trunc(and(zext(x), zext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => and(x, y)
    }

    trunc_or {
        trunc(or(zext(x), zext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => or(x, y)
    }

    trunc_xor {
        trunc(xor(zext(x), zext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => xor(x, y)
    }

    trunc_add {
        trunc(add(zext(x), zext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => add(x, y)
    }

    trunc_sub {
        trunc(sub(zext(x), zext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => sub(x, y)
    }

    trunc_mul {
        trunc(mul(zext(x), zext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => mul(x, y)
    }

    trunc_add_s {
        trunc(add(sext(x), sext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => add(x, y)
    }

    trunc_sub_s {
        trunc(sub(sext(x), sext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => sub(x, y)
    }

    trunc_mul_s {
        trunc(mul(sext(x), sext(y)))
        if [bits(x) == bits(root), bits(y) == bits(root)]
        => mul(x, y)
    }

    // Logic, minimum, maximum and choices in the narrow type.
    zexts_and { and(zext(x), zext(y)) if [bits(x) == bits(y)] => zext@root(and(x, y)) }
    zexts_or { or(zext(x), zext(y)) if [bits(x) == bits(y)] => zext@root(or(x, y)) }
    zexts_xor { xor(zext(x), zext(y)) if [bits(x) == bits(y)] => zext@root(xor(x, y)) }
    zexts_umin { umin(zext(x), zext(y)) if [bits(x) == bits(y)] => zext@root(umin(x, y)) }
    zexts_umax { umax(zext(x), zext(y)) if [bits(x) == bits(y)] => zext@root(umax(x, y)) }
    sexts_smin { smin(sext(x), sext(y)) if [bits(x) == bits(y)] => sext@root(smin(x, y)) }
    sexts_smax { smax(sext(x), sext(y)) if [bits(x) == bits(y)] => sext@root(smax(x, y)) }

    zexts_select {
        select(c, zext(x), zext(y))
        if [bits(x) == bits(y)]
        => zext@root(select(c, x, y))
    }

    // Comparisons of two extended values.
    zexts_eq { eq(zext(x), zext(y)) if [bits(x) == bits(y)] => eq(x, y) }
    zexts_ne { ne(zext(x), zext(y)) if [bits(x) == bits(y)] => ne(x, y) }
    zexts_ult { ult(zext(x), zext(y)) if [bits(x) == bits(y)] => ult(x, y) }
    zexts_ule { ule(zext(x), zext(y)) if [bits(x) == bits(y)] => ule(x, y) }
    sexts_eq { eq(sext(x), sext(y)) if [bits(x) == bits(y)] => eq(x, y) }
    sexts_ne { ne(sext(x), sext(y)) if [bits(x) == bits(y)] => ne(x, y) }
    sexts_slt { slt(sext(x), sext(y)) if [bits(x) == bits(y)] => slt(x, y) }
    sexts_sle { sle(sext(x), sext(y)) if [bits(x) == bits(y)] => sle(x, y) }

    // Comparisons of an extended value with a constant.
    zext_eq_zero { eq(zext(x), 0) => eq(x, 0) }
    zext_ne_zero { ne(zext(x), 0) => ne(x, 0) }
    sext_eq_zero { eq(sext(x), 0) => eq(x, 0) }
    sext_ne_zero { ne(sext(x), 0) => ne(x, 0) }
    sext_slt_zero { slt(sext(x), 0) => slt(x, 0) }
    zext_bool_eq_one { eq(zext(x), 1) if [bits(x) == 1] => x }
    zext_bool_ne_one { ne(zext(x), 1) if [bits(x) == 1] => xor(x, 1) }

    // Choices between constants, and the way back.
    select_zext { select(c, 1, 0) if [ult(1, bits(root))] => zext(c) }
    select_sext { select(c, -1, 0) if [ult(1, bits(root))] => sext(c) }
    trunc_bool { trunc(x) if [bits(root) == 1, ule(x, 1)] => ne(x, 0) }

    // Arithmetic with Booleans as numbers.
    mul_zext_bool { mul(zext(c), x) if [bits(c) == 1] => select(c, x, 0) }
    and_sext_bool { and(sext(c), x) if [bits(c) == 1] => select(c, x, 0) }
    or_sext_bool { or(sext(c), x) if [bits(c) == 1] => select(c, -1, x) }
    add_sext_bool { add(x, sext(c)) if [bits(c) == 1] => sub(x, zext@root(c)) }
    sub_sext_bool { sub(x, sext(c)) if [bits(c) == 1] => add(x, zext@root(c)) }
    neg_zext_bool { sub(0, zext(c)) if [bits(c) == 1] => sext(c) }
    neg_sext_bool { sub(0, sext(c)) if [bits(c) == 1] => zext(c) }
    not_sext_bool { xor(sext(c), -1) if [bits(c) == 1] => sext(xor(c, 1)) }

    // The sign as a number.
    sign_bit { zext(slt(x, 0)) if [bits(x) == bits(root)] => lshr(x, sub(bits(x), 1)) }
    sign_mask { sext(slt(x, 0)) if [bits(x) == bits(root)] => ashr(x, sub(bits(x), 1)) }
}
