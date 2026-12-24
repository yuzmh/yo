//! Floating-point arithmetic.
//!
//! Rules without flags are exact: they keep every rounding, zero and infinity. The
//! others name what they need. NaNs have no payload that counts.

// ln 2 has to be the literal that users write.
#![allow(clippy::approx_constant)]

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Sums, products, functions and comparisons.
    pub static REAL;

    // Neutral operands.
    fadd_nzero { fadd(x, -0.0) => x }
    fsub_zero { fsub(x, 0.0) => x }
    fsub_nzero_nsz { fsub.nsz(x, -0.0) => x }
    fadd_zero_nsz { fadd.nsz(x, 0.0) => x }
    fadd_zero_pos { fadd(x, 0.0) if [fle(0.0, x), flt(0.0, x)] => x }
    fmul_one { fmul(x, 1.0) => x }
    fmul_minus { fmul(x, -1.0) => fneg(x) }
    fdiv_one { fdiv(x, 1.0) => x }
    fdiv_minus { fdiv(x, -1.0) => fneg(x) }

    // Signs of signs.
    fneg_fneg { fneg(fneg(x)) => x }
    fabs_fneg { fabs(fneg(x)) => fabs(x) }
    fabs_fabs { fabs(fabs(x)) => fabs(x) }
    fabs_square { fabs(fmul(x, x)) => fmul(x, x) }
    fabs_pos { fabs(x) if [flt(0.0, x)] => x }

    // Negation and differences.
    fadd_fneg { fadd(x, fneg(y)) => fsub(x, y) }
    fsub_fneg { fsub(x, fneg(y)) => fadd(x, y) }
    fneg_from_nzero { fsub(-0.0, x) => fneg(x) }
    fneg_from_zero { fsub.nsz(0.0, x) => fneg(x) }
    fneg_fsub { fneg.nsz(fsub.nsz(x, y)) => fsub(y, x) }

    // Signs in products and quotients.
    fmul_fneg_fneg { fmul(fneg(x), fneg(y)) => fmul(x, y) }
    fdiv_fneg_fneg { fdiv(fneg(x), fneg(y)) => fdiv(x, y) }
    fmul_fneg_const { fmul(fneg(x), #c) => fmul(x, fneg(#c)) }
    fdiv_fneg_const { fdiv(fneg(x), #c) => fdiv(x, fneg(#c)) }
    fneg_fmul_const { fneg(fmul(x, #c)) => fmul(x, fneg(#c)) }
    fneg_fdiv_const { fneg(fdiv(x, #c)) => fdiv(x, fneg(#c)) }
    fmul_fabs_same { fmul(fabs(x), fabs(x)) => fmul(x, x) }
    fmul_fabs { fmul(fabs(x), fabs(y)) => fabs(fmul(x, y)) }
    fdiv_fabs { fdiv(fabs(x), fabs(y)) => fabs(fdiv(x, y)) }

    // A sum of equal values.
    fadd_same { fadd(x, x) => fmul(x, 2.0) }

    // Signs of other numbers.
    copysign_fneg { copysign(fneg(x), y) => copysign(x, y) }
    copysign_fabs { copysign(fabs(x), y) => copysign(x, y) }
    copysign_self { copysign(x, x) => x }
    copysign_neg_self { copysign(x, fneg(x)) => fneg(x) }
    fabs_copysign { fabs(copysign(x, y)) => fabs(x) }
    copysign_copysign { copysign(copysign(x, y), z) => copysign(x, z) }
    copysign_one_mul { fmul(copysign(1.0, x), fabs(x)) => x }

    // Minimum and maximum.
    fmin_self { fmin(x, x) => x }
    fmax_self { fmax(x, x) => x }
    fmin_fneg { fmin(fneg(x), fneg(y)) => fneg(fmax(x, y)) }
    fmax_fneg { fmax(fneg(x), fneg(y)) => fneg(fmin(x, y)) }
    fmin_absorb { fmin(x, fmin(x, y)) => fmin(x, y) }
    fmax_absorb { fmax(x, fmax(x, y)) => fmax(x, y) }
    fmin_consts { fmin(fmin(x, #c), #d) => fmin(x, fmin(#c, #d)) }
    fmax_consts { fmax(fmax(x, #c), #d) => fmax(x, fmax(#c, #d)) }
    fmax_neg_self { fmax(x, fneg(x)) => fabs(x) }

    // Choices that are a minimum or maximum.
    select_fmin { select.nnan.nsz(flt(x, y), x, y) => fmin(x, y) }
    select_fmax { select.nnan.nsz(flt(x, y), y, x) => fmax(x, y) }
    select_fmin_le { select.nnan.nsz(fle(x, y), x, y) => fmin(x, y) }
    select_fmax_le { select.nnan.nsz(fle(x, y), y, x) => fmax(x, y) }

    // Rounding of rounded numbers.
    floor_floor { floor(floor(x)) => floor(x) }
    ceil_ceil { ceil(ceil(x)) => ceil(x) }
    round_round { round(round(x)) => round(x) }
    ftrunc_ftrunc { ftrunc(ftrunc(x)) => ftrunc(x) }
    floor_ceil { floor(ceil(x)) => ceil(x) }
    ceil_floor { ceil(floor(x)) => floor(x) }
    round_floor { round(floor(x)) => floor(x) }
    ftrunc_floor { ftrunc(floor(x)) => floor(x) }

    // Rounding of negated numbers.
    floor_fneg { floor(fneg(x)) => fneg(ceil(x)) }
    ceil_fneg { ceil(fneg(x)) => fneg(floor(x)) }
    round_fneg { round(fneg(x)) => fneg(round(x)) }

    // Rounding of integers.
    floor_stof { floor(stof(x)) => stof(x) }
    ceil_stof { ceil(stof(x)) => stof(x) }
    round_stof { round(stof(x)) => stof(x) }
    floor_utof { floor(utof(x)) => utof(x) }
    round_utof { round(utof(x)) => utof(x) }

    // Complements of comparisons.
    not_feq { xor(feq(x, y), 1) => fne(x, y) }
    not_fne { xor(fne(x, y), 1) => feq(x, y) }

    // Comparisons of negated numbers.
    feq_fneg { feq(fneg(x), fneg(y)) => feq(x, y) }
    flt_fneg { flt(fneg(x), fneg(y)) => flt(y, x) }
    fle_fneg { fle(fneg(x), fneg(y)) => fle(y, x) }
    flt_fneg_const { flt(fneg(x), #c) => flt(fneg(#c), x) }
    const_flt_fneg { flt(#c, fneg(x)) => flt(x, fneg(#c)) }

    // Comparisons of magnitudes, and of a number with itself.
    feq_fabs_zero { feq(fabs(x), 0.0) => feq(x, 0.0) }
    flt_fabs_zero { flt(fabs(x), 0.0) => 0 }
    flt_self { flt(x, x) => 0 }

    // Logic between comparisons.
    fne_feq { and(fne(x, y), feq(x, y)) => 0 }
    flt_feq { or(flt(x, y), feq(x, y)) => fle(x, y) }
    fle_fge { and(fle(x, y), fle(y, x)) => feq(x, y) }

    // Division by a power of two is a product, in every precision.
    fdiv_two { fdiv(x, 2.0) => fmul(x, 0.5) }
    fdiv_half { fdiv(x, 0.5) => fmul(x, 2.0) }
    fdiv_four { fdiv(x, 4.0) => fmul(x, 0.25) }
    fdiv_eight { fdiv(x, 8.0) => fmul(x, 0.125) }
    fdiv_sixteen { fdiv(x, 16.0) => fmul(x, 0.0625) }

    // Finite arithmetic.
    fsub_self { fsub.nnan(x, x) => 0.0 }
    fmul_zero { fmul.nnan.nsz(x, 0.0) => 0.0 }
    fdiv_self { fdiv.nnan(x, x) => 1.0 }
    zero_fdiv { fdiv.nnan.nsz(0.0, x) => 0.0 }
    feq_self { feq.nnan(x, x) => 1 }

    // A product and a sum with one rounding instead of two.
    contract_add { fadd.contract(fmul.contract(x, y), z) => fma(x, y, z) }
    contract_sub { fsub.contract(fmul.contract(x, y), z) => fma(x, y, fneg(z)) }
    contract_sub_right { fsub.contract(z, fmul.contract(x, y)) => fma(fneg(x), y, z) }

    // Products and sums that are simpler alone.
    fma_one { fma(x, 1.0, z) => fadd(x, z) }
    fma_nzero { fma(x, y, -0.0) => fmul(x, y) }
    fma_zero { fma.nsz(x, y, 0.0) => fmul(x, y) }
    fma_fneg_fneg { fma(fneg(x), fneg(y), z) => fma(x, y, z) }
    fma_fneg_const { fma(fneg(x), #c, z) => fma(x, fneg(#c), z) }
    fma_mul_zero { fma.nnan.nsz(x, 0.0, z) => z }

    // Regrouping of constants.
    reassoc_add { fadd.reassoc(fadd.reassoc(x, #c), #d) => fadd(x, fadd(#c, #d)) }
    reassoc_mul { fmul.reassoc(fmul.reassoc(x, #c), #d) => fmul(x, fmul(#c, #d)) }
    reassoc_add_out { fadd.reassoc(fadd.reassoc(x, #c), y) => fadd(fadd(x, y), #c) }
    reassoc_mul_out { fmul.reassoc(fmul.reassoc(x, #c), y) => fmul(fmul(x, y), #c) }
    reassoc_div_mul { fdiv.reassoc.arcp(fmul.reassoc(x, #c), #d) => fmul(x, fdiv(#c, #d)) }
    reassoc_mul_div { fmul.reassoc.arcp(fdiv.reassoc.arcp(x, #c), #d) => fmul(x, fdiv(#d, #c)) }

    // Regrouping that cancels.
    reassoc_cancel_add { fsub.reassoc.nsz.nnan(fadd.reassoc.nsz.nnan(x, y), y) => x }
    reassoc_cancel_sub { fadd.reassoc.nsz.nnan(fsub.reassoc.nsz.nnan(x, y), y) => x }

    // Regrouping of common factors.
    reassoc_factor {
        fadd.reassoc.nsz(fmul.reassoc.nsz(x, y), fmul.reassoc.nsz(x, z))
        => fmul(x, fadd(y, z))
    }

    reassoc_factor_sub {
        fsub.reassoc.nsz(fmul.reassoc.nsz(x, y), fmul.reassoc.nsz(x, z))
        => fmul(x, fsub(y, z))
    }

    reassoc_factor_one { fadd.reassoc.nsz(fmul.reassoc.nsz(x, #c), x) => fmul(x, fadd(#c, 1.0)) }

    reassoc_common_div {
        fadd.reassoc.arcp(fdiv.reassoc.arcp(x, z), fdiv.reassoc.arcp(y, z))
        => fdiv(fadd(x, y), z)
    }

    // Quotients.
    reassoc_mul_cancel { fdiv.reassoc.nnan(fmul.reassoc.nnan(x, y), y) => x }
    arcp_const { fdiv.arcp(x, #c) if [fne(#c, 0.0)] => fmul(x, fdiv(1.0, #c)) }
    arcp_div_div { fdiv.reassoc.arcp(fdiv.reassoc.arcp(x, y), z) => fdiv(x, fmul(y, z)) }
    arcp_div_by_div { fdiv.reassoc.arcp(x, fdiv.reassoc.arcp(y, z)) => fdiv(fmul(x, z), y) }

    // Square roots.
    sqrt_square { sqrt.reassoc.nnan(fmul.reassoc.nnan(x, x)) => fabs(x) }
    square_sqrt { fmul.reassoc.nnan(sqrt.reassoc.nnan(x), sqrt.reassoc.nnan(x)) => x }

    sqrt_mul {
        fmul.reassoc.nnan(sqrt.reassoc.nnan(x), sqrt.reassoc.nnan(y))
        => sqrt(fmul(x, y))
    }

    // Exponentials and logarithms.
    exp_exp { fmul.reassoc.afn(exp.reassoc.afn(x), exp.reassoc.afn(y)) => exp(fadd(x, y)) }
    exp_exp_div { fdiv.reassoc.afn(exp.reassoc.afn(x), exp.reassoc.afn(y)) => exp(fsub(x, y)) }
    exp_neg { fdiv.reassoc.afn(1.0, exp.reassoc.afn(x)) => exp(fneg(x)) }
    log_exp { log.reassoc.afn(exp.reassoc.afn(x)) => x }
    exp_log { exp.reassoc.afn.nnan(log.reassoc.afn.nnan(x)) => x }
    log2_exp2 { log2.reassoc.afn(exp2.reassoc.afn(x)) => x }
    exp2_log2 { exp2.reassoc.afn.nnan(log2.reassoc.afn.nnan(x)) => x }

    log_log {
        fadd.reassoc.afn.nnan(log.reassoc.afn.nnan(x), log.reassoc.afn.nnan(y))
        => log(fmul(x, y))
    }

    log_log_sub {
        fsub.reassoc.afn.nnan(log.reassoc.afn.nnan(x), log.reassoc.afn.nnan(y))
        => log(fdiv(x, y))
    }

    exp_mul_const { exp.reassoc.afn(fmul.reassoc.afn(x, 0.6931471805599453)) => exp2(x) }

    // Powers.
    pow_one { pow(x, 1.0) => x }
    pow_zero { pow(x, 0.0) => 1.0 }
    pow_two { pow(x, 2.0) => fmul(x, x) }
    pow_minus { pow(x, -1.0) => fdiv(1.0, x) }
    pow_half { pow.afn.nsz.ninf(x, 0.5) => sqrt(x) }
    pow_three { pow.afn(x, 3.0) => fmul(fmul(x, x), x) }
    pow_four { pow.afn.reassoc(x, 4.0) => fmul(fmul(x, x), fmul(x, x)) }
    pow_base_two { pow(2.0, x) => exp2(x) }

    // Trigonometric and hyperbolic functions.
    cos_fneg { cos(fneg(x)) => cos(x) }
    cos_fabs { cos(fabs(x)) => cos(x) }
    sin_fneg { sin(fneg(x)) => fneg(sin(x)) }
    tanh_fneg { tanh(fneg(x)) => fneg(tanh(x)) }

    sin_cos {
        fadd.reassoc.afn.nnan(
            fmul.reassoc.nnan(sin.afn.nnan(x), sin.afn.nnan(x)),
            fmul.reassoc.nnan(cos.afn.nnan(x), cos.afn.nnan(x))
        )
        => 1.0
    }
}
