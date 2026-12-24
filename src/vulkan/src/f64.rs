//! Quotients and roots of double precision, correctly rounded.
//!
//! Vulkan permits these to be as wrong as in single precision, and drivers lose
//! numbers below the normal range. So the driver only divides numbers near 1. The
//! exponents are integers, and what a fused operation finds missing corrects the last
//! digits.

use yo_yl::{Flags, Op, Scalar};

use crate::{
    emit::Emitter,
    spv::{Glsl, Id, Spv},
};

const F64: Scalar = Scalar::F64;

/// Digits of the significand in memory, and the exponent of 1.
const DIGITS: u64 = 52;
const BIAS: u64 = 1023;

/// The least number above zero is 2 to minus this.
const SMALL: u64 = 1074;

/// A number `significand * 2^exponent`, with a significand from 1 to below 2.
struct Split {
    significand: Id,

    /// A signed word of 64 bits.
    exponent: Id,

    /// The number itself, or a greater one of the same sign if it is below the normal range.
    scaled: Id,

    /// Whether the number is finite and not zero. Otherwise the parts mean nothing.
    regular: Id,
}

impl Emitter<'_> {
    pub(crate) fn exact_quotient(&mut self, a: Id, b: Id) -> Id {
        let (ty, word, bool) = (self.ty(F64), self.uint(64), self.bool());
        let [x, y] = [a, b].map(|v| self.split(v));

        // Zero, infinity and NaN need no digits, only the sign of a regular divisor.
        let one = self.real(F64, 1.0);
        let unit = self.elem(Op::CopySign, Flags::NONE, F64, F64, &[one, b]);
        let divisor = self.m.op(Spv::Select, ty, &[y.regular, unit, y.scaled]);
        let special = self.strict(Spv::FDiv, &[x.scaled, divisor]);
        let regular = self.m.op(Spv::LogicalAnd, bool, &[x.regular, y.regular]);

        let inverse = self.strict(Spv::FDiv, &[one, y.significand]);
        let mut quotient = self.strict(Spv::FMul, &[x.significand, inverse]);

        for _ in 0..2 {
            let rest = self.rest(x.significand, quotient, y.significand);
            quotient = self.fused(rest, inverse, quotient);
        }

        quotient = self.nearer(quotient, x.significand, y.significand);
        let rest = self.rest(x.significand, quotient, y.significand);

        let exponent = self.m.op(Spv::ISub, word, &[x.exponent, y.exponent]);
        let size = self.join(quotient, exponent, rest);

        let [a, b] = [a, b].map(|v| self.m.op(Spv::Bitcast, word, &[v]));
        let sign = self.m.op(Spv::BitwiseXor, word, &[a, b]);
        let top = self.int(64, 1 << 63);
        let sign = self.m.op(Spv::BitwiseAnd, word, &[sign, top]);

        let out = self.m.op(Spv::BitwiseOr, word, &[size, sign]);
        let out = self.m.op(Spv::Bitcast, ty, &[out]);

        self.m.op(Spv::Select, ty, &[regular, out, special])
    }

    /// Returns a quotient or the next number, whichever is nearer to `x / y`. The
    /// inverse of the greatest significand is so close to the middle of two numbers
    /// that the quotient may be too small by one place.
    fn nearer(&mut self, quotient: Id, x: Id, y: Id) -> Id {
        let (ty, word, bool) = (self.ty(F64), self.uint(64), self.bool());
        let one = self.int(64, 1);

        let bits = self.m.op(Spv::Bitcast, word, &[quotient]);
        let next = self.m.op(Spv::IAdd, word, &[bits, one]);
        let next = self.m.op(Spv::Bitcast, ty, &[next]);

        let lacks = self.rest(x, quotient, y);
        let exceeds = self.rest(x, next, y);
        let exceeds = self.m.op(Spv::FNegate, ty, &[exceeds]);
        let better = self.m.op(Spv::FOrdLessThan, bool, &[exceeds, lacks]);

        self.m.op(Spv::Select, ty, &[better, next, quotient])
    }

    /// Returns the root of a number that is not minus infinity.
    pub(crate) fn exact_root(&mut self, a: Id) -> Id {
        let (ty, word) = (self.ty(F64), self.uint(64));
        let x = self.split(a);
        let special = self.m.glsl(Glsl::Sqrt, ty, &[x.scaled]);

        // The significand takes the last bit of an odd exponent.
        let one = self.int(64, 1);
        let digits = self.int(64, DIGITS);
        let odd = self.m.op(Spv::BitwiseAnd, word, &[x.exponent, one]);
        let odd = self.m.op(Spv::ShiftLeftLogical, word, &[odd, digits]);

        let bits = self.m.op(Spv::Bitcast, word, &[x.significand]);
        let bits = self.m.op(Spv::IAdd, word, &[bits, odd]);
        let square = self.m.op(Spv::Bitcast, ty, &[bits]);

        let half = self
            .m
            .op(Spv::ShiftRightArithmetic, word, &[x.exponent, one]);

        let mut root = self.m.glsl(Glsl::Sqrt, ty, &[square]);
        let factor = self.real(F64, 0.5);
        let factor = self.strict(Spv::FDiv, &[factor, root]);

        for _ in 0..2 {
            let rest = self.rest(square, root, root);
            root = self.fused(rest, factor, root);
        }

        // The exponent of a root is far from the limits.
        let shift = self.m.op(Spv::ShiftLeftLogical, word, &[half, digits]);
        let bits = self.m.op(Spv::Bitcast, word, &[root]);
        let bits = self.m.op(Spv::IAdd, word, &[bits, shift]);
        let out = self.m.op(Spv::Bitcast, ty, &[bits]);

        // Drivers may take a small negative number for a zero, but not its bits.
        let (bool, zero) = (self.bool(), self.int(64, 0));
        let bits = self.m.op(Spv::Bitcast, word, &[a]);
        let below = self.m.op(Spv::SLessThan, bool, &[bits, zero]);
        let nan = self.real(F64, f64::NAN);
        let out = self.m.op(Spv::Select, ty, &[below, nan, out]);

        self.m.op(Spv::Select, ty, &[x.regular, out, special])
    }

    fn split(&mut self, x: Id) -> Split {
        let (ty, word, bool) = (self.ty(F64), self.uint(64), self.bool());

        let all = self.m.op(Spv::Bitcast, word, &[x]);
        let [top, rest] = [1 << 63, (1 << 63) - 1].map(|n| self.int(64, n));
        let sign = self.m.op(Spv::BitwiseAnd, word, &[all, top]);
        let size = self.m.op(Spv::BitwiseAnd, word, &[all, rest]);

        // The bits of a number below the normal range are an integer. Drivers may take the
        // number itself for a zero, but convert the integer exactly.
        let least = self.int(64, 1 << DIGITS);
        let small = self.m.op(Spv::ULessThan, bool, &[size, least]);
        let moved = self.m.op(Spv::ConvertUToF, ty, &[size]);
        let moved = self.m.op(Spv::Bitcast, word, &[moved]);
        let moved = self.m.op(Spv::BitwiseOr, word, &[moved, sign]);

        let bits = self.m.op(Spv::Select, word, &[small, moved, all]);
        let scaled = self.m.op(Spv::Bitcast, ty, &[bits]);
        let digits = self.int(64, DIGITS);
        let mask = self.int(64, 0x7FF);

        let code = self.m.op(Spv::ShiftRightLogical, word, &[bits, digits]);
        let code = self.m.op(Spv::BitwiseAnd, word, &[code, mask]);

        let [moved, normal] = [BIAS + SMALL, BIAS].map(|n| self.int(64, n));
        let bias = self.m.op(Spv::Select, word, &[small, moved, normal]);
        let exponent = self.m.op(Spv::ISub, word, &[code, bias]);

        let rest = self.int(64, (1 << DIGITS) - 1);
        let unit = self.int(64, BIAS << DIGITS);
        let significand = self.m.op(Spv::BitwiseAnd, word, &[bits, rest]);
        let significand = self.m.op(Spv::BitwiseOr, word, &[significand, unit]);

        let (zero, end) = (self.int(64, 0), self.int(64, 0x7FF << DIGITS));
        let some = self.m.op(Spv::INotEqual, bool, &[size, zero]);
        let finite = self.m.op(Spv::ULessThan, bool, &[size, end]);

        Split {
            significand: self.m.op(Spv::Bitcast, ty, &[significand]),
            exponent,
            scaled,
            regular: self.m.op(Spv::LogicalAnd, bool, &[some, finite]),
        }
    }

    /// Returns the bits of `x * 2^exponent` for a positive `x` near 1. `rest` has the
    /// sign of what `x` lacks to the exact number, which decides ties where digits are
    /// lost below the normal range.
    fn join(&mut self, x: Id, exponent: Id, rest: Id) -> Id {
        let (word, bool) = (self.uint(64), self.bool());
        let [zero, one] = [0, 1].map(|n| self.int(64, n));
        let digits = self.int(64, DIGITS);

        // The code of the exponent. The significand is an integer with its first digit,
        // which adds 1 to the code.
        let bits = self.m.op(Spv::Bitcast, word, &[x]);
        let code = self.m.op(Spv::ShiftRightLogical, word, &[bits, digits]);
        let code = self.m.op(Spv::IAdd, word, &[code, exponent]);

        let mask = self.int(64, (1 << DIGITS) - 1);
        let first = self.int(64, 1 << DIGITS);
        let whole = self.m.op(Spv::BitwiseAnd, word, &[bits, mask]);
        let whole = self.m.op(Spv::BitwiseOr, word, &[whole, first]);

        let below = self.m.op(Spv::ISub, word, &[code, one]);
        let shifted = self.m.op(Spv::ShiftLeftLogical, word, &[below, digits]);
        let normal = self.m.op(Spv::IAdd, word, &[shifted, whole]);

        let last = self.int(64, 0x7FE);
        let over = self.m.op(Spv::SLessThan, bool, &[last, code]);
        let infinite = self.int(64, 0x7FF << DIGITS);
        let normal = self.m.op(Spv::Select, word, &[over, infinite, normal]);

        // Below the normal range, digits leave to the right.
        let count = self.m.op(Spv::ISub, word, &[one, code]);
        let all = self.int(64, DIGITS + 3);
        let count = self.m.glsl(Glsl::SMin, word, &[count, all]);
        let count = self.m.glsl(Glsl::SMax, word, &[count, one]);

        let kept = self.m.op(Spv::ShiftRightLogical, word, &[whole, count]);
        let back = self.m.op(Spv::ShiftLeftLogical, word, &[kept, count]);
        let lost = self.m.op(Spv::ISub, word, &[whole, back]);

        let before = self.m.op(Spv::ISub, word, &[count, one]);
        let half = self.m.op(Spv::ShiftLeftLogical, word, &[one, before]);

        let none = self.real(F64, 0.0);
        let more = self.m.op(Spv::FOrdLessThan, bool, &[none, rest]);
        let exact = self.m.op(Spv::FOrdEqual, bool, &[none, rest]);

        let odd = self.m.op(Spv::BitwiseAnd, word, &[kept, one]);
        let odd = self.m.op(Spv::IEqual, bool, &[odd, one]);
        let even_tie = self.m.op(Spv::LogicalAnd, bool, &[exact, odd]);
        let upward = self.m.op(Spv::LogicalOr, bool, &[more, even_tie]);

        let tie = self.m.op(Spv::IEqual, bool, &[lost, half]);
        let tie = self.m.op(Spv::LogicalAnd, bool, &[tie, upward]);
        let far = self.m.op(Spv::ULessThan, bool, &[half, lost]);
        let up = self.m.op(Spv::LogicalOr, bool, &[far, tie]);

        let up = self.m.op(Spv::Select, word, &[up, one, zero]);
        let small = self.m.op(Spv::IAdd, word, &[kept, up]);

        let is_normal = self.m.op(Spv::SLessThan, bool, &[zero, code]);

        self.m.op(Spv::Select, word, &[is_normal, normal, small])
    }

    /// Returns `x - a * b`, rounded once.
    fn rest(&mut self, x: Id, a: Id, b: Id) -> Id {
        let ty = self.ty(F64);
        let a = self.m.op(Spv::FNegate, ty, &[a]);

        self.fused(a, b, x)
    }

    fn fused(&mut self, a: Id, b: Id, c: Id) -> Id {
        self.elem(Op::Fma, Flags::NONE, F64, F64, &[a, b, c])
    }

    fn strict(&mut self, op: Spv, args: &[Id]) -> Id {
        self.arithmetic(op, Flags::NONE, F64, args)
    }
}
