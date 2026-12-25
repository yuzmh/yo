//! Functions that work on each element or lane.

use yo_yl::{Builder, Flags, Inst, Op, Scalar, Ty, Val, math, word};

use crate::{Arith, DType, Fault, Num, Operand, Res, Trace, Value, emit};

/// Defines methods that take operands.
macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident($t:ident, $($arg:ident),*) -> $to:ty $body:block)*) => {
        impl Trace {
            $(
                $(#[$doc])*
                pub fn $name(&self, $($arg: impl Into<Operand>),*) -> Res<$to> {
                    let $t = self;
                    $(let $arg: Operand = $arg.into();)*

                    $body
                }
            )*
        }
    };
}

// Operators.
functions! {
    /// The sum. That of integers wraps.
    add(t, a, b) -> Value { t.arith(Arith::Add, a, b) }

    /// The difference. That of integers wraps.
    sub(t, a, b) -> Value { t.arith(Arith::Sub, a, b) }

    /// The product. That of integers wraps.
    mul(t, a, b) -> Value { t.arith(Arith::Mul, a, b) }

    /// The quotient of floats.
    div(t, a, b) -> Value { t.arith(Arith::Div, a, b) }

    /// The quotient of integers, rounded down. Division by zero is undefined, and so is that
    /// of the least number by -1.
    floor_div(t, a, b) -> Value { t.whole(a, b, false) }

    /// What [`floor_div`](Self::floor_div) leaves, with the sign of the divisor.
    modulo(t, a, b) -> Value { t.whole(a, b, true) }

    /// `a` to the power of `b`. Integers have constant exponents from 0 on.
    pow(t, a, b) -> Value { t.power(a, b) }

    /// Bits that both have.
    and(t, a, b) -> Value { t.arith(Arith::And, a, b) }

    /// Bits that one of both has.
    or(t, a, b) -> Value { t.arith(Arith::Or, a, b) }

    /// Bits that differ.
    xor(t, a, b) -> Value { t.arith(Arith::Xor, a, b) }

    /// Shifts integers to the left. Shifts by the width or more are undefined.
    shl(t, a, by) -> Value { t.shift(a, by, true) }

    /// Shifts integers to the right, and keeps the sign.
    shr(t, a, by) -> Value { t.shift(a, by, false) }

    /// Whether both are equal.
    eq(t, a, b) -> Value { t.arith(Arith::Eq, a, b) }

    /// Whether both differ.
    ne(t, a, b) -> Value { t.arith(Arith::Ne, a, b) }

    /// Whether `a` is less than `b`.
    lt(t, a, b) -> Value { t.arith(Arith::Lt, a, b) }

    /// Whether `a` is at most `b`.
    le(t, a, b) -> Value { t.arith(Arith::Le, a, b) }

    /// Whether `a` is greater than `b`.
    gt(t, a, b) -> Value { t.arith(Arith::Lt, b, a) }

    /// Whether `a` is at least `b`.
    ge(t, a, b) -> Value { t.arith(Arith::Le, b, a) }

    /// Changes the sign.
    neg(t, x) -> Value {
        if x.dtype().is_float() {
            return t.math(Op::FNeg, [x]);
        }

        t.arith(Arith::Sub, Operand::Num(Num::Int(0)), x)
    }

    /// Flips each bit of an integer.
    not(t, x) -> Value {
        if x.dtype().is_float() {
            return Fault::ty("~ works on integers, not on floats");
        }

        let v = t.plain(x)?;

        Ok(t.wrap(t.emit(|b| emit::not(b, v)), x.dtype()))
    }
}

// Numbers of every type.
functions! {
    /// The lesser of two. Of a number and a NaN it is the number.
    min(t, a, b) -> Value { t.arith(Arith::Min, a, b) }

    /// The greater of two. Of a number and a NaN it is the number.
    max(t, a, b) -> Value { t.arith(Arith::Max, a, b) }

    /// The magnitude.
    abs(t, x) -> Value {
        if x.dtype().is_float() {
            return t.math(Op::FAbs, [x]);
        }

        let v = t.plain(x)?;

        Ok(t.wrap(t.emit(|b| emit::abs(b, x.dtype(), v)), x.dtype()))
    }

    /// `a` where `cond` is true, else `b`. Both are computed.
    select(t, cond, a, b) -> Value {
        let cond = t.boolean(cond)?;
        let (dtype, [a, b]) = t.unify([a, b])?;

        let mut args = [cond, a, b];
        t.fit(&mut args)?;

        Ok(t.wrap(t.emit(|b| b.elem(Op::Select, &args, Flags::NONE)), dtype))
    }

    /// States that a condition holds, for all elements if it is a tile. The compiler relies
    /// on it. If it does not hold, anything can happen.
    assume(t, cond) -> () {
        let all = t.all(cond, None, false)?;
        t.emit(|b| b.push(Inst::new(Op::Assume, Ty::VOID, &[all.val])));

        Ok(())
    }
}

// Integers.
functions! {
    /// The quotient of integers, rounded toward zero. It is as fast as the device allows.
    /// Undefined are the same divisions as for [`floor_div`](Self::floor_div).
    quot(t, a, b) -> Value { t.arith(Arith::Quot, a, b) }

    /// The remainder that belongs to [`quot`](Self::quot), with the sign of `a`.
    rem(t, a, b) -> Value { t.arith(Arith::Rem, a, b) }

    /// The upper half of the product.
    mulhi(t, a, b) -> Value { t.arith(Arith::MulHi, a, b) }

    /// The sum, which stops at the limits of the type.
    add_sat(t, a, b) -> Value { t.arith(Arith::AddSat, a, b) }

    /// The difference, which stops at the limits of the type.
    sub_sat(t, a, b) -> Value { t.arith(Arith::SubSat, a, b) }

    /// The number of ones.
    popcnt(t, x) -> Value { t.bitwise(Op::Popcnt, [x]) }

    /// The number of zeros above the highest one.
    clz(t, x) -> Value { t.bitwise(Op::Clz, [x]) }

    /// The number of zeros below the lowest one.
    ctz(t, x) -> Value { t.bitwise(Op::Ctz, [x]) }

    /// The bits in the opposite order.
    bitrev(t, x) -> Value { t.bitwise(Op::BitRev, [x]) }

    /// The bytes in the opposite order.
    bswap(t, x) -> Value {
        let (dtype, [x]) = t.ints([x], &[8, 16, 32, 64])?;

        Ok(t.wrap(t.emit(|b| word::bswap(b, x)), dtype))
    }

    /// Upper bits of `a:b`, as one number of twice the width, shifted to the left by `c`
    /// modulo the width.
    fshl(t, a, b, c) -> Value { t.turn(a, b, c) }

    /// Rotates the bits to the left. The number is taken modulo the width.
    rotl(t, x, by) -> Value { t.turn(x, x, by) }

    /// The lowest bits of `x`, in their order, at the places where `mask` has ones.
    pdep(t, x, mask) -> Value { t.bitwise(Op::Pdep, [x, mask]) }

    /// The bits of `x` where `mask` has ones, moved to the lowest places.
    pext(t, x, mask) -> Value { t.bitwise(Op::Pext, [x, mask]) }

    /// Half of the sum, rounded down, without overflow.
    avg_floor(t, a, b) -> Value { t.average([a, b], false) }

    /// Half of the sum, rounded up, without overflow.
    avg_ceil(t, a, b) -> Value { t.average([a, b], true) }

    /// The distance of two integers, as a type without sign.
    abs_diff(t, a, b) -> Value {
        let (dtype, [a, b]) = t.ints([a, b], &[])?;
        let out = t.emit(|at| word::distance(at, a, b, dtype.signed));

        Ok(t.wrap(out, unsigned(dtype)))
    }

    /// The lower and the upper half of the product. The lower one has no sign.
    mul_wide(t, a, b) -> (Value, Value) {
        let (dtype, [a, b]) = t.ints([a, b], &[])?;
        let [low, high] = t.emit(|at| word::wide_mul(at, a, b, dtype.signed));

        Ok((t.wrap(low, unsigned(dtype)), t.wrap(high, dtype)))
    }

    /// The lower and the upper half of the product without carries, which combines its
    /// parts by exclusive or.
    clmul(t, a, b) -> (Value, Value) {
        let (dtype, [a, b]) = t.ints([a, b], &[])?;
        let [low, high] = t.emit(|at| word::wide_clmul(at, a, b));

        Ok((t.wrap(low, dtype), t.wrap(high, dtype)))
    }

    /// `a + b + carry`, and the carry for the next word of a longer number.
    add_carry(t, a, b, carry) -> (Value, Value) { t.carried([a, b], carry, word::add_carry) }

    /// `a - b - borrow`, and the borrow for the next word of a longer number.
    sub_borrow(t, a, b, borrow) -> (Value, Value) {
        t.carried([a, b], borrow, word::sub_borrow)
    }

    /// `c` and the sum of the products of the four bytes of the words `a` and `b`.
    ///
    /// The bytes of an i32 have a sign, those of a u32 have none. The sum wraps, and is a
    /// u32 if both words are.
    dot4(t, a, b, c) -> Value { t.dot(8, [a, b, c]) }

    /// `c` and the sum of the products of the two halves of the words `a` and `b`, which
    /// are of type i32. The halves have a sign, and the sum wraps.
    dot2(t, a, b, c) -> Value { t.dot(16, [a, b, c]) }

    /// A hash of 32 or 64 bits. Different numbers have different ones.
    mix(t, x) -> Value {
        let (dtype, [x]) = t.ints([x], &[32, 64])?;

        Ok(t.wrap(t.emit(|b| word::mix(b, x)), dtype))
    }

    /// A random number from 0 up to 1, exclusive: f32 from 32 random bits, or f64 from 64.
    uniform(t, bits) -> Value {
        let (dtype, [bits]) = t.ints([bits], &[32, 64])?;
        let to = if dtype.bits() == 32 { DType::F32 } else { DType::F64 };

        Ok(t.wrap(t.emit(|b| word::uniform(b, bits)), to))
    }

    /// Two random numbers with mean 0 and variance 1, from two words of 32 random bits.
    normal(t, a, b) -> (Value, Value) {
        let (_, bits) = t.ints([a, b], &[32])?;
        let [x, y] = t.emit(|b| word::normal(b, bits));

        Ok((t.wrap(x, DType::F32), t.wrap(y, DType::F32)))
    }
}

// Vectors.
functions! {
    /// The lane of a vector that each element of `index` names. The index has any shape,
    /// and names lanes that exist.
    lookup(t, table, index) -> Value {
        let (dtype, table) = t.row(table)?;
        let (_, [index]) = t.ints([index], &[])?;

        Ok(t.wrap(t.emit(|b| b.lookup(table, index)), dtype))
    }

    /// The lanes of a vector where `mask` is true, moved to the front, and then zeros.
    compress(t, x, mask) -> Value { t.masked(x, mask, Builder::compress) }

    /// The first lanes of a vector, moved to the places where `mask` is true. Others are
    /// zero. This undoes [`compress`](Self::compress).
    expand(t, x, mask) -> Value { t.masked(x, mask, word::expand) }
}

// Floats.
functions! {
    /// `a` to the power of `b` for a positive `a`. This allows a faster way, which gives NaN
    /// for others, and which some devices need.
    pow_positive(t, a, b) -> Value {
        let v = t.math(Op::Pow, [a, b])?;
        t.emit(|b| b.func_mut().inst_mut(v.val).flags = Flags::AFN);

        Ok(v)
    }

    /// `a * b + c`, rounded once.
    fma(t, a, b, c) -> Value { t.math(Op::Fma, [a, b, c]) }

    /// The magnitude of `a` with the sign of `b`.
    copysign(t, a, b) -> Value { t.math(Op::CopySign, [a, b]) }

    /// The square root.
    sqrt(t, x) -> Value { t.math(Op::Sqrt, [x]) }

    /// Rounds down.
    floor(t, x) -> Value { t.math(Op::Floor, [x]) }

    /// Rounds up.
    ceil(t, x) -> Value { t.math(Op::Ceil, [x]) }

    /// Rounds to the nearest integer, and to the even one of two.
    round(t, x) -> Value { t.math(Op::Round, [x]) }

    /// Rounds toward zero.
    trunc(t, x) -> Value { t.math(Op::FTrunc, [x]) }

    /// The exponential.
    exp(t, x) -> Value { t.math(Op::Exp, [x]) }

    /// The power of two.
    exp2(t, x) -> Value { t.math(Op::Exp2, [x]) }

    /// The natural logarithm.
    log(t, x) -> Value { t.math(Op::Log, [x]) }

    /// The binary logarithm.
    log2(t, x) -> Value { t.math(Op::Log2, [x]) }

    /// The sine, accurate to two units in the last place in f32 and f64 for angles of any
    /// size. With [`FAST`](crate::FAST) it loses digits beyond 2^20 in f32 and 2^40 in f64,
    /// and from about 2^24 and 2^51 on the result means nothing.
    sin(t, x) -> Value { t.math(Op::Sin, [x]) }

    /// The cosine, with the limits of [`sin`](Self::sin).
    cos(t, x) -> Value { t.math(Op::Cos, [x]) }

    /// The hyperbolic tangent.
    tanh(t, x) -> Value { t.math(Op::Tanh, [x]) }
}

/// Defines functions of floats that consist of several operations.
macro_rules! reals {
    ($($(#[$doc:meta])* $name:ident($($arg:ident),*);)*) => {
        functions! {
            $(
                $(#[$doc])*
                $name(t, $($arg),*) -> Value {
                    t.real([$($arg),*], |b, [$($arg),*], math| math::$name(b, $($arg,)* math))
                }
            )*
        }
    };
}

reals! {
    /// The tangent.
    tan(x);
    /// The inverse sine.
    asin(x);
    /// The inverse cosine.
    acos(x);
    /// The inverse tangent.
    atan(x);
    /// The angle of the point `x, y`, from -pi to pi.
    atan2(y, x);
    /// The sine of `pi * x`, which is exact for angles of any size.
    sinpi(x);
    /// The cosine of `pi * x`.
    cospi(x);
    /// The hyperbolic sine.
    sinh(x);
    /// The hyperbolic cosine.
    cosh(x);
    /// `exp(x) - 1`, without the loss of digits for small numbers.
    expm1(x);
    /// `log(1 + x)`, without the loss of digits for small numbers.
    log1p(x);
    /// The error function.
    erf(x);
    /// The cube root.
    cbrt(x);
    /// `sqrt(x * x + y * y)`, without overflow in between.
    hypot(x, y);
    /// `1 / sqrt(x)`. With [`FAST`](crate::FAST) a CPU improves an estimate instead.
    rsqrt(x);
    /// `1 / (1 + exp(-x))`.
    sigmoid(x);
    /// `log(1 + exp(x))`.
    softplus(x);
    /// `x * (1 + erf(x / sqrt(2))) / 2`. Below zero only the absolute error is small.
    gelu(x);
}

/// Functions that take something else than operands, and what the others share.
impl Trace {
    /// `x / 2**by` for a constant `by`, rounded to the nearest integer, and up in the middle
    /// of two. The result wraps at the width.
    pub fn round_shift(&self, x: impl Into<Operand>, by: u32) -> Res<Value> {
        let (dtype, [x]) = self.ints([x.into()], &[])?;
        if by >= dtype.bits() {
            return Fault::value(format!("{dtype} has no bit {by}"));
        }

        let out = self.emit(|b| word::round_shift(b, x, by, dtype.signed));

        Ok(self.wrap(out, dtype))
    }

    /// Four words of 32 random bits for each counter and key (Philox4x32-10).
    ///
    /// Results of different counters or keys are independent, and equal ones give the same
    /// bits on every device: count elements in the first word, and steps in the second.
    pub fn philox(&self, counter: [Operand; 4], key: [Operand; 2]) -> Res<[Value; 4]> {
        let mut out = [Val::NONE; 6];

        for (slot, x) in out.iter_mut().zip(counter.into_iter().chain(key)) {
            // The sign of an index does not matter.
            *slot = match x {
                Operand::Num(_) => self.convert(x, DType::U32)?,
                _ if x.dtype().elem == Scalar::I32 => self.plain(x)?,
                _ => return Fault::ty("counters and keys have 32 bits"),
            };
        }

        self.fit(&mut out)?;
        let [a, b, c, d, k, l] = out;
        let words = self.emit(|at| word::philox(at, [a, b, c, d], [k, l]));

        Ok(words.map(|v| self.wrap(v, DType::U32)))
    }

    /// Returns integers with one type and shape, whose width is one of `widths` if there
    /// are any.
    fn ints<const N: usize>(&self, args: [Operand; N], widths: &[u32]) -> Res<(DType, [Val; N])> {
        let (dtype, args) = self.alike(args)?;

        if dtype.is_float() || !widths.is_empty() && !widths.contains(&dtype.bits()) {
            return Fault::ty(match widths {
                [] => format!("this works on integers, not on {dtype}"),
                _ => format!("this works on integers of {widths:?} bits, not on {dtype}"),
            });
        }

        Ok((dtype, args))
    }

    /// Appends a function of floats that consists of several operations.
    fn real<const N: usize>(
        &self,
        args: [Operand; N],
        f: impl FnOnce(&mut Builder, [Val; N], Flags) -> Val,
    ) -> Res<Value> {
        let (dtype, args) = self.alike(args)?;
        if !dtype.is_float() {
            return Fault::ty(format!(
                "this works on floats, not on {dtype}: convert with yl.f32(x)"
            ));
        }

        Ok(self.wrap(self.emit(|b| f(b, args, self.0.math)), dtype))
    }

    fn average(&self, args: [Operand; 2], up: bool) -> Res<Value> {
        let (dtype, [x, y]) = self.ints(args, &[])?;
        let out = self.emit(|b| word::average(b, x, y, dtype.signed, up));

        Ok(self.wrap(out, dtype))
    }

    fn carried(
        &self,
        args: [Operand; 2],
        carry: Operand,
        f: fn(&mut Builder, Val, Val, Val) -> [Val; 2],
    ) -> Res<(Value, Value)> {
        let (dtype, [x, y]) = self.ints(args, &[])?;
        let mut args = [x, y, self.boolean(carry)?];
        self.fit(&mut args)?;

        let [x, y, carry] = args;
        let [out, more] = self.emit(|b| f(b, x, y, carry));

        Ok((self.wrap(out, dtype), self.wrap(more, DType::U1)))
    }

    /// Appends the sum of `c` and the products of parts of `a` and `b`.
    fn dot(&self, bits: u32, [a, b, c]: [Operand; 3]) -> Res<Value> {
        let types = [a, b].map(Operand::dtype);
        if types.iter().any(|d| d.elem != Scalar::I32) {
            let [a, b] = types;
            return Fault::ty(format!(
                "this takes words of type i32 or u32, not {a} and {b}"
            ));
        }

        let (op, swap) = match (bits, types.map(|d| d.signed)) {
            (16, [true, true]) => (Op::SDot2, false),
            (16, _) => return Fault::ty("the products of halves need two words of type i32"),
            (_, [false, false]) => (Op::UDot4, false),
            (_, [true, true]) => (Op::SDot4, false),
            (_, [signed, _]) => (Op::USDot4, signed),
        };
        let to = if op == Op::UDot4 {
            DType::U32
        } else {
            DType::I32
        };

        let mut args = [self.plain(a)?, self.plain(b)?, self.convert(c, to)?];
        self.fit(&mut args)?;
        if swap {
            args.swap(0, 1);
        }

        Ok(self.wrap(self.elem(op, &args), to))
    }
}

/// Returns the type without sign.
fn unsigned(dtype: DType) -> DType {
    DType {
        signed: false,
        ..dtype
    }
}
