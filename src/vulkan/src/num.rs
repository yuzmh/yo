//! Operations on numbers.
//!
//! Everything here is straight code on single elements, with the results that
//! [`yo_yl::eval`] defines. SPIR-V leaves much of that open: shifts and conversions
//! out of range, the last digits of quotients and roots, the remainder of negative
//! numbers. The comments say what each instruction does about it.

use yo_yl::{Class, Flags, Op, Scalar};

use crate::{
    emit::Emitter,
    spv::{Capability, Glsl, Id, Spv},
};

const NO_CONTRACTION: u32 = 42;
const NO_SIGNED_WRAP: u32 = 4469;
pub(crate) const NO_UNSIGNED_WRAP: u32 = 4470;

/// Returns the width of the word that holds an integer.
pub(crate) fn room(bits: u32) -> u32 {
    if bits <= 32 { 32 } else { 64 }
}

/// Types and constants.
impl Emitter<'_> {
    pub(crate) fn uint(&mut self, bits: u32) -> Id {
        match bits {
            8 | 16 | 32 => {}
            _ => self.m.require(Capability::Int64),
        }

        self.m.ty(Spv::TypeInt, &[bits, 0])
    }

    pub(crate) fn float(&mut self, bits: u32) -> Id {
        match bits {
            16 => self.m.require(Capability::Float16),
            64 => self.m.require(Capability::Float64),
            _ => {}
        }

        self.m.ty(Spv::TypeFloat, &[bits])
    }

    pub(crate) fn bool(&mut self) -> Id {
        self.m.ty(Spv::TypeBool, &[])
    }

    /// Returns whether registers hold a floating-point type as such.
    pub(crate) fn is_real(&self, elem: Scalar) -> bool {
        match elem {
            Scalar::F16 => self.target.caps.f16,
            Scalar::BF16 => false,
            _ => elem.is_float(),
        }
    }

    /// Returns the type of an element in registers.
    pub(crate) fn ty(&mut self, elem: Scalar) -> Id {
        if elem == Scalar::BOOL {
            self.bool()
        } else if self.is_real(elem) {
            self.float(elem.bits())
        } else {
            self.uint(room(elem.bits()))
        }
    }

    /// Returns a constant of 32 or 64 bits.
    pub(crate) fn int(&mut self, bits: u32, v: u64) -> Id {
        let ty = self.uint(bits);
        let words = [v as u32, (v >> 32) as u32];

        self.m
            .constant(Spv::Constant, ty, &words[..bits as usize / 32])
    }

    pub(crate) fn word(&mut self, v: u32) -> Id {
        self.int(32, u64::from(v))
    }

    /// Returns a floating-point constant.
    pub(crate) fn real(&mut self, elem: Scalar, v: f64) -> Id {
        let bits = yo_yl::eval(Op::FCast, Scalar::F64, elem, &[v.to_bits()]);

        self.constant(elem, bits.expect("conversions always have a result"))
    }

    pub(crate) fn constant(&mut self, elem: Scalar, bits: u64) -> Id {
        let ty = self.ty(elem);
        if elem == Scalar::BOOL {
            let op = [Spv::ConstantFalse, Spv::ConstantTrue][bits as usize & 1];
            return self.m.constant(op, ty, &[]);
        }

        let words = [bits as u32, (bits >> 32) as u32];
        let count = elem.bits().div_ceil(32) as usize;

        self.m.constant(Spv::Constant, ty, &words[..count])
    }
}

/// Conversions between the forms of a number.
impl Emitter<'_> {
    /// Returns a Boolean as a word. Other integers are words already.
    pub(crate) fn widen(&mut self, bits: u32, x: Id) -> Id {
        if bits != 1 {
            return x;
        }

        let (ty, one, zero) = (self.uint(32), self.word(1), self.word(0));

        self.m.op(Spv::Select, ty, &[x, one, zero])
    }

    /// Returns the Boolean that a word stands for, if the integer has one bit.
    pub(crate) fn narrow(&mut self, bits: u32, x: Id) -> Id {
        if bits != 1 {
            return x;
        }

        let (ty, zero) = (self.bool(), self.word(0));

        self.m.op(Spv::INotEqual, ty, &[x, zero])
    }

    /// Clears the bits above the width.
    pub(crate) fn trim(&mut self, bits: u32, x: Id) -> Id {
        if bits == room(bits) {
            return x;
        }

        let ty = self.uint(room(bits));
        let mask = self.int(room(bits), Scalar::int(bits).mask());

        self.m.op(Spv::BitwiseAnd, ty, &[x, mask])
    }

    /// Repeats the sign in the bits above the width.
    pub(crate) fn sign(&mut self, bits: u32, x: Id) -> Id {
        if bits == room(bits) {
            return x;
        }

        let ty = self.uint(room(bits));

        if bits < 32 {
            let (zero, count) = (self.word(0), self.word(bits));
            return self.m.op(Spv::BitFieldSExtract, ty, &[x, zero, count]);
        }

        let shift = self.word(64 - bits);
        let x = self.m.op(Spv::ShiftLeftLogical, ty, &[x, shift]);

        self.m.op(Spv::ShiftRightArithmetic, ty, &[x, shift])
    }

    /// Returns the bits of an element in a word.
    pub(crate) fn bits_of(&mut self, elem: Scalar, x: Id) -> Id {
        let bits = elem.bits();
        if !self.is_real(elem) {
            return self.widen(bits, x);
        }

        let ty = self.uint(room(bits));

        if bits > 16 {
            return self.m.op(Spv::Bitcast, ty, &[x]);
        }

        let half = self.float(16);
        let pair = self.m.ty(Spv::TypeVector, &[half, 2]);
        let zero = self.constant(elem, 0);
        let both = self.m.op(Spv::CompositeConstruct, pair, &[x, zero]);

        self.m.op(Spv::Bitcast, ty, &[both])
    }

    /// Returns the element with the bits of a word.
    pub(crate) fn with_bits(&mut self, elem: Scalar, x: Id) -> Id {
        let bits = elem.bits();
        if !self.is_real(elem) {
            return self.narrow(bits, x);
        }

        let ty = self.ty(elem);

        if bits > 16 {
            return self.m.op(Spv::Bitcast, ty, &[x]);
        }

        let pair = self.m.ty(Spv::TypeVector, &[ty, 2]);
        let both = self.m.op(Spv::Bitcast, pair, &[x]);

        self.m.op(Spv::CompositeExtract, ty, &[both, 0])
    }

    /// Converts between words.
    fn resize(&mut self, from: u32, to: u32, x: Id) -> Id {
        if from == to {
            return x;
        }

        let ty = self.uint(to);

        self.m.op(Spv::UConvert, ty, &[x])
    }

    /// Returns the lower and upper half of a word of 64 bits.
    fn halves(&mut self, x: Id) -> [Id; 2] {
        let word = self.uint(32);
        let pair = self.m.ty(Spv::TypeVector, &[word, 2]);
        let both = self.m.op(Spv::Bitcast, pair, &[x]);

        [0, 1].map(|k| self.m.op(Spv::CompositeExtract, word, &[both, k]))
    }
}

impl Emitter<'_> {
    /// Emits an operation on one element. `from` is the type of the operands, or of
    /// the choices of a `select`.
    pub(crate) fn elem(
        &mut self,
        op: Op,
        flags: Flags,
        from: Scalar,
        to: Scalar,
        args: &[Id],
    ) -> Id {
        match op {
            Op::Select => {
                let ty = self.ty(to);
                self.m.op(Spv::Select, ty, args)
            }

            Op::Bitcast => {
                let bits = self.bits_of(from, args[0]);
                self.with_bits(to, bits)
            }

            Op::Zext | Op::Sext | Op::Trunc => self.int_cast(op, from.bits(), to.bits(), args[0]),
            Op::SToF | Op::UToF => self.int_to_float(op, from.bits(), to, args[0]),
            Op::FToS | Op::FToU => self.float_to_int(op == Op::FToS, from, to.bits(), args[0]),
            Op::FCast => self.float_cast(from, to, args[0]),
            _ if from == Scalar::BOOL => self.bool_op(op, args),
            _ if op.has(Class::CMP) => self.compare(op, from, args),
            _ if from.is_float() => self.float_op(op, flags, from, args),

            _ => {
                let bits = from.bits();
                let out = self.int_op(op, flags, bits, args);
                let kept = flags.has(Flags::NUW) || is_bounded(op);
                if kept { out } else { self.trim(bits, out) }
            }
        }
    }

    fn int_cast(&mut self, op: Op, from: u32, to: u32, x: Id) -> Id {
        let mut x = self.widen(from, x);
        if op == Op::Sext {
            x = self.sign(from, x);

            if room(from) != room(to) {
                let ty = self.uint(room(to));
                x = self.m.op(Spv::SConvert, ty, &[x]);
            }
        } else {
            x = self.resize(room(from), room(to), x);
        }

        if op != Op::Zext {
            x = self.trim(to, x);
        }

        self.narrow(to, x)
    }

    fn int_to_float(&mut self, op: Op, from: u32, to: Scalar, x: Id) -> Id {
        let mut x = self.widen(from, x);
        let ty = self.ty(to);

        if op == Op::UToF {
            return self.m.op(Spv::ConvertUToF, ty, &[x]);
        }

        x = self.sign(from, x);

        self.m.op(Spv::ConvertSToF, ty, &[x])
    }

    /// Converts with saturation. SPIR-V only converts numbers that fit, so that the
    /// others, and NaN, become a zero first.
    fn float_to_int(&mut self, signed: bool, from: Scalar, to: u32, x: Id) -> Id {
        let word = room(to);
        let (bool, ty, float) = (self.bool(), self.uint(word), self.ty(from));
        let magnitude = if signed { to - 1 } else { to };

        let least = if signed {
            -(2f64.powi(magnitude as i32))
        } else {
            0.0
        };

        let ones = Scalar::int(to).mask() >> u32::from(signed);

        let lo = self.real(from, least);
        let hi = self.real(from, 2f64.powi(magnitude as i32));

        let above = self.m.op(Spv::FOrdLessThan, bool, &[lo, x]);
        let below = self.m.op(Spv::FOrdLessThan, bool, &[x, hi]);
        let fits = self.m.op(Spv::LogicalAnd, bool, &[above, below]);

        let zero = self.real(from, 0.0);
        let safe = self.m.op(Spv::Select, float, &[fits, x, zero]);

        let op = if signed {
            Spv::ConvertFToS
        } else {
            Spv::ConvertFToU
        };

        let mut out = self.m.op(op, ty, &[safe]);

        let most = self.int(word, ones);
        let over = self.m.op(Spv::FOrdLessThanEqual, bool, &[hi, x]);
        out = self.m.op(Spv::Select, ty, &[over, most, out]);

        if signed {
            let least = self.int(word, !ones);
            let under = self.m.op(Spv::FOrdLessThanEqual, bool, &[x, lo]);
            out = self.m.op(Spv::Select, ty, &[under, least, out]);
            out = self.trim(to, out);
        }

        self.narrow(to, out)
    }

    fn float_cast(&mut self, from: Scalar, to: Scalar, x: Id) -> Id {
        let ty = self.ty(to);
        if (from, to) == (Scalar::F64, Scalar::F16) && self.is_real(to) {
            let x = self.bounded(x);
            return self.m.op(Spv::FConvert, ty, &[x]);
        }

        if self.is_real(from) && self.is_real(to) {
            return self.m.op(Spv::FConvert, ty, &[x]);
        }

        // Without half precision, only these two convert it.
        let single = self.float(32);
        let pair = self.m.ty(Spv::TypeVector, &[single, 2]);

        if from == Scalar::F16 {
            let both = self.m.glsl(Glsl::UnpackHalf, pair, &[x]);
            return self.m.op(Spv::CompositeExtract, ty, &[both, 0]);
        }

        let zero = self.real(Scalar::F32, 0.0);
        let both = self.m.op(Spv::CompositeConstruct, pair, &[x, zero]);

        self.m.glsl(Glsl::PackHalf, ty, &[both])
    }

    /// Replaces numbers of double precision that are far above half precision by
    /// infinity. Mesa converts through single precision, and turns the greatest ones
    /// into a NaN.
    fn bounded(&mut self, mut x: Id) -> Id {
        const F64: Scalar = Scalar::F64;
        let (ty, bool) = (self.ty(F64), self.bool());
        let far = [1e6, -1e6].map(|v| self.real(F64, v));
        let ends = [f64::INFINITY, f64::NEG_INFINITY].map(|v| self.real(F64, v));

        let over = self.m.op(Spv::FOrdLessThan, bool, &[far[0], x]);
        let under = self.m.op(Spv::FOrdLessThan, bool, &[x, far[1]]);
        x = self.m.op(Spv::Select, ty, &[over, ends[0], x]);

        self.m.op(Spv::Select, ty, &[under, ends[1], x])
    }

    fn compare(&mut self, op: Op, from: Scalar, args: &[Id]) -> Id {
        let ty = self.bool();
        let mut args = [args[0], args[1]];

        if matches!(op, Op::Slt | Op::Sle) {
            args = args.map(|x| self.sign(from.bits(), x));
        }

        let code = match op {
            Op::Eq => Spv::IEqual,
            Op::Ne => Spv::INotEqual,
            Op::Ult => Spv::ULessThan,
            Op::Ule => Spv::ULessThanEqual,
            Op::Slt => Spv::SLessThan,
            Op::Sle => Spv::SLessThanEqual,
            Op::FEq => Spv::FOrdEqual,
            Op::FNe => Spv::FUnordNotEqual,
            Op::FLt => Spv::FOrdLessThan,
            _ => Spv::FOrdLessThanEqual,
        };

        self.m.op(code, ty, &args)
    }

    /// Integers of one bit follow their truth tables. Signed, a one is -1.
    fn bool_op(&mut self, op: Op, args: &[Id]) -> Id {
        let ty = self.bool();
        let (a, b) = (args[0], args.get(1).copied().unwrap_or(0));

        let (code, a, b) = match op {
            Op::Add | Op::Sub | Op::Xor | Op::Ne => (Spv::LogicalNotEqual, a, b),
            Op::Eq => (Spv::LogicalEqual, a, b),
            Op::Mul | Op::And | Op::UMin | Op::SMax => (Spv::LogicalAnd, a, b),
            Op::Or | Op::UMax | Op::SMin | Op::UAddSat | Op::SAddSat => (Spv::LogicalOr, a, b),

            Op::Ult => (Spv::LogicalAnd, self.not(a), b),
            Op::Ule => (Spv::LogicalOr, self.not(a), b),
            Op::Slt | Op::USubSat | Op::SSubSat => (Spv::LogicalAnd, a, self.not(b)),
            Op::Sle => (Spv::LogicalOr, a, self.not(b)),

            Op::Clz | Op::Ctz => return self.not(a),

            Op::MulHiU | Op::MulHiS | Op::URem | Op::SRem => {
                return self.constant(Scalar::BOOL, 0);
            }

            // A divisor can only be 1, and a shift only 0.
            _ => return a,
        };

        self.m.op(code, ty, &[a, b])
    }

    fn not(&mut self, x: Id) -> Id {
        let ty = self.bool();

        self.m.op(Spv::LogicalNot, ty, &[x])
    }
}

/// Returns whether the result needs no more bits than the operands.
fn is_bounded(op: Op) -> bool {
    matches!(
        op,
        Op::And
            | Op::Or
            | Op::Xor
            | Op::UDiv
            | Op::URem
            | Op::LShr
            | Op::UMin
            | Op::UMax
            | Op::UAddSat
            | Op::USubSat
            | Op::Popcnt
            | Op::Clz
            | Op::Ctz
            | Op::BitRev
    )
}

/// Integers of more than one bit.
impl Emitter<'_> {
    /// Returns a word whose upper bits may be wrong, unless the operation is
    /// [bounded](is_bounded).
    fn int_op(&mut self, op: Op, flags: Flags, bits: u32, args: &[Id]) -> Id {
        let word = room(bits);
        let ty = self.uint(word);
        let (a, b) = (args[0], args.get(1).copied().unwrap_or(0));

        let direct = match op {
            Op::Add => Spv::IAdd,
            Op::Sub => Spv::ISub,
            Op::Mul => Spv::IMul,
            Op::And => Spv::BitwiseAnd,
            Op::Or => Spv::BitwiseOr,
            Op::Xor => Spv::BitwiseXor,
            Op::Shl => Spv::ShiftLeftLogical,
            Op::LShr => Spv::ShiftRightLogical,
            Op::UDiv => Spv::UDiv,
            Op::URem => Spv::UMod,

            Op::UMin => return self.m.glsl(Glsl::UMin, ty, &[a, b]),
            Op::UMax => return self.m.glsl(Glsl::UMax, ty, &[a, b]),
            Op::MulHiU | Op::MulHiS => return self.upper_product(op == Op::MulHiS, bits, a, b),
            Op::Popcnt | Op::Clz | Op::Ctz | Op::BitRev => return self.bit_op(op, bits, a),
            Op::Fshl => return self.funnel(bits, a, b, args[2]),

            Op::UDot4 | Op::SDot4 | Op::USDot4 => return self.dot(op, a, b, args[2]),

            Op::USubSat => {
                let least = self.m.glsl(Glsl::UMin, ty, &[a, b]);
                return self.m.op(Spv::ISub, ty, &[a, least]);
            }

            Op::UAddSat => {
                // The complement of `a` is what still fits.
                let mask = self.int(word, Scalar::int(bits).mask());
                let left = self.m.op(Spv::BitwiseXor, ty, &[a, mask]);
                let least = self.m.glsl(Glsl::UMin, ty, &[b, left]);

                return self.m.op(Spv::IAdd, ty, &[a, least]);
            }

            Op::AShr => {
                let a = self.sign(bits, a);
                return self.m.op(Spv::ShiftRightArithmetic, ty, &[a, b]);
            }

            _ => {
                let (a, b) = (self.sign(bits, a), self.sign(bits, b));
                return self.signed_op(op, bits, a, b);
            }
        };

        let out = self.m.op(direct, ty, &[a, b]);
        if bits == word && matches!(op, Op::Add | Op::Sub | Op::Mul | Op::Shl) {
            // The driver folds a sum into an address if it cannot wrap.
            for (flag, promise) in [(Flags::NSW, NO_SIGNED_WRAP), (Flags::NUW, NO_UNSIGNED_WRAP)] {
                if flags.has(flag) {
                    self.m.decorate(&[out, promise]);
                }
            }
        }

        out
    }

    /// Emits an operation on numbers whose sign was extended.
    fn signed_op(&mut self, op: Op, bits: u32, a: Id, b: Id) -> Id {
        let word = room(bits);
        let ty = self.uint(word);

        match op {
            Op::SMin => self.m.glsl(Glsl::SMin, ty, &[a, b]),
            Op::SMax => self.m.glsl(Glsl::SMax, ty, &[a, b]),
            Op::SDiv => self.m.op(Spv::SDiv, ty, &[a, b]),

            Op::SRem => {
                // The remainder of SPIR-V is only defined for positive numbers.
                let quotient = self.m.op(Spv::SDiv, ty, &[a, b]);
                let product = self.m.op(Spv::IMul, ty, &[quotient, b]);
                self.m.op(Spv::ISub, ty, &[a, product])
            }

            _ => {
                let code = if op == Op::SAddSat {
                    Spv::IAdd
                } else {
                    Spv::ISub
                };

                let sum = self.m.op(code, ty, &[a, b]);
                self.saturate(op, bits, [a, b, sum])
            }
        }
    }

    /// Replaces a signed sum or difference beyond the limits by the limit.
    fn saturate(&mut self, op: Op, bits: u32, [a, b, sum]: [Id; 3]) -> Id {
        let word = room(bits);
        let ty = self.uint(word);
        let most = self.int(word, Scalar::int(bits).mask() >> 1);

        if bits < word {
            let least = self.int(word, !(Scalar::int(bits).mask() >> 1));
            let low = self.m.glsl(Glsl::SMax, ty, &[sum, least]);

            return self.m.glsl(Glsl::SMin, ty, &[low, most]);
        }

        // The result left the range if its sign differs from that of `a`, while `b`
        // moved it the other way.
        let (bool, zero) = (self.bool(), self.int(word, 0));
        let turned = self.m.op(Spv::BitwiseXor, ty, &[a, sum]);

        let toward = if op == Op::SAddSat {
            self.m.op(Spv::BitwiseXor, ty, &[b, sum])
        } else {
            self.m.op(Spv::BitwiseXor, ty, &[a, b])
        };

        let both = self.m.op(Spv::BitwiseAnd, ty, &[turned, toward]);
        let over = self.m.op(Spv::SLessThan, bool, &[both, zero]);

        let last = self.int(word, u64::from(word - 1));
        let sign = self.m.op(Spv::ShiftRightArithmetic, ty, &[a, last]);
        let limit = self.m.op(Spv::BitwiseXor, ty, &[sign, most]);

        self.m.op(Spv::Select, ty, &[over, limit, sum])
    }

    fn upper_product(&mut self, signed: bool, bits: u32, a: Id, b: Id) -> Id {
        let word = room(bits);
        let ty = self.uint(word);
        let (mut a, mut b) = (a, b);

        if signed {
            (a, b) = (self.sign(bits, a), self.sign(bits, b));
        }

        if bits <= 16 {
            let product = self.m.op(Spv::IMul, ty, &[a, b]);
            let shift = self.word(bits);

            return self.trimmed_shift(bits, product, shift);
        }

        let pair = self.m.ty(Spv::TypeStruct, &[ty, ty]);
        let code = if signed {
            Spv::SMulExtended
        } else {
            Spv::UMulExtended
        };

        let both = self.m.op(code, pair, &[a, b]);
        let high = self.m.op(Spv::CompositeExtract, ty, &[both, 1]);

        if bits == word {
            return high;
        }

        let low = self.m.op(Spv::CompositeExtract, ty, &[both, 0]);
        let (left, right) = (self.word(word - bits), self.word(bits));
        let high = self.m.op(Spv::ShiftLeftLogical, ty, &[high, left]);
        let low = self.m.op(Spv::ShiftRightLogical, ty, &[low, right]);

        self.m.op(Spv::BitwiseOr, ty, &[high, low])
    }

    /// Returns the sum of four products of bytes and a word.
    fn dot(&mut self, op: Op, a: Id, b: Id, sum: Id) -> Id {
        self.m.require(Capability::DotProduct);
        self.m.require(Capability::DotProductPacked);

        let code = match op {
            Op::UDot4 => Spv::UDot,
            Op::SDot4 => Spv::SDot,
            // The first operand has the sign.
            _ => Spv::SUDot,
        };
        let [a, b] = if op == Op::USDot4 { [b, a] } else { [a, b] };

        // The last operand tells that a word has four bytes.
        let ty = self.uint(32);
        let out = self.m.op(code, ty, &[a, b, 0]);

        self.m.op(Spv::IAdd, ty, &[out, sum])
    }

    fn trimmed_shift(&mut self, bits: u32, x: Id, shift: Id) -> Id {
        let ty = self.uint(room(bits));
        let out = self.m.op(Spv::ShiftRightLogical, ty, &[x, shift]);

        self.trim(bits, out)
    }

    /// Counts or reverses bits, for which SPIR-V only has words of 32 bits.
    fn bit_op(&mut self, op: Op, bits: u32, x: Id) -> Id {
        let small = self.uint(32);
        if room(bits) == 32 {
            return self.bit_op_word(op, bits, x);
        }

        let ty = self.uint(64);
        let [low, high] = self.halves(x);

        if op == Op::BitRev {
            let [low, high] = [low, high].map(|x| self.m.op(Spv::BitReverse, small, &[x]));
            let pair = self.m.ty(Spv::TypeVector, &[small, 2]);
            let both = self.m.op(Spv::CompositeConstruct, pair, &[high, low]);
            let out = self.m.op(Spv::Bitcast, ty, &[both]);
            let shift = self.word(64 - bits);

            return self.m.op(Spv::ShiftRightLogical, ty, &[out, shift]);
        }

        let [a, b] = [low, high].map(|x| self.bit_op_word(op, 32, x));
        let out = if op == Op::Popcnt {
            self.m.op(Spv::IAdd, small, &[a, b])
        } else {
            // The half where the count starts decides, unless it is zero.
            let (first, near, far) = if op == Op::Ctz {
                (low, a, b)
            } else {
                (high, b, a)
            };

            let (bool, zero, half) = (self.bool(), self.word(0), self.word(32));
            let more = self.m.op(Spv::IAdd, small, &[far, half]);
            let empty = self.m.op(Spv::IEqual, bool, &[first, zero]);
            let count = self.m.op(Spv::Select, small, &[empty, more, near]);

            let limit = self.word(if op == Op::Ctz { bits } else { 64 - bits });
            if op == Op::Ctz {
                self.m.glsl(Glsl::UMin, small, &[count, limit])
            } else {
                self.m.op(Spv::ISub, small, &[count, limit])
            }
        };

        self.resize(32, 64, out)
    }

    fn bit_op_word(&mut self, op: Op, bits: u32, x: Id) -> Id {
        let ty = self.uint(32);

        match op {
            Op::Popcnt => self.m.op(Spv::BitCount, ty, &[x]),

            // Without any bit set, the next two find -1.
            Op::Ctz => {
                let first = self.m.glsl(Glsl::FindILsb, ty, &[x]);
                let limit = self.word(bits);
                self.m.glsl(Glsl::UMin, ty, &[first, limit])
            }

            Op::Clz => {
                let first = self.m.glsl(Glsl::FindUMsb, ty, &[x]);
                let last = self.word(bits - 1);
                self.m.op(Spv::ISub, ty, &[last, first])
            }

            _ => {
                let out = self.m.op(Spv::BitReverse, ty, &[x]);
                let shift = self.word(32 - bits);
                self.m.op(Spv::ShiftRightLogical, ty, &[out, shift])
            }
        }
    }

    /// Returns the upper bits of `a:b` shifted to the left.
    fn funnel(&mut self, bits: u32, a: Id, b: Id, shift: Id) -> Id {
        let word = room(bits);
        let ty = self.uint(word);
        let [width, last, one] = [bits, bits - 1, 1].map(|n| self.int(word, u64::from(n)));

        // Two steps to the right, as one by the whole width is undefined.
        let shift = self.m.op(Spv::UMod, ty, &[shift, width]);
        let rest = self.m.op(Spv::ISub, ty, &[last, shift]);
        let high = self.m.op(Spv::ShiftLeftLogical, ty, &[a, shift]);
        let low = self.m.op(Spv::ShiftRightLogical, ty, &[b, one]);
        let low = self.m.op(Spv::ShiftRightLogical, ty, &[low, rest]);

        self.m.op(Spv::BitwiseOr, ty, &[high, low])
    }
}

/// Floating-point numbers.
impl Emitter<'_> {
    fn float_op(&mut self, op: Op, flags: Flags, elem: Scalar, args: &[Id]) -> Id {
        let ty = self.ty(elem);
        let caps = &self.target.caps;

        let native = match op {
            Op::FAdd => return self.arithmetic(Spv::FAdd, flags, elem, args),
            Op::FSub => return self.arithmetic(Spv::FSub, flags, elem, args),
            Op::FMul => return self.arithmetic(Spv::FMul, flags, elem, args),
            Op::FDiv | Op::Sqrt => return self.root_or_quotient(op, flags, elem, args),
            Op::FNeg => return self.m.op(Spv::FNegate, ty, args),
            Op::CopySign => return self.copy_sign(elem, args),

            Op::Fma if self.target.fma => {
                self.m.require_from("SPV_KHR_fma", Capability::Fma);
                return self.m.op(Spv::FmaKHR, ty, args);
            }

            Op::Pow if !flags.has(Flags::AFN) => return self.power(elem, args),

            Op::Exp | Op::Exp2 | Op::Log | Op::Log2 | Op::Sin | Op::Cos | Op::Tanh | Op::Pow => {
                return self.function(op, elem, args);
            }

            // The device may round the product, unless a wider type holds it.
            Op::Fma if elem == Scalar::F16 && !flags.has(Flags::CONTRACT) && caps.f64 => {
                let args = [0, 1, 2].map(|k| self.convert(elem, Scalar::F64, args[k]));
                let double = self.ty(Scalar::F64);
                let out = self.m.glsl(Glsl::Fma, double, &args);

                return self.float_cast(Scalar::F64, elem, out);
            }

            Op::Fma => Glsl::Fma,
            Op::FMin if flags.has(Flags::NNAN) => Glsl::FMin,
            Op::FMax if flags.has(Flags::NNAN) => Glsl::FMax,
            Op::FMin => Glsl::NMin,
            Op::FMax => Glsl::NMax,
            Op::FAbs => Glsl::FAbs,
            Op::Floor => Glsl::Floor,
            Op::Ceil => Glsl::Ceil,
            Op::Round => Glsl::RoundEven,
            Op::FTrunc => Glsl::Trunc,
            op => unreachable!("{op:?} works on integers"),
        };

        self.m.glsl(native, ty, args)
    }

    /// Emits an operation that the driver may only regroup and fuse if the flags
    /// permit both, as SPIR-V does not tell them apart.
    pub(crate) fn arithmetic(&mut self, op: Spv, flags: Flags, elem: Scalar, args: &[Id]) -> Id {
        let ty = self.ty(elem);
        let out = self.m.op(op, ty, args);

        if !flags.has(Flags::CONTRACT | Flags::REASSOC) {
            self.m.decorate(&[out, NO_CONTRACTION]);
        }

        out
    }

    /// Vulkan permits errors of a few places in quotients and roots. Double
    /// precision is so much finer than the narrower types that rounding its result
    /// gives the exact one.
    fn root_or_quotient(&mut self, op: Op, flags: Flags, elem: Scalar, args: &[Id]) -> Id {
        let free = flags.has(Flags::AFN) || op == Op::FDiv && flags.has(Flags::ARCP);
        let wide = elem != Scalar::F64 && !free && self.target.caps.f64;
        let ty = self.ty(elem);
        let inner = if wide { Scalar::F64 } else { elem };

        let exact = elem == Scalar::F64 && !free && self.target.caps.i64;
        if exact && op == Op::FDiv {
            return self.exact_quotient(args[0], args[1]);
        }

        let args: Vec<Id> = (args.iter())
            .map(|&x| self.convert(elem, inner, x))
            .collect();

        let flags = if free { flags } else { Flags::NONE };
        let out = if op == Op::FDiv {
            self.arithmetic(Spv::FDiv, flags, inner, &args)
        } else {
            self.root(inner, free, args[0])
        };

        if wide {
            self.m.op(Spv::FConvert, ty, &[out])
        } else {
            out
        }
    }

    /// Returns the root, which SPIR-V leaves open for negative numbers.
    fn root(&mut self, elem: Scalar, free: bool, x: Id) -> Id {
        let (ty, bool) = (self.ty(elem), self.bool());
        if free {
            return self.m.glsl(Glsl::Sqrt, ty, &[x]);
        }

        let out = if elem == Scalar::F64 && self.target.caps.i64 {
            self.exact_root(x)
        } else {
            self.m.glsl(Glsl::Sqrt, ty, &[x])
        };

        let [zero, nan] = [0.0, f64::NAN].map(|v| self.real(elem, v));
        let below = self.m.op(Spv::FOrdLessThan, bool, &[x, zero]);

        self.m.op(Spv::Select, ty, &[below, nan, out])
    }

    fn convert(&mut self, from: Scalar, to: Scalar, x: Id) -> Id {
        if from == to {
            return x;
        }

        let ty = self.ty(to);

        self.m.op(Spv::FConvert, ty, &[x])
    }

    fn copy_sign(&mut self, elem: Scalar, args: &[Id]) -> Id {
        let word = room(elem.bits());
        let ty = self.uint(word);
        let [a, b] = [args[0], args[1]].map(|x| self.bits_of(elem, x));
        let rest = self.int(word, elem.mask() >> 1);
        let sign = self.int(word, 1 << (elem.bits() - 1));

        let a = self.m.op(Spv::BitwiseAnd, ty, &[a, rest]);
        let b = self.m.op(Spv::BitwiseAnd, ty, &[b, sign]);
        let out = self.m.op(Spv::BitwiseOr, ty, &[a, b]);

        self.with_bits(elem, out)
    }

    /// Calls a function of the driver, in single precision.
    fn function(&mut self, op: Op, elem: Scalar, args: &[Id]) -> Id {
        let ty = self.ty(Scalar::F32);
        let args: Vec<Id> = (args.iter())
            .map(|&x| self.convert(elem, Scalar::F32, x))
            .collect();

        let native = match op {
            Op::Exp => Glsl::Exp,
            Op::Exp2 => Glsl::Exp2,
            Op::Log => Glsl::Log,
            Op::Log2 => Glsl::Log2,
            Op::Sin => Glsl::Sin,
            Op::Cos => Glsl::Cos,
            Op::Tanh => Glsl::Tanh,
            _ => Glsl::Pow,
        };

        let out = self.m.glsl(native, ty, &args);

        self.convert(Scalar::F32, elem, out)
    }

    /// Returns a power with the special cases of IEEE 754. Its last digits are those
    /// of the exponential and logarithm of the driver.
    fn power(&mut self, elem: Scalar, args: &[Id]) -> Id {
        const F32: Scalar = Scalar::F32;
        let [x, y] = [args[0], args[1]].map(|v| self.convert(elem, F32, v));
        let (ty, bool) = (self.ty(F32), self.bool());
        let [zero, half, one] = [0.0, 0.5, 1.0].map(|v| self.real(F32, v));
        let [least, nan] = [f64::NEG_INFINITY, f64::NAN].map(|v| self.real(F32, v));

        // The magnitude, which is 1 for a base of 1 and an exponent of 0.
        let base = self.m.glsl(Glsl::FAbs, ty, &[x]);
        let log = self.m.glsl(Glsl::Log2, ty, &[base]);
        let log = self.arithmetic(Spv::FMul, Flags::NONE, F32, &[y, log]);
        let size = self.m.glsl(Glsl::Exp2, ty, &[log]);

        let flat = self.m.op(Spv::FOrdEqual, bool, &[y, zero]);
        let unit = self.m.op(Spv::FOrdEqual, bool, &[base, one]);
        let number = self.m.op(Spv::FOrdEqual, bool, &[y, y]);
        let same = self.m.op(Spv::FOrdEqual, bool, &[x, one]);

        let unit = self.m.op(Spv::LogicalAnd, bool, &[unit, number]);
        let ones = self.m.op(Spv::LogicalOr, bool, &[flat, unit]);
        let ones = self.m.op(Spv::LogicalOr, bool, &[ones, same]);
        let size = self.m.op(Spv::Select, ty, &[ones, one, size]);

        // An odd exponent keeps the sign, and a fraction has no power below zero.
        let whole = self.is_whole(y);
        let halved = self.arithmetic(Spv::FMul, Flags::NONE, F32, &[y, half]);
        let even = self.is_whole(halved);
        let uneven = self.not(even);

        let odd = self.m.op(Spv::LogicalAnd, bool, &[whole, uneven]);
        let signed = self.elem(Op::CopySign, Flags::NONE, F32, F32, &[size, x]);
        let out = self.m.op(Spv::Select, ty, &[odd, signed, size]);

        let finite = self.m.op(Spv::FOrdLessThan, bool, &[least, x]);
        let below = self.m.op(Spv::FOrdLessThan, bool, &[x, zero]);
        let below = self.m.op(Spv::LogicalAnd, bool, &[finite, below]);

        let broken = self.not(whole);
        let none = self.m.op(Spv::LogicalAnd, bool, &[below, broken]);
        let out = self.m.op(Spv::Select, ty, &[none, nan, out]);

        self.convert(F32, elem, out)
    }

    fn is_whole(&mut self, x: Id) -> Id {
        let (ty, bool) = (self.ty(Scalar::F32), self.bool());
        let near = self.m.glsl(Glsl::Trunc, ty, &[x]);

        self.m.op(Spv::FOrdEqual, bool, &[near, x])
    }
}
