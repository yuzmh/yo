//! Functions of elements: their types, and their code.

use yo_yl::{Builder, Flags, Op, Scalar, Ty, Val};

use crate::DType;

/// Declares [`Fun`] and the names of its members.
macro_rules! funs {
    ($($(#[$doc:meta])* $name:ident $text:literal $arity:literal;)*) => {
        /// A function that works on each element.
        ///
        /// All operands have one type, but the condition of [`Fun::Where`] is a
        /// Boolean. Comparisons give Booleans, and others the type of the operands.
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum Fun {
            $($(#[$doc])* $name,)*
        }

        impl Fun {
            /// Returns the function with a name, such as `sqrt`.
            pub fn named(name: &str) -> Option<Self> {
                match name {
                    $($text => Some(Self::$name),)*
                    _ => None,
                }
            }

            /// Returns the name.
            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$name => $text,)*
                }
            }

            /// Returns the number of operands.
            pub fn arity(self) -> usize {
                match self {
                    $(Self::$name => $arity,)*
                }
            }
        }
    };
}

funs! {
    /// Changes the sign.
    Neg "neg" 1;
    /// The magnitude.
    Abs "abs" 1;
    /// Flips each bit of an integer.
    Not "not" 1;
    /// The square root.
    Sqrt "sqrt" 1;
    /// The natural exponential.
    Exp "exp" 1;
    /// A power of two.
    Exp2 "exp2" 1;
    /// The natural logarithm.
    Log "log" 1;
    /// The binary logarithm.
    Log2 "log2" 1;
    /// The sine.
    Sin "sin" 1;
    /// The cosine.
    Cos "cos" 1;
    /// The hyperbolic tangent.
    Tanh "tanh" 1;
    /// Rounds down.
    Floor "floor" 1;
    /// Rounds up.
    Ceil "ceil" 1;
    /// Rounds to nearest, ties to even.
    Round "round" 1;
    /// Rounds toward zero.
    Trunc "trunc" 1;

    /// The sum.
    Add "add" 2;
    /// The difference.
    Sub "sub" 2;
    /// The product.
    Mul "mul" 2;
    /// The quotient of floats.
    Div "div" 2;
    /// The quotient, rounded down. That of an integer by zero is zero.
    FloorDiv "floordiv" 2;
    /// What [`Fun::FloorDiv`] leaves, with the sign of the divisor.
    Mod "mod" 2;
    /// The power. Integers take constants from 0 on.
    Pow "pow" 2;
    /// The smaller one, which is never a NaN if the other is none.
    Min "min" 2;
    /// The larger one, which is never a NaN if the other is none.
    Max "max" 2;
    /// Bits that both have.
    And "and" 2;
    /// Bits that one of both has.
    Or "or" 2;
    /// Bits that differ.
    Xor "xor" 2;
    /// Shifts to the left. All bits are lost from the width on.
    Shl "shl" 2;
    /// Shifts to the right, and keeps the sign.
    Shr "shr" 2;
    /// The upper half of the product of integers.
    MulHi "mulhi" 2;
    /// Equal.
    Eq "eq" 2;
    /// Not equal.
    Ne "ne" 2;
    /// Less than.
    Lt "lt" 2;
    /// Less than or equal.
    Le "le" 2;

    /// The second operand where the first is true, else the third.
    Where "where" 3;
}

impl Fun {
    /// Returns whether the function compares.
    pub fn compares(self) -> bool {
        matches!(self, Self::Eq | Self::Ne | Self::Lt | Self::Le)
    }

    /// Returns whether the function has a meaning for a type.
    pub fn takes(self, dtype: DType) -> bool {
        use Fun::*;

        match self {
            Sqrt | Exp | Exp2 | Log | Log2 | Sin | Cos | Tanh | Div => dtype.is_float(),
            Not | And | Or | Xor | Shl | Shr | MulHi => !dtype.is_float(),
            _ => true,
        }
    }

    /// Returns the type of the result.
    pub fn result(self, dtype: DType) -> DType {
        if self.compares() { DType::U1 } else { dtype }
    }

    /// Returns the operation of Yolang, if there is a single one.
    pub(crate) fn op(self, dtype: DType) -> Option<Op> {
        use Fun::*;

        let by_sign = |s, u| Some(if dtype.signed { s } else { u });

        if dtype.is_float() {
            return Some(match self {
                Neg => Op::FNeg,
                Abs => Op::FAbs,
                Sqrt => Op::Sqrt,
                Exp => Op::Exp,
                Exp2 => Op::Exp2,
                Log => Op::Log,
                Log2 => Op::Log2,
                Sin => Op::Sin,
                Cos => Op::Cos,
                Tanh => Op::Tanh,
                Floor => Op::Floor,
                Ceil => Op::Ceil,
                Round => Op::Round,
                Trunc => Op::FTrunc,
                Add => Op::FAdd,
                Sub => Op::FSub,
                Mul => Op::FMul,
                Div => Op::FDiv,
                Pow => Op::Pow,
                Min => Op::FMin,
                Max => Op::FMax,
                Eq => Op::FEq,
                Ne => Op::FNe,
                Lt => Op::FLt,
                Le => Op::FLe,
                Where => Op::Select,
                Not | FloorDiv | Mod | And | Or | Xor | Shl | Shr | MulHi => return None,
            });
        }

        match self {
            Add => Some(Op::Add),
            Sub => Some(Op::Sub),
            Mul => Some(Op::Mul),
            And => Some(Op::And),
            Or => Some(Op::Or),
            Xor => Some(Op::Xor),
            Eq => Some(Op::Eq),
            Ne => Some(Op::Ne),
            Min => by_sign(Op::SMin, Op::UMin),
            Max => by_sign(Op::SMax, Op::UMax),
            MulHi => by_sign(Op::MulHiS, Op::MulHiU),
            Lt => by_sign(Op::Slt, Op::Ult),
            Le => by_sign(Op::Sle, Op::Ule),
            Where => Some(Op::Select),
            _ => None,
        }
    }

    /// Appends the function. The operands have one shape and the type `dtype`.
    pub(crate) fn emit(self, b: &mut Builder, dtype: DType, args: &[Val]) -> Val {
        if let Some(op) = self.op(dtype) {
            return b.elem(op, args, Flags::NONE);
        }

        let x = args[0];
        let ty = b.ty(x).with(dtype.elem);

        match self {
            Self::Neg => {
                let zero = b.bits(ty, 0);
                b.binary(Op::Sub, zero, x)
            }

            Self::Abs if dtype.signed => {
                let zero = b.bits(ty, 0);
                let minus = b.binary(Op::Sub, zero, x);
                b.binary(Op::SMax, x, minus)
            }

            Self::Not => {
                let ones = b.bits(ty, dtype.elem.mask());
                b.binary(Op::Xor, x, ones)
            }

            Self::FloorDiv | Self::Mod if dtype.is_float() => {
                let quot = b.binary(Op::FDiv, x, args[1]);
                let quot = b.unary(Op::Floor, quot);
                if self == Self::FloorDiv {
                    return quot;
                }

                let whole = b.binary(Op::FMul, quot, args[1]);
                b.binary(Op::FSub, x, whole)
            }

            Self::FloorDiv => divide(b, dtype, x, args[1], false),
            Self::Mod => divide(b, dtype, x, args[1], true),
            Self::Shl | Self::Shr => shift(b, dtype, x, args[1], self == Self::Shl),
            Self::Pow => power(b, x, args[1]),

            // Integers are round already.
            _ => x,
        }
    }
}

/// Divides integers and rounds down. Yolang leaves the division by zero and that of the
/// least number by -1 undefined, so the divisor is 1 in their place.
fn divide(b: &mut Builder, dtype: DType, x: Val, y: Val, rest: bool) -> Val {
    let ty = b.ty(x);
    let zero = b.bits(ty, 0);
    let one = b.bits(ty, 1);
    let known = b.func().bits(y).filter(|&n| n != 0);

    if !dtype.signed {
        let by_zero = b.binary(Op::Eq, y, zero);
        let safe = match known {
            Some(_) => y,
            None => b.select(by_zero, one, y),
        };
        let out = b.binary(if rest { Op::URem } else { Op::UDiv }, x, safe);

        return match known {
            Some(_) => out,
            None => b.select(by_zero, zero, out),
        };
    }

    let least = b.bits(ty, dtype.elem.mask());
    let by_zero = b.binary(Op::Eq, y, zero);
    let by_least = b.binary(Op::Eq, y, least);
    let safe = if known.is_some_and(|n| n != dtype.elem.mask()) {
        y
    } else {
        let either = b.binary(Op::Or, by_zero, by_least);
        b.select(either, one, y)
    };

    // The quotient is rounded toward zero, which is one too much if the signs differ.
    let left = b.binary(Op::SRem, x, safe);
    let some = b.binary(Op::Ne, left, zero);
    let signs = b.binary(Op::Xor, left, y);
    let differ = b.binary(Op::Slt, signs, zero);
    let off = b.binary(Op::And, some, differ);

    if rest {
        let fix = b.select(off, y, zero);
        return b.binary(Op::Add, left, fix);
    }

    let quot = b.binary(Op::SDiv, x, safe);
    let fix = b.cast(Op::Sext, off, dtype.elem);
    let quot = b.binary(Op::Add, quot, fix);
    if safe == y {
        return quot;
    }

    let minus = b.binary(Op::Sub, zero, x);
    let quot = b.select(by_least, minus, quot);

    b.select(by_zero, zero, quot)
}

/// Shifts integers by any amount. Yolang leaves those from the width on undefined.
fn shift(b: &mut Builder, dtype: DType, x: Val, by: Val, left: bool) -> Val {
    let ty = b.ty(x);
    let width = u64::from(dtype.bits());

    // A Boolean cannot hold its own width.
    if width == 1 {
        let zero = b.bits(ty, 0);
        let same = b.binary(Op::Eq, by, zero);

        return b.binary(Op::And, x, same);
    }

    let last = b.bits(ty, width - 1);
    let most = b.binary(Op::UMin, by, last);

    if !left && dtype.signed {
        return b.binary(Op::AShr, x, most);
    }

    let op = if left { Op::Shl } else { Op::LShr };
    let out = b.binary(op, x, most);
    let fits = b.binary(Op::Ule, by, last);
    let zero = b.bits(ty, 0);

    b.select(fits, out, zero)
}

/// Squares and multiplies integers. The exponent is a constant.
fn power(b: &mut Builder, x: Val, exp: Val) -> Val {
    let mut n = b.func().bits(exp).unwrap_or(1);
    let mut base = x;
    let ty = b.ty(x);
    let mut out = None;

    while n > 0 {
        if n & 1 == 1 {
            out = Some(match out {
                Some(out) => b.binary(Op::Mul, out, base),
                None => base,
            });
        }

        n >>= 1;
        if n > 0 {
            base = b.binary(Op::Mul, base, base);
        }
    }

    out.unwrap_or_else(|| b.bits(ty, 1))
}

/// Converts elements to any type. Floats become integers with saturation, and Booleans
/// by a comparison with zero.
pub(crate) fn cast(b: &mut Builder, v: Val, from: DType, to: DType) -> Val {
    let ty = b.ty(v);

    match (from.is_float(), to.is_float()) {
        _ if from == to => v,

        _ if to == DType::U1 => {
            let zero = b.bits(ty, 0);
            b.binary(if from.is_float() { Op::FNe } else { Op::Ne }, v, zero)
        }

        (false, false) => b.resize(v, from.signed, to.elem),
        (true, true) => b.cast(Op::FCast, v, to.elem),
        (true, false) => b.cast(if to.signed { Op::FToS } else { Op::FToU }, v, to.elem),

        (false, true) => {
            let op = if from.signed { Op::SToF } else { Op::UToF };
            if from.bits() <= 32 || to.bits() >= 32 {
                return b.cast(op, v, to.elem);
            }

            // Nothing converts 64 to 16 bits at once.
            let single = b.cast(op, v, Scalar::F32);
            b.cast(Op::FCast, single, to.elem)
        }
    }
}

/// Appends the generator Philox 2x32 with ten rounds, and returns one of its two words.
///
/// The words follow from the number of the element and the key alone, so all threads
/// can compute theirs. See Salmon et al., "Parallel random numbers: as easy as 1, 2, 3".
pub(crate) fn noise(b: &mut Builder, at: [Val; 2], key: Val, word: u8) -> Val {
    let ty: Ty = b.ty(at[0]);
    let factor = b.bits(ty, 0xD256_D193);
    let step = b.bits(ty, 0x9E37_79B9);

    let [mut x, mut y] = at;
    let mut key = key;

    for _ in 0..10 {
        let high = b.binary(Op::MulHiU, x, factor);
        let low = b.binary(Op::Mul, x, factor);
        let mixed = b.binary(Op::Xor, high, key);

        x = b.binary(Op::Xor, mixed, y);
        y = low;
        key = b.binary(Op::Add, key, step);
    }

    if word == 0 { x } else { y }
}
