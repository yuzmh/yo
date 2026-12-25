//! Functions of elements: their types, and their code.

use yo_lang::{Arith, emit};
use yo_yl::{Builder, Flags, Op, Val};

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

        let arith = match self {
            Add => Arith::Add,
            Sub => Arith::Sub,
            Mul => Arith::Mul,
            Div => Arith::Div,
            Min => Arith::Min,
            Max => Arith::Max,
            And => Arith::And,
            Or => Arith::Or,
            Xor => Arith::Xor,
            MulHi => Arith::MulHi,
            Eq => Arith::Eq,
            Ne => Arith::Ne,
            Lt => Arith::Lt,
            Le => Arith::Le,

            Where => return Some(Op::Select),
            _ if !dtype.is_float() => return None,

            Neg => return Some(Op::FNeg),
            Abs => return Some(Op::FAbs),
            Sqrt => return Some(Op::Sqrt),
            Exp => return Some(Op::Exp),
            Exp2 => return Some(Op::Exp2),
            Log => return Some(Op::Log),
            Log2 => return Some(Op::Log2),
            Sin => return Some(Op::Sin),
            Cos => return Some(Op::Cos),
            Tanh => return Some(Op::Tanh),
            Floor => return Some(Op::Floor),
            Ceil => return Some(Op::Ceil),
            Round => return Some(Op::Round),
            Trunc => return Some(Op::FTrunc),
            Pow => return Some(Op::Pow),
            Not | FloorDiv | Mod | Shl | Shr => return None,
        };

        arith.op(dtype)
    }

    /// Appends the function. The operands have one shape and the type `dtype`.
    pub(crate) fn emit(self, b: &mut Builder, dtype: DType, args: &[Val]) -> Val {
        if let Some(op) = self.op(dtype) {
            return b.elem(op, args, Flags::NONE);
        }

        let x = args[0];

        match self {
            Self::Neg => emit::negate(b, x),
            Self::Abs => emit::abs(b, dtype, x),
            Self::Not => emit::not(b, x),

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
    // Every bit is one, which is -1 with a sign.
    let ones = dtype.elem.mask();

    if let Some(n) = b.func().bits(y)
        && n != 0
        && !(dtype.signed && n == ones)
    {
        return emit::divide(b, dtype, x, y, rest);
    }

    let by_zero = b.binary(Op::Eq, y, zero);

    if !dtype.signed {
        let safe = b.select(by_zero, one, y);
        let out = emit::divide(b, dtype, x, safe, rest);

        // A division by one leaves nothing.
        return if rest {
            out
        } else {
            b.select(by_zero, zero, out)
        };
    }

    let least = b.bits(ty, ones);
    let by_least = b.binary(Op::Eq, y, least);
    let either = b.binary(Op::Or, by_zero, by_least);
    let safe = b.select(either, one, y);
    let out = emit::divide(b, dtype, x, safe, rest);
    if rest {
        return out;
    }

    let minus = emit::negate(b, x);
    let out = b.select(by_least, minus, out);

    b.select(by_zero, zero, out)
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

/// Returns the power of integers. The exponent is a constant.
fn power(b: &mut Builder, x: Val, exp: Val) -> Val {
    match b.func().bits(exp) {
        Some(0) => b.bits(b.ty(x), 1),
        n => emit::power(x, n.unwrap_or(1), |x, y| b.binary(Op::Mul, x, y)),
    }
}
