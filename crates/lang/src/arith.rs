//! Arithmetic, whose operations in Yolang depend on the types.

use yo_yl::{Class, Op, Val};

use crate::{DType, Fault, Num, Operand, Res, Trace, Value, emit};

/// An operation on two operands whose meaning depends on the type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arith {
    /// The sum, which wraps for integers.
    Add,
    /// The difference, which wraps for integers.
    Sub,
    /// The product, which wraps for integers.
    Mul,
    /// The quotient of floats.
    Div,
    /// The quotient of integers, rounded toward zero.
    Quot,
    /// The remainder that belongs to [`Arith::Quot`].
    Rem,
    /// The lesser one, which is never a NaN if the other is none.
    Min,
    /// The greater one, which is never a NaN if the other is none.
    Max,
    /// Bits that both have.
    And,
    /// Bits that one of both has.
    Or,
    /// Bits that differ.
    Xor,
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// The upper half of the product of integers.
    MulHi,
    /// The sum of integers, which stops at the limits of the type.
    AddSat,
    /// The difference of integers, which stops at the limits of the type.
    SubSat,
}

impl Arith {
    /// Returns the operation of Yolang for a type, if there is one.
    pub fn op(self, dtype: DType) -> Option<Op> {
        let choose = |s, u| Some(if dtype.signed { s } else { u });

        if dtype.is_float() {
            return Some(match self {
                Self::Add => Op::FAdd,
                Self::Sub => Op::FSub,
                Self::Mul => Op::FMul,
                Self::Div => Op::FDiv,
                Self::Min => Op::FMin,
                Self::Max => Op::FMax,
                Self::Eq => Op::FEq,
                Self::Ne => Op::FNe,
                Self::Lt => Op::FLt,
                Self::Le => Op::FLe,
                _ => return None,
            });
        }

        match self {
            Self::Div => None,
            Self::Add => Some(Op::Add),
            Self::Sub => Some(Op::Sub),
            Self::Mul => Some(Op::Mul),
            Self::And => Some(Op::And),
            Self::Or => Some(Op::Or),
            Self::Xor => Some(Op::Xor),
            Self::Eq => Some(Op::Eq),
            Self::Ne => Some(Op::Ne),
            Self::Quot => choose(Op::SDiv, Op::UDiv),
            Self::Rem => choose(Op::SRem, Op::URem),
            Self::Min => choose(Op::SMin, Op::UMin),
            Self::Max => choose(Op::SMax, Op::UMax),
            Self::Lt => choose(Op::Slt, Op::Ult),
            Self::Le => choose(Op::Sle, Op::Ule),
            Self::MulHi => choose(Op::MulHiS, Op::MulHiU),
            Self::AddSat => choose(Op::SAddSat, Op::UAddSat),
            Self::SubSat => choose(Op::SSubSat, Op::USubSat),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Quot => "yl.quot",
            Self::Rem => "yl.rem",
            Self::Min => "yl.min",
            Self::Max => "yl.max",
            Self::And => "&",
            Self::Or => "|",
            Self::Xor => "^",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::MulHi => "yl.mulhi",
            Self::AddSat => "yl.add_sat",
            Self::SubSat => "yl.sub_sat",
        }
    }

    /// Returns the operation of a reduction, scan or atomic by its name, such as `add`.
    pub fn monoid(name: &str) -> Res<Self> {
        Ok(match name {
            "add" => Self::Add,
            "mul" => Self::Mul,
            "min" => Self::Min,
            "max" => Self::Max,
            "and" => Self::And,
            "or" => Self::Or,
            "xor" => Self::Xor,
            _ => {
                return Fault::value(format!(
                    "\"{name}\" is no operation: use add, mul, min, max, and, or or xor"
                ));
            }
        })
    }

    /// Returns the operation of Yolang for a type, or why there is none.
    pub(crate) fn pick(self, dtype: DType) -> Res<Op> {
        if let Some(op) = self.op(dtype) {
            return Ok(op);
        }

        Fault::ty(match self {
            Self::Div => {
                format!("/ works on floats, not on {dtype}: use //, or convert with yl.f32(x)")
            }
            _ => format!("{} works on integers, not on {dtype}", self.name()),
        })
    }
}

impl Trace {
    /// Appends an operation on two operands.
    pub(crate) fn arith(&self, op: Arith, a: Operand, b: Operand) -> Res<Value> {
        let (dtype, mut args) = self.unify([a, b])?;
        let op = op.pick(dtype)?;
        self.fit(&mut args)?;

        let v = self.elem(op, &args);
        let to = if op.has(Class::CMP) { DType::U1 } else { dtype };

        Ok(self.wrap(v, to))
    }

    /// Divides integers and rounds down. Returns the quotient or the rest.
    pub(crate) fn whole(&self, a: Operand, b: Operand, rest: bool) -> Res<Value> {
        let (dtype, mut args) = self.unify([a, b])?;
        if dtype.is_float() {
            return Fault::ty(
                "// and % work on integers: for floats write yl.floor(a / b), \
                 and a - yl.floor(a / b) * b",
            );
        }

        let known = self.known(args[1]);
        if known == Some(0) {
            return Fault::value("division by zero");
        }
        self.fit(&mut args)?;

        let [a, b] = args;
        let power = known.filter(|n| n.is_power_of_two() && n & dtype.limits().1 as u64 == *n);

        let out = self.emit(|at| {
            let Some(n) = power else {
                return emit::divide(at, dtype, a, b, rest);
            };

            // Shifts and masks round down for both signs.
            let (op, k) = match (rest, dtype.signed) {
                (true, _) => (Op::And, n - 1),
                (false, true) => (Op::AShr, u64::from(n.ilog2())),
                (false, false) => (Op::LShr, u64::from(n.ilog2())),
            };
            let k = at.bits(at.ty(a), k);

            at.binary(op, a, k)
        });

        Ok(self.wrap(out, dtype))
    }

    /// Shifts the first operand, whose type the result has. A number takes the type
    /// of the amount.
    pub(crate) fn shift(&self, a: Operand, by: Operand, left: bool) -> Res<Value> {
        let dtype = match a {
            Operand::Traced(v) => v.dtype,
            Operand::Num(_) => by.dtype(),
        };
        if dtype.is_float() || by.dtype().is_float() {
            return Fault::ty("shifts work on integers");
        }

        let a = self.convert(a, dtype)?;
        let by = match by {
            Operand::Num(Num::Int(k)) if k < 0 || k >= i128::from(dtype.bits()) => {
                return Fault::value(format!("{dtype} has no bit {k} to shift to"));
            }
            Operand::Num(_) => self.convert(by, dtype)?,

            // An amount that a conversion would change is not allowed anyway.
            Operand::Traced(v) => {
                self.see(v.scope)?;
                self.emit(|b| b.resize(v.val, v.dtype.signed, dtype.elem))
            }
        };

        let mut args = [a, by];
        self.fit(&mut args)?;

        let op = match (left, dtype.signed) {
            (true, _) => Op::Shl,
            (false, true) => Op::AShr,
            (false, false) => Op::LShr,
        };
        let v = self.elem(op, &args);

        Ok(self.wrap(v, dtype))
    }

    pub(crate) fn power(&self, a: Operand, b: Operand) -> Res<Value> {
        let whole = match b {
            Operand::Num(Num::Int(n)) => Some(n),
            _ => None,
        };
        let dtype = a.dtype();
        let few = whole.is_some_and(|n| (1..=4).contains(&n));

        if dtype.is_float() && !few || b.dtype().is_float() {
            return self.math(Op::Pow, [a, b]);
        }
        let Some(n) = whole.and_then(|n| u64::try_from(n).ok()) else {
            return Fault::ty("integers have powers with constant exponents from 0 on only");
        };

        let mul = Arith::Mul.pick(dtype)?;
        let base = self.convert(a, dtype)?;
        let out = if n == 0 {
            self.emit(|b| b.int(b.ty(base), 1))
        } else {
            emit::power(base, n, |x, y| self.elem(mul, &[x, y]))
        };

        Ok(self.wrap(out, dtype))
    }

    /// Appends a function of floats.
    pub(crate) fn math<const N: usize>(&self, op: Op, args: [Operand; N]) -> Res<Value> {
        let (dtype, mut args) = self.unify(args)?;
        if !dtype.is_float() {
            return Fault::ty(format!(
                "{op:?} works on floats, not on {dtype}: convert with yl.f32(x)"
            ));
        }

        self.fit(&mut args)?;
        let v = self.elem(op, &args);

        Ok(self.wrap(v, dtype))
    }

    /// Appends a function of integers.
    pub(crate) fn bitwise<const N: usize>(&self, op: Op, args: [Operand; N]) -> Res<Value> {
        let (dtype, mut args) = self.unify(args)?;
        if dtype.is_float() {
            return Fault::ty(format!("{op:?} works on integers, not on floats"));
        }

        self.fit(&mut args)?;
        let v = self.elem(op, &args);

        Ok(self.wrap(v, dtype))
    }

    /// Returns an operand that has to be Boolean.
    pub(crate) fn boolean(&self, x: Operand) -> Res<Val> {
        let dtype = x.dtype();
        if dtype != DType::U1 {
            return Fault::ty(format!(
                "a condition is a u1, not {dtype}: compare it, as in x != 0"
            ));
        }

        self.convert(x, dtype)
    }

    /// Converts to another type, whatever that loses.
    ///
    /// Integers keep their lower bits. Floats lose their fraction, and stop at the limits
    /// of the type; NaN becomes 0. As a Boolean, everything but 0 is true.
    pub fn cast(&self, x: impl Into<Operand>, to: DType) -> Res<Value> {
        let x = x.into();

        let v = match x {
            Operand::Num(Num::Real(r)) if !to.is_float() => {
                return Fault::value(format!("{r:?} is no {to}"));
            }
            Operand::Num(_) => self.convert(x, to)?,
            Operand::Traced(v) => {
                self.see(v.scope)?;
                self.emit(|b| emit::cast(b, v.val, v.dtype, to))
            }
        };

        Ok(self.wrap(v, to))
    }

    /// Takes the bits of a value as another type of the same width.
    pub fn bitcast(&self, x: impl Into<Operand>, to: DType) -> Res<Value> {
        let x = x.into();
        let from = x.dtype();
        if from.bits() != to.bits() {
            return Fault::ty(format!("{from} and {to} have different widths"));
        }

        let v = self.plain(x)?;
        let v = self.emit(|b| b.cast(Op::Bitcast, v, to.elem));

        Ok(self.wrap(v, to))
    }
}
