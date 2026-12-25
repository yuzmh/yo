//! Operations on tensors.
//!
//! Most of them make pending tensors, and a kernel only appears when somebody needs the
//! elements. See [`Tensor`] for that.
//!
//! # Types
//!
//! Two tensors give the smallest type that has all values of both. A float next to an
//! integer stays as it is, and u64 with a signed integer gives i64. A number of the host
//! takes the type of the tensor, unless it is of a richer kind: a float turns integers
//! into f32, and an integer turns Booleans into i32. Arithmetic on Booleans happens in
//! i32, and functions that only floats have take integers as f32.
//!
//! # Shapes
//!
//! Shapes broadcast as in NumPy: they are aligned at the last axis, and axes that are
//! missing or have extent 1 repeat.

use std::ops;

use yo_device::{Error, Result};

use crate::{DType, Device, Fun, Num, Tensor, array::CHUNK, tensor::Expr};

/// A tensor, or a number that every element meets.
#[derive(Clone)]
pub enum Operand {
    /// A tensor.
    Tensor(Tensor),
    /// A number.
    Num(Num),
}

impl From<&Tensor> for Operand {
    fn from(v: &Tensor) -> Self {
        Self::Tensor(v.clone())
    }
}

impl From<Tensor> for Operand {
    fn from(v: Tensor) -> Self {
        Self::Tensor(v)
    }
}

impl<T: Into<Num>> From<T> for Operand {
    fn from(v: T) -> Self {
        Self::Num(v.into())
    }
}

/// Functions of elements.
impl Tensor {
    /// Applies a function to each element of its operands, of which one is a tensor.
    pub fn map(fun: Fun, args: &[Operand]) -> Result<Self> {
        if args.len() != fun.arity() {
            return Err(Error::new(format!(
                "{} takes {} operands, not {}",
                fun.name(),
                fun.arity(),
                args.len()
            )));
        }

        if let (Fun::Pow, [Operand::Tensor(x), Operand::Num(n)]) = (fun, args)
            && let Some(out) = x.power(*n)?
        {
            return Ok(out);
        }

        let tensors = || args.iter().filter_map(|x| x.tensor());
        let Some(first) = tensors().next() else {
            return Err(Error::new("one operand has to be a tensor"));
        };
        let device = first.device();
        let mut shape = Vec::new();

        for t in tensors() {
            first.meets(t)?;
            shape = broadcast(&shape, t.shape())?;
        }

        // The condition of a choice has a type of its own.
        let own = usize::from(fun == Fun::Where);
        let dtype = common(fun, &args[own..])?;
        let mut nodes = Vec::with_capacity(args.len());

        for (k, x) in args.iter().enumerate() {
            let to = if k < own { DType::U1 } else { dtype };

            nodes.push(match x {
                Operand::Tensor(t) => t.cast(to)?,

                Operand::Num(n) => {
                    let bits = to.encode(*n).map_err(Error)?;
                    let expr = if k == 1 && is_constant(fun, dtype) {
                        Expr::Const(bits)
                    } else {
                        Expr::Num(bits)
                    };

                    Self::lazy(device, to, Vec::new(), expr)?
                }
            });
        }

        let expr = Expr::Fun(fun, dtype, nodes);

        Self::lazy(device, fun.result(dtype), shape, expr)
    }

    /// Applies a function with two operands to each element and another operand.
    pub fn call(fun: Fun, x: &Self, y: impl Into<Operand>) -> Result<Self> {
        Self::map(fun, &[x.into(), y.into()])
    }

    /// Returns a power with a constant exponent, if products or a root give it.
    fn power(&self, n: Num) -> Result<Option<Self>> {
        let is_float = self.dtype().is_float();

        let whole = match n {
            Num::Real(0.5) => return self.sqrt().map(Some),
            Num::Real(v) if is_float && v.fract() == 0.0 && v.abs() < 1e6 => v as i128,
            Num::Real(_) => return Ok(None),
            Num::Int(n) => n,
            Num::Bool(n) => i128::from(n),
        };

        match whole {
            1 if self.dtype() != DType::U1 => self.renew().map(Some),
            2 => self.mul(self).map(Some),
            3 => self.mul(self)?.mul(self).map(Some),

            4 => {
                let square = self.mul(self)?;
                square.mul(&square).map(Some)
            }

            n if n < 0 && !is_float => Err(Error::new(
                "integers have no negative powers: convert them to a float first",
            )),
            _ => Ok(None),
        }
    }

    /// Converts the elements to another type. Floats become integers with saturation,
    /// and every number but zero a true Boolean. Returns the same tensor if it has the
    /// type already.
    pub fn cast(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }

        let expr = Expr::Cast(self.clone());

        Self::lazy(self.device(), dtype, self.shape().to_vec(), expr)
    }

    /// Returns a new tensor with the same elements, in memory without gaps.
    pub fn copy(&self) -> Result<Self> {
        let out = self.renew()?;
        out.eval()?;

        Ok(out)
    }

    /// Returns a tensor of its own with the same elements, which are only copied once
    /// somebody needs them. A write to one of both does not reach the other.
    pub fn renew(&self) -> Result<Self> {
        let expr = Expr::Cast(self.clone());

        Self::lazy(self.device(), self.dtype(), self.shape().to_vec(), expr)
    }

    /// Returns the elements on a device. Does nothing if they are there already.
    pub fn to(&self, device: &Device) -> Result<Self> {
        if self.device().is(device) {
            return Ok(self.clone());
        }

        let from = self.flat()?;
        let to = device.array(from.elem(), from.len())?;

        // Both may be larger than what the host has free.
        let each = 8 * CHUNK / from.elem().bits() as usize;
        let mut bytes = vec![0; from.bytes().min(CHUNK)];

        for start in (0..from.len()).step_by(each) {
            let len = each.min(from.len() - start);
            let part = from.slice(start, len)?;
            let bytes = &mut bytes[..part.bytes()];

            part.read(bytes)?;
            to.slice(start, len)?.write(bytes)?;
        }

        Self::from_array(device, to, self.dtype(), self.shape())
    }

    /// Returns the elements of the first tensor where this one is true, else those of
    /// the second.
    pub fn choose(&self, a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Self> {
        Self::map(Fun::Where, &[self.into(), a.into(), b.into()])
    }
}

/// Defines functions with one and two operands as methods.
macro_rules! methods {
    ($($(#[$doc:meta])* $name:ident $fun:ident;)* | $($(#[$docs:meta])* $names:ident $funs:ident;)*) => {
        impl Tensor {
            $($(#[$doc])* pub fn $name(&self) -> Result<Self> {
                Self::map(Fun::$fun, &[self.into()])
            })*
            $($(#[$docs])* pub fn $names(&self, other: impl Into<Operand>) -> Result<Self> {
                Self::call(Fun::$funs, self, other)
            })*
        }
    };
}

methods! {
    /// Returns the square root of each element.
    sqrt Sqrt;
    /// Returns the natural exponential of each element.
    exp Exp;
    /// Returns two to the power of each element.
    exp2 Exp2;
    /// Returns the natural logarithm of each element.
    log Log;
    /// Returns the binary logarithm of each element.
    log2 Log2;
    /// Returns the sine of each element.
    sin Sin;
    /// Returns the cosine of each element.
    cos Cos;
    /// Returns the hyperbolic tangent of each element.
    tanh Tanh;
    /// Returns the magnitude of each element.
    abs Abs;
    /// Changes the sign of each element.
    neg Neg;
    /// Flips each bit of integers, and Booleans.
    not Not;
    /// Rounds each element down.
    floor Floor;
    /// Rounds each element up.
    ceil Ceil;
    /// Rounds each element to the nearest integer, and halves to the even one.
    round Round;
    /// Rounds each element toward zero.
    trunc Trunc;
    |
    /// Returns the sums of elements.
    add Add;
    /// Returns the differences of elements.
    sub Sub;
    /// Returns the products of elements.
    mul Mul;
    /// Returns the quotients of elements as floats.
    div Div;
    /// Returns the quotients of elements, rounded down. Those of integers by zero are zero.
    floor_div FloorDiv;
    /// Returns what [`floor_div`](Self::floor_div) leaves, with the sign of the divisor.
    modulo Mod;
    /// Returns the powers of elements.
    pow Pow;
    /// Returns the upper halves of the products of integers.
    mul_hi MulHi;
    /// Returns the bits that both elements have.
    and And;
    /// Returns the bits that one of both elements has.
    or Or;
    /// Returns the bits that differ.
    xor Xor;
    /// Shifts elements to the left.
    shl Shl;
    /// Shifts elements to the right, and keeps the sign.
    shr Shr;
    /// Returns where elements are equal.
    eq Eq;
    /// Returns where elements differ.
    ne Ne;
    /// Returns where elements are less than others.
    lt Lt;
    /// Returns where elements are less than others or equal.
    le Le;
}

impl Tensor {
    /// Returns where elements are greater than others.
    pub fn gt(&self, other: impl Into<Operand>) -> Result<Self> {
        Self::map(Fun::Lt, &[other.into(), self.into()])
    }

    /// Returns where elements are greater than others or equal.
    pub fn ge(&self, other: impl Into<Operand>) -> Result<Self> {
        Self::map(Fun::Le, &[other.into(), self.into()])
    }
}

/// Returns the smaller of the elements of two tensors, or of a tensor and a number.
pub fn min(x: &Tensor, y: impl Into<Operand>) -> Result<Tensor> {
    Tensor::call(Fun::Min, x, y)
}

/// Returns the larger of the elements of two tensors, or of a tensor and a number.
pub fn max(x: &Tensor, y: impl Into<Operand>) -> Result<Tensor> {
    Tensor::call(Fun::Max, x, y)
}

/// Implements operators, which panic if the operands do not fit.
macro_rules! operators {
    ($($name:ident $method:ident $fun:ident;)*) => { $(
        impl<T: Into<Operand>> ops::$name<T> for &Tensor {
            type Output = Tensor;

            #[track_caller]
            fn $method(self, other: T) -> Tensor {
                Tensor::call(Fun::$fun, self, other).expect("the operands fit")
            }
        }

        impl<T: Into<Operand>> ops::$name<T> for Tensor {
            type Output = Tensor;

            #[track_caller]
            fn $method(self, other: T) -> Tensor {
                ops::$name::$method(&self, other)
            }
        }
    )* };
}

operators! {
    Add add Add;
    Sub sub Sub;
    Mul mul Mul;
    Div div Div;
    BitAnd bitand And;
    BitOr bitor Or;
    BitXor bitxor Xor;
    Shl shl Shl;
    Shr shr Shr;
}

/// Implements operators with a number on the left. One type each for floats and integers
/// lets the compiler infer that of `1.0 - &x`.
macro_rules! numbers {
    ($($num:ident: $($name:ident $method:ident $fun:ident),*;)*) => { $($(
        impl ops::$name<&Tensor> for $num {
            type Output = Tensor;

            #[track_caller]
            fn $method(self, other: &Tensor) -> Tensor {
                Tensor::map(Fun::$fun, &[self.into(), other.into()]).expect("the number fits")
            }
        }

        impl ops::$name<Tensor> for $num {
            type Output = Tensor;

            #[track_caller]
            fn $method(self, other: Tensor) -> Tensor {
                ops::$name::$method(self, &other)
            }
        }
    )*)* };
}

numbers! {
    f64: Add add Add, Sub sub Sub, Mul mul Mul, Div div Div;
    i32: Add add Add, Sub sub Sub, Mul mul Mul, Div div Div;
}

/// Implements operators with one operand.
macro_rules! signs {
    ($($name:ident $method:ident $fun:ident;)*) => { $(
        impl ops::$name for &Tensor {
            type Output = Tensor;

            #[track_caller]
            fn $method(self) -> Tensor {
                Tensor::map(Fun::$fun, &[self.into()]).expect("the type has it")
            }
        }

        impl ops::$name for Tensor {
            type Output = Tensor;

            #[track_caller]
            fn $method(self) -> Tensor {
                ops::$name::$method(&self)
            }
        }
    )* };
}

signs! {
    Neg neg Neg;
    Not not Not;
}

impl Operand {
    fn tensor(&self) -> Option<&Tensor> {
        match self {
            Self::Tensor(t) => Some(t),
            Self::Num(_) => None,
        }
    }
}

/// Returns whether the second operand is worth to be a part of the code.
fn is_constant(fun: Fun, dtype: DType) -> bool {
    !dtype.is_float()
        && matches!(
            fun,
            Fun::FloorDiv | Fun::Mod | Fun::Pow | Fun::Shl | Fun::Shr
        )
}

/// Returns the type in which a function computes.
fn common(fun: Fun, args: &[Operand]) -> Result<DType> {
    let mut dtype: Option<DType> = None;
    for t in args.iter().filter_map(Operand::tensor) {
        dtype = Some(dtype.map_or(t.dtype(), |old| old.promote(t.dtype())));
    }

    for x in args {
        if let Operand::Num(n) = x {
            dtype = Some(dtype.map_or(n.dtype(), |old| old.with(*n)));
        }
    }

    let mut dtype = dtype.unwrap_or(DType::F32);
    let is_logic = fun.compares()
        || matches!(
            fun,
            Fun::And | Fun::Or | Fun::Xor | Fun::Not | Fun::Min | Fun::Max | Fun::Where
        );
    if dtype == DType::U1 && !is_logic {
        dtype = DType::I32;
    }

    let needs_float = !fun.takes(dtype) && fun.takes(DType::F32);
    if needs_float {
        dtype = DType::F32;
    }

    if !fun.takes(dtype) {
        return Err(Error::new(format!(
            "{} works on integers, not on {dtype}",
            fun.name()
        )));
    }

    let is_open = matches!(args, [_, Operand::Tensor(_)]);
    if fun == Fun::Pow && !dtype.is_float() && is_open {
        return Err(Error::new(
            "integers have powers with constant exponents only: convert them to a float",
        ));
    }

    Ok(dtype)
}

/// Returns the shape that both broadcast to.
pub(crate) fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let extent = |s: &[usize], k: usize| (k + s.len()).checked_sub(rank).map_or(1, |k| s[k]);

    (0..rank)
        .map(|k| match (extent(a, k), extent(b, k)) {
            (x, y) if x == y => Ok(x),
            (1, y) => Ok(y),
            (x, 1) => Ok(x),
            _ => Err(Error::new(format!(
                "the shapes {a:?} and {b:?} do not broadcast to one"
            ))),
        })
        .collect()
}
