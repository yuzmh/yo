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

use crate::{
    DType, Device, Fun, Num, Tensor, dot, fuse,
    tensor::{At, Expr, count, dense},
};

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
            if !t.device().is(device) {
                return Err(Error::new(format!(
                    "the operands are on {} and {}: move one with `to`",
                    device.name(),
                    t.device().name()
                )));
            }
            shape = broadcast(&shape, t.shape())?;
        }

        // The condition of a choice has a type of its own.
        let first = usize::from(fun == Fun::Where);
        let dtype = common(fun, &args[first..])?;
        let mut nodes = Vec::with_capacity(args.len());

        for (k, x) in args.iter().enumerate() {
            let to = if k < first { DType::U1 } else { dtype };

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
            1 if self.dtype() != DType::U1 => Ok(Some(self.clone())),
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
    /// and every number but zero a true Boolean.
    pub fn cast(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }

        let expr = Expr::Cast(self.clone());

        Self::lazy(self.device(), dtype, self.shape().to_vec(), expr)
    }

    /// Returns a new tensor with the same elements, in memory without gaps.
    pub fn copy(&self) -> Result<Self> {
        let expr = Expr::Cast(self.clone());
        let out = Self::lazy(self.device(), self.dtype(), self.shape().to_vec(), expr)?;
        out.eval()?;

        Ok(out)
    }

    /// Returns the elements on a device. Does nothing if they are there already.
    pub fn to(&self, device: &Device) -> Result<Self> {
        if self.device().is(device) {
            return Ok(self.clone());
        }

        let out = Self::empty(device, self.shape(), self.dtype())?;
        out.flat()?.write(&self.read()?)?;

        Ok(out)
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
    /// Returns the exponential of each element.
    exp Exp;
    /// Returns the natural logarithm of each element.
    log Log;
    /// Returns the sine of each element.
    sin Sin;
    /// Returns the cosine of each element.
    cos Cos;
    /// Returns the hyperbolic tangent of each element.
    tanh Tanh;
    /// Returns the magnitude of each element.
    abs Abs;
    /// Rounds each element down.
    floor Floor;
    |
    /// Returns the sums of elements.
    add Add;
    /// Returns the differences of elements.
    sub Sub;
    /// Returns the products of elements.
    mul Mul;
    /// Returns the quotients of elements as floats.
    div Div;
    /// Returns the smaller elements.
    minimum Min;
    /// Returns the larger elements.
    maximum Max;
    /// Returns the powers of elements.
    pow Pow;
    /// Returns where elements are equal.
    equal Eq;
    /// Returns where elements are less than others.
    less Lt;
}

/// Implements operators, which panic if the operands do not fit.
macro_rules! operators {
    ($($name:ident $method:ident;)*) => { $(
        impl<T: Into<Operand>> ops::$name<T> for &Tensor {
            type Output = Tensor;

            #[track_caller]
            fn $method(self, other: T) -> Tensor {
                Tensor::$method(self, other).expect("the operands fit")
            }
        }

        impl<T: Into<Operand>> ops::$name<T> for Tensor {
            type Output = Tensor;

            #[track_caller]
            fn $method(self, other: T) -> Tensor {
                Tensor::$method(&self, other).expect("the operands fit")
            }
        }
    )* };
}

operators! {
    Add add;
    Sub sub;
    Mul mul;
    Div div;
}

impl ops::Neg for &Tensor {
    type Output = Tensor;

    fn neg(self) -> Tensor {
        Tensor::map(Fun::Neg, &[self.into()]).expect("every type has it")
    }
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

/// Returns the number of an axis, which counts from the end if it is negative.
pub(crate) fn axis(k: isize, rank: usize) -> Result<usize> {
    let at = if k < 0 { k + rank as isize } else { k };
    if at < 0 || at >= rank as isize {
        return Err(Error::new(format!("there is no axis {k} among {rank}")));
    }

    Ok(at as usize)
}

/// Combinations of elements. `axes` names those that go away, and `None` all of them.
/// With `keep`, they stay with extent 1. The order of floating-point sums is
/// unspecified, but the same each time.
impl Tensor {
    /// Combines elements by addition, multiplication, minimum, maximum, or a bitwise
    /// operation.
    fn fold(&self, fun: Fun, axes: Option<&[isize]>, keep: bool, mean: bool) -> Result<Self> {
        let rank = self.shape().len();
        let mut set = vec![axes.is_none(); rank];
        for &k in axes.unwrap_or_default() {
            set[axis(k, rank)?] = true;
        }

        let whole = |keep: bool| -> Vec<usize> {
            let pairs = self.shape().iter().zip(&set);
            pairs
                .filter(|&(_, &on)| keep || !on)
                .map(|(&d, &on)| if on { 1 } else { d })
                .collect()
        };
        let shape = whole(keep);
        let dtype = self.dtype();

        if self.is_empty() && count(&shape)? > 0 {
            let none = match fun {
                Fun::Add if mean => Num::Real(f64::NAN),
                Fun::Add | Fun::Or => Num::Int(0),
                Fun::Mul => Num::Int(1),
                Fun::And => Num::Int(1),
                _ => {
                    return Err(Error::new(
                        "nothing is the least or greatest of no elements",
                    ));
                }
            };

            return Self::full(self.device(), &shape, none, dtype);
        }

        // Groups cannot write elements that share a byte.
        if dtype.bits() < 8 {
            let wide = self.cast(fuse::byte(self.device()))?;
            return wide.fold(fun, axes, keep, mean)?.cast(dtype);
        }

        let expr = Expr::Fold(fun, set, mean, self.clone());

        Self::lazy(self.device(), dtype, shape, expr)
    }

    /// Returns integers with at least 32 bits, so that sums have room, and others as they
    /// are.
    fn roomy(&self) -> Result<Self> {
        let dtype = self.dtype();

        match (dtype.is_float() || dtype.bits() >= 32, dtype) {
            (true, _) => Ok(self.clone()),
            (_, DType::U1) => self.cast(DType::I32),
            (_, dtype) if dtype.signed => self.cast(DType::I32),
            _ => self.cast(DType::U32),
        }
    }

    /// Returns sums. Integers of less than 32 bits are added as i32 or u32.
    pub fn sum(&self, axes: Option<&[isize]>, keep: bool) -> Result<Self> {
        self.roomy()?.fold(Fun::Add, axes, keep, false)
    }

    /// Returns products, in the types of [`sum`](Self::sum).
    pub fn prod(&self, axes: Option<&[isize]>, keep: bool) -> Result<Self> {
        self.roomy()?.fold(Fun::Mul, axes, keep, false)
    }

    /// Returns the least elements. A NaN counts only if there is nothing else.
    pub fn min(&self, axes: Option<&[isize]>, keep: bool) -> Result<Self> {
        self.fold(Fun::Min, axes, keep, false)
    }

    /// Returns the greatest elements. A NaN counts only if there is nothing else.
    pub fn max(&self, axes: Option<&[isize]>, keep: bool) -> Result<Self> {
        self.fold(Fun::Max, axes, keep, false)
    }

    /// Returns whether any element is not zero.
    pub fn any(&self, axes: Option<&[isize]>, keep: bool) -> Result<Self> {
        (self.cast(DType::U1)?).fold(Fun::Or, axes, keep, false)
    }

    /// Returns whether no element is zero.
    pub fn all(&self, axes: Option<&[isize]>, keep: bool) -> Result<Self> {
        (self.cast(DType::U1)?).fold(Fun::And, axes, keep, false)
    }

    /// Returns averages, as f32 for integers.
    pub fn mean(&self, axes: Option<&[isize]>, keep: bool) -> Result<Self> {
        let dtype = self.dtype();

        // Half precision has no room for sums.
        if dtype.is_float() && dtype.bits() < 32 {
            let wide = self.cast(DType::F32)?;
            return wide.fold(Fun::Add, axes, keep, true)?.cast(dtype);
        }

        let x = if dtype.is_float() {
            self.clone()
        } else {
            self.cast(DType::F32)?
        };

        x.fold(Fun::Add, axes, keep, true)
    }

    /// Returns the average square of the distance to the average. The sum is divided by
    /// the number of elements minus `less`.
    pub fn var(&self, axes: Option<&[isize]>, keep: bool, less: usize) -> Result<Self> {
        let distance = self.sub(&self.mean(axes, true)?)?;
        let squares = distance.mul(&distance)?;
        drop(distance);

        let out = squares.mean(axes, keep)?;
        if less == 0 {
            return Ok(out);
        }

        let n = squares.len() as f64 / out.len().max(1) as f64;

        out.mul(n / (n - less as f64).max(0.0))
    }

    /// Returns the position of the first least element along an axis, or in row-major
    /// order.
    pub fn argmin(&self, axis: Option<isize>, keep: bool) -> Result<Self> {
        self.arg(Fun::Min, axis, keep)
    }

    /// Returns the position of the first greatest element along an axis, or in row-major
    /// order.
    pub fn argmax(&self, axis: Option<isize>, keep: bool) -> Result<Self> {
        self.arg(Fun::Max, axis, keep)
    }

    fn arg(&self, fun: Fun, at: Option<isize>, keep: bool) -> Result<Self> {
        let rank = self.shape().len();
        let axes = at.map(|k| [k]);
        let axes = axes.as_ref().map(|k| &k[..]);

        let strides = match at {
            None => dense(self.shape()).iter().map(|&s| s as i64).collect(),
            Some(k) => {
                let k = axis(k, rank)?;
                (0..rank).map(|i| i64::from(i == k)).collect()
            }
        };

        let best = self.fold(fun, axes, true, false)?;
        let dtype = position(self.shape())?;
        let expr = Expr::Line(0, strides);
        let index = Self::lazy(self.device(), dtype, self.shape().to_vec(), expr)?;

        // The first position wins. If all are NaN, that is the very first.
        let is_best = self.equal(&best)?;
        let most = Num::Int(dtype.limits().1);
        let first = is_best
            .choose(&index, most)?
            .fold(Fun::Min, axes, keep, false)?;

        first.equal(most)?.choose(0, &first)
    }

    /// Combines each element with all before it along an axis.
    fn scan(&self, fun: Fun, k: isize) -> Result<Self> {
        let k = axis(k, self.shape().len())?;
        let expr = Expr::Scan(fun, k, self.clone());

        Self::lazy(self.device(), self.dtype(), self.shape().to_vec(), expr)
    }

    /// Returns running sums along an axis, in the types of [`sum`](Self::sum).
    pub fn cumsum(&self, axis: isize) -> Result<Self> {
        self.roomy()?.scan(Fun::Add, axis)
    }

    /// Returns running products along an axis.
    pub fn cumprod(&self, axis: isize) -> Result<Self> {
        self.roomy()?.scan(Fun::Mul, axis)
    }
}

/// Returns the type of a position in a shape.
fn position(shape: &[usize]) -> Result<DType> {
    let is_short = count(shape)? < i32::MAX as usize;

    Ok(if is_short { DType::I32 } else { DType::I64 })
}

/// New tensors.
impl Tensor {
    /// Returns `count` numbers from `start` on in steps of `step`. They are integers if
    /// both are, else f32.
    pub fn range(
        device: &Device,
        start: impl Into<Num>,
        step: impl Into<Num>,
        count: usize,
    ) -> Result<Self> {
        let (start, step) = (start.into(), step.into());

        if let (Num::Int(start), Num::Int(step)) = (start, step) {
            let last = start + step * count as i128;
            let is_short = DType::I32.limits().1 > start.abs().max(last.abs());
            let dtype = if is_short { DType::I32 } else { DType::I64 };
            let wrong = |_| Error::new("the numbers do not fit into i64");
            let first = i64::try_from(start).map_err(wrong)?;
            i64::try_from(last).map_err(wrong)?;

            let expr = Expr::Line(first, vec![step as i64]);
            return Self::lazy(device, dtype, vec![count], expr);
        }

        let line = Self::range(device, 0, 1, count)?;

        line.mul(step.real())?.add(start.real())
    }

    /// Returns a matrix with ones where the column is the row plus `shift`.
    pub fn eye(
        device: &Device,
        rows: usize,
        columns: usize,
        shift: i64,
        dtype: DType,
    ) -> Result<Self> {
        let expr = Expr::Line(shift, vec![1, -1]);
        let line = Self::lazy(device, DType::I32, vec![rows, columns], expr)?;

        line.equal(0)?.cast(dtype)
    }

    /// Returns a random u32 for each element. The same seed always gives the same
    /// numbers, on every device.
    pub fn noise(device: &Device, shape: &[usize], seed: u64) -> Result<Self> {
        Self::word(device, shape, seed, 0)
    }

    fn word(device: &Device, shape: &[usize], seed: u64, word: u8) -> Result<Self> {
        let strides = dense(shape).iter().map(|&s| s as i64).collect();
        let expr = Expr::Line(0, strides);
        let index = Self::lazy(device, position(shape)?, shape.to_vec(), expr)?;
        let expr = Expr::Noise(word, seed, index);

        Self::lazy(device, DType::U32, shape.to_vec(), expr)
    }

    /// Returns random floats from 0 to 1, without 1. They have 24 random bits, and 53 for
    /// f64.
    pub fn uniform(device: &Device, shape: &[usize], seed: u64, dtype: DType) -> Result<Self> {
        let high = Self::word(device, shape, seed, 0)?;

        if dtype != DType::F64 {
            // Half precision would round up to 1.
            let lost = match dtype {
                DType::F16 => 21,
                DType::BF16 => 24,
                _ => 8,
            };
            let part = Self::call(Fun::Shr, &high, lost)?.cast(DType::F32)?;

            return part.mul(0.5f64.powi(32 - lost))?.cast(dtype);
        }

        let low = Self::word(device, shape, seed, 1)?;
        let high = Self::call(Fun::Shr, &high, 5)?.cast(dtype)?;
        let low = Self::call(Fun::Shr, &low, 6)?.cast(dtype)?;

        high.mul(0.5f64.powi(27))?.add(&low.mul(0.5f64.powi(53))?)
    }

    /// Returns random f32 with the normal distribution of average 0 and deviation 1.
    pub fn normal(device: &Device, shape: &[usize], seed: u64) -> Result<Self> {
        // The method of Box and Muller. The first number is never zero.
        let [a, b] = [0, 1].map(|word| Self::word(device, shape, seed, word));
        let near = Self::call(Fun::Shr, &a?, 8)?.add(1)?;
        let near = near.cast(DType::F32)?.mul(0.5f64.powi(24))?;
        let angle = Self::call(Fun::Shr, &b?, 8)?.cast(DType::F32)?;
        let angle = angle.mul(0.5f64.powi(24) * std::f64::consts::TAU)?;

        near.log()?.mul(-2.0)?.sqrt()?.mul(&angle.cos()?)
    }

    /// Returns random integers from `low` to `high`, without `high`. Some are more likely
    /// than others by a part of at most `(high - low) / 2^32`.
    pub fn integers(
        device: &Device,
        shape: &[usize],
        [low, high]: [i64; 2],
        seed: u64,
        dtype: DType,
    ) -> Result<Self> {
        let span = i128::from(high) - i128::from(low);
        if span <= 0 || span > 1 << 32 {
            return Err(Error::new(format!(
                "{low} to {high} are not 1 to 2^32 numbers"
            )));
        }

        for v in [i128::from(low), i128::from(high) - 1] {
            dtype.encode(Num::Int(v)).map_err(Error)?;
        }

        let noise = Self::word(device, shape, seed, 0)?;
        let part = if span == 1 << 32 {
            noise
        } else {
            Self::call(Fun::MulHi, &noise, Num::Int(span))?
        };

        // Integers wrap, so the sum is right in every type that has the result.
        let first = dtype.encode(Num::Int(i128::from(low))).map_err(Error)?;

        part.cast(dtype)?.add_bits(first)
    }

    /// Adds a number with the given bits, in the type of the elements.
    fn add_bits(&self, bits: u64) -> Result<Self> {
        let dtype = self.dtype();
        let num = Self::lazy(self.device(), dtype, Vec::new(), Expr::Num(bits))?;
        let expr = Expr::Fun(Fun::Add, dtype, vec![self.clone(), num]);

        Self::lazy(self.device(), dtype, self.shape().to_vec(), expr)
    }
}

/// Several tensors, and elements at computed positions.
impl Tensor {
    /// Puts tensors one after another along an axis. Their other extents are the same.
    pub fn concat(list: &[Self], k: isize) -> Result<Self> {
        let Some(first) = list.first() else {
            return Err(Error::new("nothing gives no tensor"));
        };
        let at = axis(k, first.shape().len())?;
        let mut shape = first.shape().to_vec();
        let mut dtype = first.dtype();

        for t in &list[1..] {
            let same = |(i, (a, b))| i == at || a == b;
            let pairs = shape.iter().zip(t.shape()).enumerate();
            if t.shape().len() != shape.len() || !pairs.into_iter().all(same) {
                return Err(Error::new(format!(
                    "the shapes {:?} and {:?} differ along other axes than {at}",
                    first.shape(),
                    t.shape()
                )));
            }

            shape[at] += t.shape()[at];
            dtype = dtype.promote(t.dtype());
        }

        let out = Self::empty(first.device(), &shape, dtype)?;
        let mut start = 0;

        for t in list {
            if !t.device().is(first.device()) {
                return Err(Error::new("the tensors are on different devices"));
            }

            let n = t.shape()[at];
            out.slice(at, start, n)?.assign(t)?;
            start += n;
        }

        Ok(out)
    }

    /// Returns the parts along `k` whose numbers `at` has. The axes of `at` replace that
    /// axis. Negative numbers count from the end. Parts that do not exist are zero.
    pub fn take(&self, at: &Self, k: isize) -> Result<Self> {
        let k = axis(k, self.shape().len())?;
        if at.dtype().is_float() || at.dtype() == DType::U1 {
            return Err(Error::new(format!(
                "a position is an integer, not {}",
                at.dtype()
            )));
        }
        if !at.device().is(self.device()) {
            return Err(Error::new("the positions are on another device"));
        }

        let extent = self.shape()[k];
        let (before, after) = (&self.shape()[..k], &self.shape()[k + 1..]);
        let shape = [before, at.shape(), after].concat();
        let all = dense(self.shape());

        let mut strides: Vec<i64> = all[..k].iter().map(|&s| s as i64).collect();
        strides.resize(k + at.shape().len(), 0);
        strides.extend(all[k + 1..].iter().map(|&s| s as i64));

        let dtype = match position(self.shape())? {
            _ if at.dtype().bits() == 64 => DType::I64,
            _ if at.dtype() == DType::U32 => DType::I64,
            dtype => dtype,
        };
        if count(&shape)? == 0 || extent == 0 {
            return Self::full(self.device(), &shape, 0, self.dtype());
        }

        // The numbers get an axis for each one behind them.
        let mut wide = at.shape().to_vec();
        wide.extend(after.iter().map(|_| 1));
        let wide: Vec<isize> = wide.into_iter().map(|d| d as isize).collect();
        let at = if after.is_empty() {
            at.clone()
        } else {
            at.reshape(&wide)?
        };

        let at = at.cast(dtype)?;
        let n = Num::Int(extent as i128);
        let from_end = at.less(0)?.choose(&at.add(n)?, &at)?;
        let line = Self::lazy(self.device(), dtype, shape.clone(), Expr::Line(0, strides))?;
        let flat = from_end.mul(Num::Int(all[k] as i128))?.add(&line)?;

        // Outside of the axis are elements of other parts, so those have to go.
        let low = Self::call(Fun::Le, &from_end, -1)?;
        let high = from_end.less(n)?;
        let flat = low.choose(-1, &high.choose(&flat, -1)?)?;
        let source = if self.is_pending() {
            self.clone()
        } else {
            self.whole()?
        };
        let expr = Expr::Take([source, flat]);

        Self::lazy(self.device(), self.dtype(), shape, expr)
    }

    /// Returns the same elements without gaps in memory.
    fn whole(&self) -> Result<Self> {
        match self.array() {
            Ok(_) => Ok(self.clone()),
            Err(_) => self.copy(),
        }
    }
}

/// Products of matrices, and sums over names.
impl Tensor {
    /// Returns the product of matrices, by the rules of NumPy: the last two axes are rows
    /// and columns, those before broadcast, and a tensor with one axis is a row on the
    /// left and a column on the right.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        let (rank_a, rank_b) = (self.shape().len(), other.shape().len());
        if rank_a == 0 || rank_b == 0 {
            return Err(Error::new("a number is no matrix: use *"));
        }

        let row = if rank_a == 1 {
            self.index(&[At::New, At::All])?
        } else {
            self.clone()
        };
        let column = if rank_b == 1 {
            other.index(&[At::All, At::New])?
        } else {
            other.clone()
        };

        let (a, b) = (row.shape(), column.shape());
        let (outer_a, [m, k]) = matrix(a);
        let (outer_b, [inner, n]) = matrix(b);
        if k != inner {
            return Err(Error::new(format!(
                "matrices of shape {:?} and {:?} have no product: {k} is not {inner}",
                self.shape(),
                other.shape()
            )));
        }

        let mut dtype = self.dtype().promote(other.dtype());
        if dtype == DType::U1 {
            dtype = DType::I32;
        }
        dot::check(dtype)?;

        let outer = broadcast(outer_a, outer_b)?;
        let mut shape = outer.clone();
        shape.extend((rank_a > 1).then_some(m));
        shape.extend((rank_b > 1).then_some(n));

        if k == 0 {
            return Self::full(self.device(), &shape, 0, dtype);
        }

        // Without two sides, a combination of products is faster.
        if m == 1 || n == 1 {
            let [left, right] = [row.cast(dtype)?, column.cast(dtype)?];
            let mut at = vec![At::All; outer_a.len() + 2];
            at.push(At::New);
            let left = left.index(&at)?;
            let mut at = vec![At::All; outer_b.len()];
            at.push(At::New);
            let right = right.index(&at)?;

            let sums = left.mul(&right)?;
            let axes = [-2];
            if shape.len() == outer.len() + 2 {
                return sums.fold(Fun::Add, Some(&axes), false, false);
            }

            // One of both has only the axis of its elements.
            let axes = match (rank_a, rank_b) {
                (1, 1) => vec![-3, -2, -1],
                (1, _) => vec![-3, -2],
                _ => vec![-2, -1],
            };
            return sums.fold(Fun::Add, Some(&axes), false, false);
        }

        let whole = |t: &Self, last: [usize; 2]| {
            let mut to = outer.clone();
            to.extend(last);
            t.cast(dtype)?.broadcast_to(&to)
        };
        let pair = [whole(&row, [m, k])?, whole(&column, [k, n])?];

        Self::lazy(self.device(), dtype, shape, Expr::Dot(pair))
    }

    /// Returns sums of products over named axes, such as `ij,jk->ik`. Without an arrow,
    /// the names that appear once stay, in the order of the alphabet.
    pub fn einsum(text: &str, args: &[Self]) -> Result<Self> {
        let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        let (inputs, output) = match text.split_once("->") {
            Some((inputs, output)) => (inputs, Some(output.to_owned())),
            None => (&text[..], None),
        };

        let names: Vec<Vec<char>> = inputs.split(',').map(|s| s.chars().collect()).collect();
        let is_known = |c: &char| c.is_ascii_alphabetic();
        if !names.iter().flatten().all(is_known) {
            return Err(Error::new(format!(
                "`{text}` has other names than letters, which name the axes"
            )));
        }
        if names.len() != args.len() || args.is_empty() {
            return Err(Error::new(format!(
                "`{text}` names {} tensors, not {}",
                names.len(),
                args.len()
            )));
        }

        let output: Vec<char> = match output {
            Some(output) => output.chars().collect(),
            None => {
                let mut once: Vec<char> = names.concat();
                once.sort_unstable();
                let all = once.clone();
                once.retain(|c| all.iter().filter(|x| *x == c).count() == 1);
                once
            }
        };
        let is_new = |(k, c): (usize, &char)| {
            !output[..k].contains(c) && names.iter().any(|names| names.contains(c))
        };
        if !output.iter().enumerate().all(is_new) {
            return Err(Error::new(format!(
                "the result of `{text}` has to name axes of the tensors, each once"
            )));
        }

        // From the left, each pair keeps what the result or a later tensor needs.
        let mut left = diagonal(&args[0], names[0].clone())?;

        for (k, arg) in args.iter().enumerate().skip(1) {
            let right = diagonal(arg, names[k].clone())?;
            let later = names[k + 1..].concat();
            let keep = |c: &char| output.contains(c) || later.contains(c);

            left = pair(left, right, &keep)?;
        }

        let (t, names) = left;
        let gone: Vec<isize> = (0..names.len())
            .filter(|&k| !output.contains(&names[k]))
            .map(|k| k as isize)
            .collect();
        let t = if gone.is_empty() {
            t
        } else {
            t.sum(Some(&gone), false)?
        };

        let names: Vec<char> = names.into_iter().filter(|c| output.contains(c)).collect();
        let order = find(&output, &names);
        if order.is_sorted() {
            return Ok(t);
        }

        t.permute(&order)
    }
}

/// Splits a shape of at least two axes before the last two.
fn matrix(shape: &[usize]) -> (&[usize], [usize; 2]) {
    let (outer, inner) = shape.split_at(shape.len() - 2);

    (outer, [inner[0], inner[1]])
}

/// A tensor with a name for each axis.
type Named = (Tensor, Vec<char>);

/// Returns the place of each name among others.
fn find(names: &[char], among: &[char]) -> Vec<usize> {
    let find = |c: &char| among.iter().position(|x| x == c);

    names.iter().filter_map(find).collect()
}

/// Returns a tensor whose names differ. Of axes with one name, the diagonal is left.
fn diagonal(t: &Tensor, mut names: Vec<char>) -> Result<Named> {
    if names.len() != t.shape().len() {
        return Err(Error::new(format!(
            "{names:?} name another number of axes than {:?} has",
            t.shape()
        )));
    }

    let mut t = t.clone();
    while let Some(k) = (0..names.len()).find(|&k| names[..k].contains(&names[k])) {
        let first = find(&names[k..=k], &names)[0];
        t = t.join(first, k)?;
        names.remove(k);
    }

    Ok((t, names))
}

/// Returns the sums of products of two tensors over the names that `keep` refuses.
fn pair((a, left): Named, (b, right): Named, keep: &dyn Fn(&char) -> bool) -> Result<Named> {
    let mut extents = Vec::new();
    for (&c, &d) in (left.iter().zip(a.shape())).chain(right.iter().zip(b.shape())) {
        match extents.iter_mut().find(|(x, _)| *x == c) {
            None => extents.push((c, d)),
            Some((_, old)) if *old == 1 => *old = d,
            Some((_, old)) if *old == d || d == 1 => {}
            Some((_, old)) => {
                return Err(Error::new(format!(
                    "the axis {c} has the extents {old} and {d}"
                )));
            }
        }
    }

    // What only one has and nobody needs goes first.
    let alone = |t: Tensor, names: Vec<char>, other: &[char]| -> Result<Named> {
        let gone = |c: &char| !keep(c) && !other.contains(c);
        let axes: Vec<isize> = (0..names.len())
            .filter(|&k| gone(&names[k]))
            .map(|k| k as isize)
            .collect();
        if axes.is_empty() {
            return Ok((t, names));
        }

        let rest = names.iter().copied().filter(|c| !gone(c)).collect();

        Ok((t.sum(Some(&axes), false)?, rest))
    };
    let (a, left) = alone(a, left, &right)?;
    let (b, right) = alone(b, right, &left)?;

    let some = |names: &[char], f: &dyn Fn(&char) -> bool| -> Vec<char> {
        names.iter().copied().filter(|c| f(c)).collect()
    };
    let both = some(&left, &|c| right.contains(c) && keep(c));
    let gone = some(&left, &|c| right.contains(c) && !keep(c));
    let rows = some(&left, &|c| !right.contains(c));
    let columns = some(&right, &|c| !left.contains(c));

    let size = |names: &[char]| -> Vec<usize> {
        let extent = |c: &char| extents.iter().find(|(x, _)| x == c).map_or(1, |e| e.1);
        names.iter().map(extent).collect()
    };
    let group = |t: &Tensor, names: &[char], parts: [&[char]; 3]| -> Result<Tensor> {
        let order = parts.concat();
        let t = t
            .permute(&find(&order, names))?
            .broadcast_to(&size(&order))?;

        let mut dims: Vec<isize> = size(parts[0]).iter().map(|&d| d as isize).collect();
        dims.extend(
            parts[1..]
                .iter()
                .map(|p| size(p).iter().product::<usize>() as isize),
        );

        t.reshape(&dims)
    };

    let x = group(&a, &left, [&both, &rows, &gone])?;
    let y = group(&b, &right, [&both, &gone, &columns])?;
    let out = x.matmul(&y)?;
    let names = [both, rows, columns].concat();
    let shape: Vec<isize> = size(&names).iter().map(|&d| d as isize).collect();

    if out
        .shape()
        .iter()
        .map(|&d| d as isize)
        .eq(shape.iter().copied())
    {
        return Ok((out, names));
    }

    Ok((out.reshape(&shape)?, names))
}
