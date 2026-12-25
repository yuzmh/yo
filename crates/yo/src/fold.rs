//! Combinations of elements: sums, the greatest, averages, and running sums.
//!
//! Several axes may go away at once, which [`Axes`] tells. The order of floating-point
//! sums is unspecified, but the same each time.

use std::ops::RangeFull;

use yo_device::{Error, Result};

use crate::{
    DType, Fun, Num, Tensor,
    new::position,
    tensor::{Expr, count, dense},
    view::axis,
};

/// The axes that a combination takes away: `..` for all, a number, or several. Negative
/// numbers count from the end.
///
/// ```
/// use yo::{Axes, DType, Level, Tensor, open};
///
/// let device = open("ref", Level::Balanced)?;
/// let x = Tensor::ones(&device, &[2, 3, 4], DType::F32)?;
///
/// assert_eq!(x.sum(..)?.shape(), []);
/// assert_eq!(x.sum(-1)?.shape(), [2, 3]);
/// assert_eq!(x.sum([0, 1])?.shape(), [4]);
/// assert_eq!(x.sum(Axes::from(1).keep(true))?.shape(), [2, 1, 4]);
/// # Ok::<_, yo::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Axes {
    /// Nothing for all axes.
    list: Option<Vec<isize>>,
    keep: bool,
}

impl Axes {
    /// Sets whether the axes stay with extent 1. They do not otherwise.
    pub fn keep(mut self, on: bool) -> Self {
        self.keep = on;
        self
    }

    /// Returns for each axis of a tensor whether it goes away.
    fn set(&self, rank: usize) -> Result<Vec<bool>> {
        let mut out = vec![self.list.is_none(); rank];
        for &k in self.list.iter().flatten() {
            out[axis(k, rank)?] = true;
        }

        Ok(out)
    }
}

impl From<RangeFull> for Axes {
    fn from(_: RangeFull) -> Self {
        Self {
            list: None,
            keep: false,
        }
    }
}

impl From<Vec<isize>> for Axes {
    fn from(list: Vec<isize>) -> Self {
        Self {
            list: Some(list),
            keep: false,
        }
    }
}

impl From<isize> for Axes {
    fn from(k: isize) -> Self {
        Self::from(vec![k])
    }
}

impl<const N: usize> From<[isize; N]> for Axes {
    fn from(list: [isize; N]) -> Self {
        Self::from(list.to_vec())
    }
}

/// Combinations along some axes, which go away.
impl Tensor {
    /// Combines elements by addition, multiplication, minimum, maximum, or a bitwise
    /// operation. A `mean` divides the result by their number.
    pub(crate) fn fold(&self, fun: Fun, axes: &Axes, mean: bool) -> Result<Self> {
        let set = axes.set(self.shape().len())?;
        let shape: Vec<usize> = (self.shape().iter().zip(&set))
            .filter(|&(_, &on)| axes.keep || !on)
            .map(|(&d, &on)| if on { 1 } else { d })
            .collect();
        let dtype = self.dtype();

        if self.is_empty() && count(&shape)? > 0 {
            let none = match fun {
                Fun::Add if mean => Num::Real(f64::NAN),
                Fun::Add | Fun::Or => Num::Int(0),
                Fun::Mul | Fun::And => Num::Int(1),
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
            return self.cast(DType::U8)?.fold(fun, axes, mean)?.cast(dtype);
        }

        let expr = Expr::Fold(fun, set, mean, self.clone());

        Self::lazy(self.device(), dtype, shape, expr)
    }

    /// Returns integers with at least 32 bits, so that sums have room, and others as they
    /// are.
    fn roomy(&self) -> Result<Self> {
        let dtype = self.dtype();

        if dtype.is_float() || dtype.bits() >= 32 {
            Ok(self.clone())
        } else if dtype.signed || dtype == DType::U1 {
            self.cast(DType::I32)
        } else {
            self.cast(DType::U32)
        }
    }

    /// Returns sums. Integers of less than 32 bits are added as i32 or u32.
    pub fn sum(&self, axes: impl Into<Axes>) -> Result<Self> {
        self.roomy()?.fold(Fun::Add, &axes.into(), false)
    }

    /// Returns products, in the types of [`sum`](Self::sum).
    pub fn prod(&self, axes: impl Into<Axes>) -> Result<Self> {
        self.roomy()?.fold(Fun::Mul, &axes.into(), false)
    }

    /// Returns the least elements. A NaN counts only if there is nothing else.
    pub fn min(&self, axes: impl Into<Axes>) -> Result<Self> {
        self.fold(Fun::Min, &axes.into(), false)
    }

    /// Returns the greatest elements. A NaN counts only if there is nothing else.
    pub fn max(&self, axes: impl Into<Axes>) -> Result<Self> {
        self.fold(Fun::Max, &axes.into(), false)
    }

    /// Returns whether any element is not zero.
    pub fn any(&self, axes: impl Into<Axes>) -> Result<Self> {
        self.cast(DType::U1)?.fold(Fun::Or, &axes.into(), false)
    }

    /// Returns whether no element is zero.
    pub fn all(&self, axes: impl Into<Axes>) -> Result<Self> {
        self.cast(DType::U1)?.fold(Fun::And, &axes.into(), false)
    }

    /// Returns averages, as f32 for integers.
    pub fn mean(&self, axes: impl Into<Axes>) -> Result<Self> {
        let dtype = self.dtype();
        let out = if dtype.is_float() { dtype } else { DType::F32 };

        // Half precision has no room for sums.
        let wide = if dtype == DType::F64 {
            dtype
        } else {
            DType::F32
        };

        (self.cast(wide)?)
            .fold(Fun::Add, &axes.into(), true)?
            .cast(out)
    }

    /// Returns the average square of the distance to the average. The sum is divided by
    /// the number of elements minus `less`.
    pub fn var(&self, axes: impl Into<Axes>, less: usize) -> Result<Self> {
        let axes = axes.into();
        let distance = self.sub(&self.mean(axes.clone().keep(true))?)?;
        let squares = distance.mul(&distance)?;
        drop(distance);

        let out = squares.mean(axes)?;
        if less == 0 {
            return Ok(out);
        }

        let n = squares.len() as f64 / out.len().max(1) as f64;

        out.mul(n / (n - less as f64).max(0.0))
    }

    /// Returns the square roots of [`var`](Self::var).
    pub fn std(&self, axes: impl Into<Axes>, less: usize) -> Result<Self> {
        self.var(axes, less)?.sqrt()
    }

    /// Returns the position of the first least element. It counts the elements along the
    /// axes that go away, in row-major order.
    pub fn argmin(&self, axes: impl Into<Axes>) -> Result<Self> {
        self.arg(Fun::Min, &axes.into())
    }

    /// Returns the position of the first greatest element, which counts as that of
    /// [`argmin`](Self::argmin).
    pub fn argmax(&self, axes: impl Into<Axes>) -> Result<Self> {
        self.arg(Fun::Max, &axes.into())
    }

    fn arg(&self, fun: Fun, axes: &Axes) -> Result<Self> {
        let set = axes.set(self.shape().len())?;
        let best = self.fold(fun, &axes.clone().keep(true), false)?;

        let gone: Vec<usize> = (self.shape().iter().zip(&set))
            .map(|(&d, &on)| if on { d } else { 1 })
            .collect();
        let strides = (dense(&gone).into_iter().zip(&set))
            .map(|(stride, &on)| if on { stride } else { 0 })
            .collect();
        let dtype = position(self.shape())?;
        let expr = Expr::Line(0, strides);
        let index = Self::lazy(self.device(), dtype, self.shape().to_vec(), expr)?;

        // The first position wins. If all are NaN, that is the very first.
        let is_best = self.eq(&best)?;
        let most = Num::Int(dtype.limits().1);
        let first = (is_best.choose(&index, most)?).fold(Fun::Min, axes, false)?;

        first.eq(most)?.choose(0, &first)
    }
}

/// Combinations of each element with all before it, along an axis or with `None` over all
/// elements in row-major order.
impl Tensor {
    /// Returns running sums, in the types of [`sum`](Self::sum).
    pub fn cumsum(&self, axis: impl Into<Option<isize>>) -> Result<Self> {
        self.roomy()?.scan(Fun::Add, axis.into())
    }

    /// Returns running products, in the types of [`sum`](Self::sum).
    pub fn cumprod(&self, axis: impl Into<Option<isize>>) -> Result<Self> {
        self.roomy()?.scan(Fun::Mul, axis.into())
    }

    fn scan(&self, fun: Fun, k: Option<isize>) -> Result<Self> {
        let Some(k) = k else {
            return self.flatten()?.scan(fun, Some(0));
        };

        let k = axis(k, self.shape().len())?;
        if self.shape()[k] < 2 {
            return self.renew();
        }

        let expr = Expr::Scan(fun, k, self.clone());

        Self::lazy(self.device(), self.dtype(), self.shape().to_vec(), expr)
    }
}
