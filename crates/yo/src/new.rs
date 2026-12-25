//! New tensors: from the host, with one number everywhere, lines of numbers, and noise.

use std::hash::{BuildHasher, RandomState};

use yo_device::{Error, Result};

use crate::{
    DType, Device, Element, Num, Tensor,
    bits::pack,
    tensor::{Expr, count, dense},
};

/// Returns the type of a position in a shape.
pub(crate) fn position(shape: &[usize]) -> Result<DType> {
    let is_short = count(shape)? < i32::MAX as usize;

    Ok(if is_short { DType::I32 } else { DType::I64 })
}

/// Tensors with known elements.
impl Tensor {
    /// Copies elements of the host to a new tensor.
    pub fn new<T: Element>(device: &Device, data: &[T], shape: &[usize]) -> Result<Self> {
        if count(shape)? != data.len() {
            return Err(Error::new(format!(
                "{} elements do not have the shape {shape:?}",
                data.len()
            )));
        }

        let bytes = pack(data.iter().map(|v| v.bits()), T::DTYPE.bits());

        Self::from_bytes(device, &bytes, shape, T::DTYPE)
    }

    /// Copies elements of the host in the layout of [`read`](Self::read) to a new tensor.
    pub fn from_bytes(
        device: &Device,
        bytes: &[u8],
        shape: &[usize],
        dtype: DType,
    ) -> Result<Self> {
        let out = Self::empty(device, shape, dtype)?;
        out.write(bytes)?;

        Ok(out)
    }

    /// Returns a tensor with a number in every element.
    pub fn full(
        device: &Device,
        shape: &[usize],
        num: impl Into<Num>,
        dtype: DType,
    ) -> Result<Self> {
        let out = Self::empty(device, shape, dtype)?;
        out.fill(num)?;

        Ok(out)
    }

    /// Returns a tensor of zeros.
    pub fn zeros(device: &Device, shape: &[usize], dtype: DType) -> Result<Self> {
        Self::full(device, shape, 0, dtype)
    }

    /// Returns a tensor of ones.
    pub fn ones(device: &Device, shape: &[usize], dtype: DType) -> Result<Self> {
        Self::full(device, shape, 1, dtype)
    }

    /// Returns the numbers from `start` on in steps of `step`, before `stop`. They are i32
    /// or i64, or f32 if one of the three is a float.
    pub fn range(
        device: &Device,
        start: impl Into<Num>,
        stop: impl Into<Num>,
        step: impl Into<Num>,
    ) -> Result<Self> {
        let (start, stop, step) = (start.into(), stop.into(), step.into());
        let [a, b, by] = [start, stop, step].map(Num::real);
        if by == 0.0 || !(b - a).is_finite() {
            return Err(Error::new("the step is not zero, and the ends are finite"));
        }

        if let (Num::Int(a), Num::Int(b), Num::Int(by)) = (start, stop, step) {
            let count = (b - a + by - by.signum()).div_euclid(by).max(0) as usize;

            return Self::integers(device, a, by, count);
        }

        let count = ((b - a) / by).ceil().max(0.0) as usize;

        Self::reals(device, a, by, count)
    }

    /// Returns `count` numbers from `start` to `stop` with the same distance, as f32.
    pub fn linspace(device: &Device, start: f64, stop: f64, count: usize) -> Result<Self> {
        let step = (stop - start) / (count.max(2) - 1) as f64;

        Self::reals(device, start, step, count)
    }

    fn integers(device: &Device, start: i128, step: i128, count: usize) -> Result<Self> {
        let last = start + step * count as i128;
        let is_short = DType::I32.limits().1 > start.abs().max(last.abs());
        let dtype = if is_short { DType::I32 } else { DType::I64 };

        let short =
            |v: i128| isize::try_from(v).map_err(|_| Error::new("the numbers do not fit into i64"));
        short(last)?;
        let expr = Expr::Line(short(start)?, vec![short(step)?]);

        Self::lazy(device, dtype, vec![count], expr)
    }

    fn reals(device: &Device, start: f64, step: f64, count: usize) -> Result<Self> {
        Self::integers(device, 0, 1, count)?.mul(step)?.add(start)
    }

    /// Returns a matrix with ones where the column is the row plus `shift`.
    pub fn eye(
        device: &Device,
        rows: usize,
        columns: usize,
        shift: isize,
        dtype: DType,
    ) -> Result<Self> {
        // Beyond the corners there are no ones. An i32 holds all others.
        let most = |n: usize| isize::try_from(n).unwrap_or(isize::MAX);
        let shift = shift.clamp(-most(rows), most(columns));
        let expr = Expr::Line(shift, vec![1, -1]);
        let line = Self::lazy(device, DType::I32, vec![rows, columns], expr)?;

        line.eq(0)?.cast(dtype)
    }
}

/// Random tensors. The same seed always gives the same numbers, on every device, and `None`
/// gives others each time.
impl Tensor {
    /// Returns a random u32 for each element.
    pub fn noise(device: &Device, shape: &[usize], seed: impl Into<Option<u64>>) -> Result<Self> {
        Self::random(device, shape, Some(0), known(seed))
    }

    /// Returns the word with this number of the noise for each element, or without one
    /// an f32 with the normal distribution.
    fn random(device: &Device, shape: &[usize], word: Option<u8>, seed: u64) -> Result<Self> {
        let expr = Expr::Line(0, dense(shape));
        let index = Self::lazy(device, position(shape)?, shape.to_vec(), expr)?;
        let dtype = word.map_or(DType::F32, |_| DType::U32);

        Self::lazy(
            device,
            dtype,
            shape.to_vec(),
            Expr::Noise(word, seed, index),
        )
    }

    /// Returns random floats from `low` to `high`. They come from numbers with 24 random
    /// bits, or 53 for f64, which are less than 1.
    pub fn uniform(
        device: &Device,
        shape: &[usize],
        [low, high]: [f64; 2],
        seed: impl Into<Option<u64>>,
        dtype: DType,
    ) -> Result<Self> {
        needs_float(dtype)?;

        Self::fractions(device, shape, known(seed), dtype)?
            .mul(high - low)?
            .add(low)
    }

    /// Returns random floats from 0 to 1, without 1.
    fn fractions(device: &Device, shape: &[usize], seed: u64, dtype: DType) -> Result<Self> {
        let high = Self::random(device, shape, Some(0), seed)?;

        if dtype != DType::F64 {
            // Half precision would round up to 1.
            let lost = match dtype {
                DType::F16 => 21,
                DType::BF16 => 24,
                _ => 8,
            };
            let part = high.shr(lost)?.cast(DType::F32)?;

            return part.mul(0.5f64.powi(32 - lost))?.cast(dtype);
        }

        let low = Self::random(device, shape, Some(1), seed)?;
        let high = high.shr(5)?.cast(dtype)?.mul(0.5f64.powi(27))?;
        let low = low.shr(6)?.cast(dtype)?.mul(0.5f64.powi(53))?;

        high.add(&low)
    }

    /// Returns random floats with the normal distribution. They have the precision of f32.
    pub fn normal(
        device: &Device,
        shape: &[usize],
        [mean, std]: [f64; 2],
        seed: impl Into<Option<u64>>,
        dtype: DType,
    ) -> Result<Self> {
        needs_float(dtype)?;

        Self::random(device, shape, None, known(seed))?
            .cast(dtype)?
            .mul(std)?
            .add(mean)
    }

    /// Returns random integers from `low` to `high`, without `high`. Some are more likely
    /// than others by a part of at most `(high - low) / 2^32`.
    pub fn ints(
        device: &Device,
        shape: &[usize],
        [low, high]: [i64; 2],
        seed: impl Into<Option<u64>>,
        dtype: DType,
    ) -> Result<Self> {
        let span = i128::from(high) - i128::from(low);
        if span <= 0 || span > 1 << 32 {
            return Err(Error::new(format!(
                "{low} to {high} are not 1 to 2^32 numbers"
            )));
        }

        for last in [low, high - 1] {
            dtype.encode(last.into()).map_err(Error)?;
        }

        let noise = Self::random(device, shape, Some(0), known(seed))?;
        let part = if span == 1 << 32 {
            noise
        } else {
            noise.mul_hi(Num::Int(span))?
        };

        // Integers wrap, so the sum is right in every type that has the result.
        part.cast(dtype)?.add(low)?.cast(dtype)
    }
}

/// Returns a seed, which is a new one each time unless the user gave it.
fn known(seed: impl Into<Option<u64>>) -> u64 {
    let given = seed.into();

    given.unwrap_or_else(|| RandomState::new().hash_one(0))
}

/// Fails for types without fractions.
fn needs_float(dtype: DType) -> Result<()> {
    if dtype.is_float() {
        return Ok(());
    }

    Err(Error::new(format!("{dtype} holds no fractions")))
}
