//! Parts of tensors, and tensors made of several.
//!
//! A view has the memory of another tensor, but its own first element, shape and
//! strides. So it costs nothing, and a write to it changes the other one. A pending
//! tensor is computed before a view of it exists.

use std::ops::{Range, RangeFrom, RangeFull, RangeTo};

use yo_device::{Error, Result};

use crate::{
    DType, Num, Operand, Tensor,
    new::position,
    tensor::{Expr, Place, count, dense, fits},
};

/// An index along one axis, for [`Tensor::index`].
///
/// Numbers, ranges and tensors convert to one:
///
/// ```
/// use yo::{At, DType, Level, Tensor, open};
///
/// let device = open("ref", Level::Balanced)?;
/// let x = Tensor::range(&device, 0, 12, 1)?.reshape(&[3, 4])?;
///
/// let part = x.index(&[At::from(1..), At::from(-1)])?;
/// assert_eq!(part.to_vec::<i32>()?, [7, 11]);
/// # Ok::<_, yo::Error>(())
/// ```
#[derive(Clone, Debug)]
pub enum At {
    /// One element. The axis goes away. Negative numbers count from the end.
    One(isize),

    /// The elements from `start` on and before `stop`, with a distance of `step`.
    ///
    /// Negative ends count from the end, and those outside of the axis move to its
    /// border. So `isize::MAX` to `isize::MIN` with a step of -1 is the whole axis in
    /// the opposite order.
    Range {
        /// The first element.
        start: isize,

        /// The first element that is left out.
        stop: isize,

        /// The distance between neighbors, which may be negative.
        step: isize,
    },

    /// All elements.
    All,

    /// All elements of the axes that no other index takes, as `...` in Python.
    Rest,

    /// A new axis with one element.
    New,

    /// The elements at the positions that a tensor has, as [`Tensor::take`] gives them.
    List(Tensor),
}

impl From<isize> for At {
    fn from(k: isize) -> Self {
        Self::One(k)
    }
}

impl From<Range<isize>> for At {
    fn from(range: Range<isize>) -> Self {
        Self::Range {
            start: range.start,
            stop: range.end,
            step: 1,
        }
    }
}

impl From<RangeFrom<isize>> for At {
    fn from(range: RangeFrom<isize>) -> Self {
        Self::from(range.start..isize::MAX)
    }
}

impl From<RangeTo<isize>> for At {
    fn from(range: RangeTo<isize>) -> Self {
        Self::from(0..range.end)
    }
}

impl From<RangeFull> for At {
    fn from(_: RangeFull) -> Self {
        Self::All
    }
}

impl From<&Tensor> for At {
    fn from(list: &Tensor) -> Self {
        Self::List(list.clone())
    }
}

/// Returns the first element of a range and the number of elements, by the rules of
/// [`At::Range`].
fn clip(extent: usize, start: isize, stop: isize, step: isize) -> (isize, usize) {
    let n = extent as isize;

    // On the way down, the end is the place before the first element.
    let (low, high) = if step < 0 { (-1, n - 1) } else { (0, n) };
    let end = |k: isize| if k < 0 { k + n } else { k }.clamp(low, high);

    let (start, stop) = (end(start), end(stop));
    let span = if step < 0 { start - stop } else { stop - start };

    (start, (span.max(0) as usize).div_ceil(step.unsigned_abs()))
}

/// Returns the number of an axis, which counts from the end if it is negative.
pub(crate) fn axis(k: isize, rank: usize) -> Result<usize> {
    let at = if k < 0 { k + rank as isize } else { k };
    if at < 0 || at >= rank as isize {
        return Err(Error::new(format!("there is no axis {k} among {rank}")));
    }

    Ok(at as usize)
}

/// Returns indices that have `at` for one axis, and keep those before it.
fn along(axis: usize, at: At) -> Vec<At> {
    let mut out = vec![At::All; axis];
    out.push(at);

    out
}

/// Views, which share the memory. A pending tensor is computed first.
impl Tensor {
    /// Returns a part, with an index for each axis from the first on. The others are
    /// kept as a whole. The result shares the memory unless an index is a list.
    pub fn index(&self, at: &[At]) -> Result<Self> {
        match self.view(at)? {
            (view, Some((list, axis))) => view.take(&list, axis),
            (view, None) => Ok(view),
        }
    }

    /// Returns the view that indices give without the one that is a list, and that list
    /// with its axis in the view.
    pub fn view(&self, at: &[At]) -> Result<(Self, Option<(Self, isize)>)> {
        let rank = self.shape().len();
        let used = at.iter().filter(|at| !matches!(at, At::New | At::Rest));
        let used = used.count();
        let Some(rest) = rank.checked_sub(used) else {
            return Err(Error::new(format!(
                "{used} indices are too many for {rank} axes"
            )));
        };
        if at.iter().filter(|at| matches!(at, At::Rest)).count() > 1 {
            return Err(Error::new("an index has one ... at most"));
        }

        let old = self.place()?;
        let mut offset = old.offset as isize;
        let mut axes = self.shape().iter().copied().zip(old.strides);
        let mut new = Vec::with_capacity(rank);
        let mut list = None;

        for at in at {
            match at {
                At::New => {
                    new.push((1, 0));
                    continue;
                }
                At::Rest => {
                    new.extend(axes.by_ref().take(rest));
                    continue;
                }
                _ => {}
            }

            let (extent, stride) = axes.next().expect("there are enough axes");

            match *at {
                At::One(k) => {
                    let from = if k < 0 { k + extent as isize } else { k };
                    if from < 0 || from >= extent as isize {
                        return Err(Error::new(format!("{k} is not within {extent} elements")));
                    }

                    offset += from * stride;
                }

                At::Range { step: 0, .. } => return Err(Error::new("the step is not zero")),

                At::Range { start, stop, step } => {
                    let (first, count) = clip(extent, start, stop, step);
                    if count > 0 {
                        offset += first * stride;
                    }

                    // One element has no neighbor, however far the step leads.
                    new.push((count, if count > 1 { stride * step } else { 0 }));
                }

                At::List(ref at) => {
                    if list.replace((at.clone(), new.len() as isize)).is_some() {
                        return Err(Error::new("an index has one array at most"));
                    }

                    new.push((extent, stride));
                }

                At::All | At::Rest | At::New => new.push((extent, stride)),
            }
        }
        new.extend(axes);

        let (shape, strides) = new.into_iter().unzip();
        let place = Place {
            array: old.array,
            offset: offset as usize,
            strides,
        };

        Ok((self.part(place, shape)?, list))
    }

    /// Returns `count` neighbors along an axis, from `start` on.
    pub fn slice(&self, k: isize, start: usize, count: usize) -> Result<Self> {
        let k = axis(k, self.shape().len())?;
        let extent = self.shape()[k];

        let stop = start.checked_add(count).filter(|&stop| stop <= extent);
        let Some(stop) = stop else {
            return Err(Error::new(format!(
                "{count} elements from {start} on are not within {extent}"
            )));
        };

        self.index(&along(k, At::from(start as isize..stop as isize)))
    }

    /// Cuts the tensor along an axis into equal parts.
    pub fn split(&self, parts: isize, k: isize) -> Result<Vec<Self>> {
        let extent = self.shape()[axis(k, self.shape().len())?] as isize;
        if parts < 1 || extent % parts != 0 {
            return Err(Error::new(format!(
                "{extent} elements have no {parts} equal parts"
            )));
        }

        let ends: Vec<isize> = (1..parts).map(|part| part * (extent / parts)).collect();

        self.split_at(&ends, k)
    }

    /// Cuts the tensor along an axis before the given positions, which may be negative as
    /// in [`At::Range`].
    pub fn split_at(&self, ends: &[isize], k: isize) -> Result<Vec<Self>> {
        let k = axis(k, self.shape().len())?;
        let ends = [&[0], ends, &[self.shape()[k] as isize]].concat();

        (ends.windows(2))
            .map(|pair| self.index(&along(k, At::from(pair[0]..pair[1]))))
            .collect()
    }

    /// Returns the axes in another order. `order` names the source of each, from the end
    /// if it is negative.
    pub fn permute(&self, order: &[isize]) -> Result<Self> {
        let rank = self.shape().len();
        let from_end = |&k: &isize| if k < 0 { k + rank as isize } else { k };
        let order: Vec<isize> = order.iter().map(from_end).collect();

        let mut sorted = order.clone();
        sorted.sort_unstable();
        if !sorted.into_iter().eq(0..rank as isize) {
            return Err(Error::new(format!(
                "{order:?} does not name each of {rank} axes once"
            )));
        }

        let old = self.place()?;
        let place = Place {
            strides: order.iter().map(|&k| old.strides[k as usize]).collect(),
            ..old
        };
        let shape = order.iter().map(|&k| self.shape()[k as usize]).collect();

        self.part(place, shape)
    }

    /// Returns the axes in the opposite order.
    pub fn transpose(&self) -> Result<Self> {
        let order: Vec<isize> = (0..self.shape().len() as isize).rev().collect();

        self.permute(&order)
    }

    /// Adds an axis of extent 1, whose number `k` counts from the end if it is negative.
    pub fn expand(&self, k: isize) -> Result<Self> {
        let k = axis(k, self.shape().len() + 1)?;

        self.index(&along(k, At::New))
    }

    /// Removes an axis of extent 1, or all of them with `None`.
    pub fn squeeze(&self, k: impl Into<Option<isize>>) -> Result<Self> {
        let k = (k.into())
            .map(|k| axis(k, self.shape().len()))
            .transpose()?;
        if let Some(k) = k
            && self.shape()[k] != 1
        {
            return Err(Error::new(format!(
                "the axis {k} of {:?} has more than one element",
                self.shape()
            )));
        }

        let goes = |(i, &d): (usize, &usize)| d == 1 && k.is_none_or(|k| k == i);
        let at: Vec<At> = (self.shape().iter().enumerate())
            .map(|axis| if goes(axis) { At::One(0) } else { At::All })
            .collect();

        self.index(&at)
    }

    /// Repeats axes of extent 1, and adds outer ones, without a copy.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        if shape == self.shape() {
            return Ok(self.clone());
        }

        let skip = fits(self.shape(), shape)?;
        count(shape)?;

        // Numbers need no memory to be repeated.
        if let Some(expr) = self.expr()
            && let Expr::Num(bits) | Expr::Const(bits) = *expr
        {
            let expr = Expr::Num(bits);
            return Self::lazy(self.device(), self.dtype(), shape.to_vec(), expr);
        }

        let old = self.place()?;
        let mut strides = vec![0; skip];
        for (&d, &stride) in self.shape().iter().zip(&old.strides) {
            strides.push(if d == 1 { 0 } else { stride });
        }

        self.part(Place { strides, ..old }, shape.to_vec())
    }

    /// Returns the elements in another shape. One extent may be -1. The result shares
    /// the memory unless the elements have gaps that do not fit the shape.
    pub fn reshape(&self, dims: &[isize]) -> Result<Self> {
        let shape = self.resolve(dims).ok_or_else(|| {
            Error::new(format!(
                "{} elements do not have the shape {dims:?}",
                self.len()
            ))
        })?;

        let place = self.place()?;
        if let Some(strides) = restride(self.shape(), &place.strides, &shape) {
            return self.part(Place { strides, ..place }, shape);
        }

        self.copy()?.reshape(dims)
    }

    /// Returns the shape that extents mean for the elements, of which one may be -1.
    fn resolve(&self, dims: &[isize]) -> Option<Vec<usize>> {
        let known = (dims.iter().filter(|&&d| d != -1))
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))?;

        let open = dims.iter().filter(|&&d| d == -1).count();
        let rest = match open {
            0 if known == self.len() => 1,
            1 if known > 0 && self.len().is_multiple_of(known) => self.len() / known,
            _ => return None,
        };

        let extent = |&d: &isize| if d == -1 { rest } else { d as usize };

        Some(dims.iter().map(extent).collect())
    }

    /// Returns the elements along one axis.
    pub fn flatten(&self) -> Result<Self> {
        self.reshape(&[-1])
    }
}

/// Returns the strides of another shape for the same elements, if there are any.
///
/// Axes of both shapes fall into the smallest groups with as many elements. Within a
/// group, the old ones have to be dense.
fn restride(from: &[usize], strides: &[isize], to: &[usize]) -> Option<Vec<isize>> {
    if from.contains(&0) {
        return Some(dense(to));
    }

    let old: Vec<(usize, isize)> = (from.iter().copied().zip(strides.iter().copied()))
        .filter(|&(d, _)| d != 1)
        .collect();
    let mut out = vec![0; to.len()];
    let (mut i, mut j) = (0, 0);

    while i < old.len() {
        let (first_old, first_new) = (i, j);
        let (mut a, mut b) = (old[i].0, 1);
        i += 1;

        while a != b {
            if b < a {
                b *= *to.get(j)?;
                j += 1;
            } else {
                a *= old.get(i)?.0;
                i += 1;
            }
        }

        let group = &old[first_old..i];
        let dense = group.windows(2).all(|w| w[0].1 == w[1].1 * w[1].0 as isize);
        if !dense {
            return None;
        }

        let mut n = group.last()?.1;
        for k in (first_new..j).rev() {
            out[k] = n;
            n *= to[k] as isize;
        }
    }

    Some(out)
}

/// New tensors with elements of others.
impl Tensor {
    /// Puts tensors one after another along an axis. Their other extents are the same.
    pub fn concat(list: &[Self], k: isize) -> Result<Self> {
        let Some(first) = list.first() else {
            return Err(Error::new("nothing gives no tensor"));
        };
        let k = axis(k, first.shape().len())?;
        let mut shape = first.shape().to_vec();
        let mut dtype = first.dtype();

        for t in &list[1..] {
            let mut pairs = shape.iter().zip(t.shape()).enumerate();
            if t.shape().len() != shape.len() || !pairs.all(|(i, (a, b))| i == k || a == b) {
                return Err(Error::new(format!(
                    "the shapes {:?} and {:?} differ along other axes than {k}",
                    first.shape(),
                    t.shape()
                )));
            }
            if !t.device().is(first.device()) {
                return Err(Error::new("the tensors are on different devices"));
            }

            shape[k] += t.shape()[k];
            dtype = dtype.promote(t.dtype());
        }

        let out = Self::empty(first.device(), &shape, dtype)?;
        let mut start = 0;

        for t in list {
            let n = t.shape()[k];
            out.slice(k as isize, start, n)?.assign(t)?;
            start += n;
        }

        Ok(out)
    }

    /// Puts tensors of one shape together along a new axis.
    pub fn stack(list: &[Self], k: isize) -> Result<Self> {
        let wide: Result<Vec<Self>> = list.iter().map(|t| t.expand(k)).collect();

        Self::concat(&wide?, k)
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
        if count(&shape)? == 0 || extent == 0 {
            return Self::zeros(self.device(), &shape, self.dtype());
        }

        let dtype = if at.dtype().bits() == 64 || at.dtype() == DType::U32 {
            DType::I64
        } else {
            position(self.shape())?
        };

        // The numbers get an axis for each one behind them.
        let at = if after.is_empty() {
            at.clone()
        } else {
            let mut wide: Vec<isize> = at.shape().iter().map(|&d| d as isize).collect();
            wide.resize(wide.len() + after.len(), 1);

            at.reshape(&wide)?
        };
        let at = at.cast(dtype)?;
        let n = Num::Int(extent as i128);
        let from_end = at.lt(0)?.choose(&at.add(n)?, &at)?;

        // The position is that of the part, and that of the element within it.
        let all = dense(self.shape());
        let new = vec![0; at.shape().len() - after.len()];
        let strides = [&all[..k], &new, &all[k + 1..]].concat();
        let line = Self::lazy(self.device(), dtype, shape.clone(), Expr::Line(0, strides))?;
        let flat = from_end.mul(Num::Int(all[k] as i128))?.add(&line)?;

        // Outside of the axis are elements of other parts, so those have to go.
        let inside = from_end.lt(n)?.choose(&flat, -1)?;
        let flat = from_end.le(-1)?.choose(-1, &inside)?;

        let expr = Expr::Take([self.clone(), flat]);

        Self::lazy(self.device(), self.dtype(), shape, expr)
    }

    /// Replaces the elements where a mask is true by those of an operand at the same
    /// place. The mask may lack inner axes, and then replaces whole parts.
    pub fn assign_where(&self, mask: &Self, value: impl Into<Operand>) -> Result<()> {
        if !self.shape().starts_with(mask.shape()) {
            return Err(Error::new(format!(
                "a mask of shape {:?} is not for an array of shape {:?}",
                mask.shape(),
                self.shape()
            )));
        }

        let mut dims: Vec<isize> = mask.shape().iter().map(|&d| d as isize).collect();
        dims.resize(self.shape().len(), 1);

        self.assign(mask.reshape(&dims)?.choose(value, self)?)
    }
}
