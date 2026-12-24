//! Tensors: arrays with a shape, and expressions that are not computed yet.
//!
//! A [`Tensor`] has memory, or it is pending: it knows the [`Expr`] that gives its
//! elements. Operations on elements make pending tensors, which takes no time. Memory
//! appears once somebody needs it: to read it, to take a view of it, or to give it to a
//! kernel. [`fuse`](crate::fuse) then turns the whole expression into one kernel.
//!
//! # What is computed once
//!
//! An expression is part of the kernel of the one that uses it, as long as nobody else
//! holds it. If a variable still does, or a second expression, it gets memory of its
//! own first. So nothing is computed twice, and a name costs what it costs in NumPy.
//!
//! # Writes
//!
//! A pending tensor has the values of the time when it was made. So memory knows the
//! pending tensors that read it, and each write has them computed before: see
//! [`Array::flush`]. The same holds for launches of kernels that write an array.
//!
//! Evaluation and the writes of tensors hold the lock of the device's graph, from
//! looking at an expression until its launch. So no write of another thread gets in
//! between.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use yo_device::{Error, Result};

use crate::{
    Array, DType, Device, Element, Fun, Num, Operand,
    fuse::{self, Cache},
    ops::axis,
};

/// The most operations of a pending tensor. Its operands are computed if it would have
/// more, so that kernels stay small and nothing is recursive without bounds.
const MOST: u32 = 64;

/// The most axes of a tensor.
const RANK: usize = 16;

/// An array with a shape, on a device.
///
/// Clones are the same tensor. Views, such as [`Tensor::index`] gives, share the
/// memory. Operations return new tensors, which are computed when they are needed.
#[derive(Clone)]
pub struct Tensor(pub(crate) Arc<Node>);

/// What the handles of a tensor share.
pub(crate) struct Node {
    device: Device,
    dtype: DType,
    shape: Vec<usize>,

    /// The operations of the expression, where shared parts count each time.
    size: u32,

    state: Mutex<State>,
}

enum State {
    /// The elements are in memory.
    Ready(Place),

    /// They are not computed yet. The list has the pending tensors that use this one.
    Pending(Arc<Expr>, Vec<Weak<Node>>),
}

/// Where elements are in memory. Distances count elements.
#[derive(Clone)]
pub(crate) struct Place {
    pub(crate) array: Array,

    /// The position of the first element.
    pub(crate) offset: usize,

    /// The distance between neighbors along each axis.
    pub(crate) strides: Vec<isize>,
}

/// How the elements of a pending tensor follow from others.
///
/// Operands of [`Expr::Fun`] broadcast to the shape of the tensor, and have the type
/// that the function needs.
pub(crate) enum Expr {
    /// A number in every element, which kernels take as a parameter.
    Num(u64),

    /// A number in every element, which kernels are compiled for.
    Const(u64),

    /// A sum of the index along each axis times a factor, and a first value.
    Line(i64, Vec<i64>),

    /// A function of elements, and the type of its operands.
    Fun(Fun, DType, Vec<Tensor>),

    /// Another type.
    Cast(Tensor),

    /// One of two words of noise for each number of an element and a seed.
    Noise(u8, u64, Tensor),

    /// The elements of the first tensor at the positions that the second has. Those
    /// that do not exist are zero.
    Take([Tensor; 2]),

    /// The combination of all elements along some axes, which is divided by their
    /// number for a mean.
    Fold(Fun, Vec<bool>, bool, Tensor),

    /// The combination of each element with all before it along an axis.
    Scan(Fun, usize, Tensor),

    /// Products of matrices, for tensors of three axes.
    Dot([Tensor; 2]),
}

impl Expr {
    /// Returns the tensors that the expression reads.
    pub(crate) fn args(&self) -> &[Tensor] {
        use std::slice::from_ref;

        match self {
            Self::Num(_) | Self::Const(_) | Self::Line(..) => &[],
            Self::Fun(_, _, args) => args,
            Self::Cast(x) | Self::Noise(_, _, x) | Self::Fold(.., x) | Self::Scan(.., x) => {
                from_ref(x)
            }
            Self::Take(pair) | Self::Dot(pair) => pair,
        }
    }
}

/// An index along one axis, for [`Tensor::index`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum At {
    /// One element. The axis goes away. Negative numbers count from the end.
    One(isize),

    /// `count` elements from `start` on, with a distance of `step`.
    Range {
        /// The first element.
        start: usize,
        /// The number of elements.
        count: usize,
        /// The distance between them, which may be negative.
        step: isize,
    },

    /// All elements.
    All,

    /// A new axis with one element.
    New,
}

/// Returns the strides of elements that follow each other in row-major order.
pub(crate) fn dense(shape: &[usize]) -> Vec<isize> {
    let mut out = vec![0; shape.len()];
    let mut n = 1;

    for (stride, &d) in out.iter_mut().zip(shape).rev() {
        *stride = n;
        n *= d as isize;
    }

    out
}

impl Place {
    /// Returns the place of a new tensor.
    pub(crate) fn new(array: Array, shape: &[usize]) -> Self {
        Self {
            array,
            offset: 0,
            strides: dense(shape),
        }
    }

    /// Returns whether the elements follow each other in row-major order.
    pub(crate) fn is_dense(&self, shape: &[usize]) -> bool {
        let mut n = 1;

        for (&d, &stride) in shape.iter().zip(&self.strides).rev() {
            if d != 1 && stride != n {
                return false;
            }
            n *= d as isize;
        }

        true
    }

    /// Returns the elements as an array that a kernel can take, if they follow each
    /// other.
    pub(crate) fn array(&self, shape: &[usize]) -> Option<Array> {
        let len = shape.iter().product();

        if len == 0 {
            return self.array.slice(0, 0).ok();
        }
        if !self.is_dense(shape) {
            return None;
        }

        self.array.slice(self.offset, len).ok()
    }

    /// Returns the first and the last position.
    pub(crate) fn span(&self, shape: &[usize]) -> (usize, usize) {
        let (mut low, mut high) = (self.offset as isize, self.offset as isize);

        for (&d, &stride) in shape.iter().zip(&self.strides) {
            let far = stride * (d as isize - 1);
            low += far.min(0);
            high += far.max(0);
        }

        (low as usize, high as usize)
    }
}

/// How tensors come to be.
impl Tensor {
    fn new(device: Device, dtype: DType, shape: Vec<usize>, size: u32, state: State) -> Self {
        Self(Arc::new(Node {
            device,
            dtype,
            shape,
            size,
            state: Mutex::new(state),
        }))
    }

    /// Returns a tensor whose elements are those of an array, in row-major order.
    pub fn from_array(
        device: &Device,
        array: Array,
        dtype: DType,
        shape: &[usize],
    ) -> Result<Self> {
        let len = count(shape)?;
        if len != array.len() || dtype.elem != array.elem() {
            return Err(Error::new(format!(
                "{} x {} do not make up {dtype} of shape {shape:?}",
                array.len(),
                array.elem()
            )));
        }

        let state = State::Ready(Place::new(array, shape));

        Ok(Self::new(device.clone(), dtype, shape.to_vec(), 1, state))
    }

    /// Returns a new tensor with undefined elements.
    pub fn empty(device: &Device, shape: &[usize], dtype: DType) -> Result<Self> {
        let array = device.array(dtype.elem, count(shape)?)?;

        Self::from_array(device, array, dtype, shape)
    }

    /// Copies elements of the host to a new tensor.
    pub fn new_from<T: Element>(device: &Device, data: &[T], shape: &[usize]) -> Result<Self> {
        if count(shape)? != data.len() {
            return Err(Error::new(format!(
                "{} elements do not have the shape {shape:?}",
                data.len()
            )));
        }

        let out = Self::empty(device, shape, T::DTYPE)?;
        let bytes = pack(data.iter().map(|v| v.bits()), T::DTYPE.bits());
        out.flat()?.write(&bytes)?;

        Ok(out)
    }

    /// Returns a tensor with a number in every element.
    pub fn full(
        device: &Device,
        shape: &[usize],
        num: impl Into<Num>,
        dtype: DType,
    ) -> Result<Self> {
        let bits = dtype.encode(num.into()).map_err(Error)?;
        let out = Self::empty(device, shape, dtype)?;
        out.flat()?.fill(bits)?;

        Ok(out)
    }

    /// Returns a tensor that `expr` gives the elements of.
    pub(crate) fn lazy(
        device: &Device,
        dtype: DType,
        shape: Vec<usize>,
        expr: Expr,
    ) -> Result<Self> {
        if shape.len() > RANK {
            return Err(Error::new(format!("a tensor has at most {RANK} axes")));
        }
        if count(&shape)? == 0 {
            return Self::empty(device, &shape, dtype);
        }

        let measure = |expr: &Expr| 1 + expr.args().iter().map(Self::size).sum::<u32>();

        let mut size = measure(&expr);
        if size > MOST {
            for t in expr.args().iter().filter(|t| t.size() > 1) {
                t.eval()?;
            }
            size = measure(&expr);
        }

        let expr = Arc::new(expr);
        let state = State::Pending(expr.clone(), Vec::new());
        let out = Self::new(device.clone(), dtype, shape, size, state);

        // Memory that the host may write at any time cannot be read later.
        let exposed = expr.args().iter().filter(|t| t.watch(&out)).count();
        if exposed > 0 {
            out.eval()?;
        }

        Ok(out)
    }

    /// Has this tensor remember a pending one that reads it. Returns whether the host
    /// can write the memory behind the back of the device.
    fn watch(&self, reader: &Self) -> bool {
        let reader = Arc::downgrade(&reader.0);

        match &mut *self.state() {
            State::Pending(_, readers) => {
                readers.push(reader);
                false
            }
            State::Ready(place) => {
                place.array.watch([reader]);
                place.array.is_exposed()
            }
        }
    }
}

/// Properties.
impl Tensor {
    /// Returns the device.
    pub fn device(&self) -> &Device {
        &self.0.device
    }

    /// Returns the type of the elements.
    pub fn dtype(&self) -> DType {
        self.0.dtype
    }

    /// Returns the extents.
    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.0.shape.iter().product()
    }

    /// Returns whether there are no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns whether the elements are not computed yet.
    pub fn is_pending(&self) -> bool {
        matches!(*self.state(), State::Pending(..))
    }

    /// Returns whether views or arrays use the same memory, so that they would see a
    /// write to this tensor.
    pub fn is_shared(&self) -> bool {
        match &*self.state() {
            State::Ready(place) => place.array.is_shared(),
            State::Pending(..) => false,
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn size(&self) -> u32 {
        if self.is_pending() { self.0.size } else { 1 }
    }

    /// Returns the expression, unless the tensor has memory.
    pub(crate) fn expr(&self) -> Option<Arc<Expr>> {
        match &*self.state() {
            State::Pending(expr, _) => Some(expr.clone()),
            State::Ready(_) => None,
        }
    }

    /// Returns the memory, if the tensor has any.
    fn known(&self) -> Option<Place> {
        match &*self.state() {
            State::Ready(place) => Some(place.clone()),
            State::Pending(..) => None,
        }
    }
}

/// Evaluation.
impl Tensor {
    /// Computes the elements, unless that happened before. The launch may still run on
    /// return.
    pub fn eval(&self) -> Result<()> {
        self.place().map(drop)
    }

    /// Returns the memory, and computes the elements for it if necessary.
    pub(crate) fn place(&self) -> Result<Place> {
        if let Some(place) = self.known() {
            return Ok(place);
        }

        self.ready(&mut self.0.device.graph())
    }

    /// Like [`place`](Self::place), while the graph is locked.
    pub(crate) fn ready(&self, cache: &mut Cache) -> Result<Place> {
        let Some(expr) = self.expr() else {
            return Ok(self.known().expect("a tensor stays ready"));
        };

        let place = fuse::compute(cache, self, &expr)?;
        let ready = State::Ready(place.clone());

        // From now on, those who read this tensor read memory.
        let mut state = self.state();
        let old = std::mem::replace(&mut *state, ready);
        if let State::Pending(_, readers) = &old {
            place.array.watch(readers.iter().cloned());
        }

        drop(state);
        drop(old);

        Ok(place)
    }

    /// Returns the elements as an array that a kernel can take. Fails if they do not
    /// follow each other in memory, as [`Tensor::copy`] has them.
    pub fn array(&self) -> Result<Array> {
        self.place()?.array(self.shape()).ok_or_else(|| {
            Error::new("the elements have gaps or another order in memory: take a copy")
        })
    }

    /// Returns the memory that the elements are in, the position of the first one, and the
    /// distance of neighbors along each axis, both in elements.
    pub fn memory(&self) -> Result<(Array, usize, Vec<isize>)> {
        let place = self.place()?;

        Ok((place.array, place.offset, place.strides))
    }

    /// Returns the elements as an array, which is a copy if they have gaps.
    pub fn flat(&self) -> Result<Array> {
        match self.place()?.array(self.shape()) {
            Some(array) => Ok(array),
            None => self.copy()?.array(),
        }
    }

    /// Copies the elements to the host, in the layout of the device: in row-major order,
    /// with those of less than a byte packed from the least bit on.
    pub fn read(&self) -> Result<Vec<u8>> {
        let array = self.flat()?;
        let mut out = vec![0; array.bytes()];
        array.read(&mut out)?;

        Ok(out)
    }

    /// Copies the elements to the host. `T` has to be their type.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        if T::DTYPE != self.dtype() {
            return Err(Error::new(format!(
                "the elements are {}, not {}",
                self.dtype(),
                T::DTYPE
            )));
        }

        let bytes = self.read()?;

        Ok((unpack(&bytes, T::DTYPE.bits()).take(self.len()))
            .map(T::of)
            .collect())
    }

    /// Returns the only element.
    pub fn item(&self) -> Result<Num> {
        if self.len() != 1 {
            return Err(Error::new(format!(
                "only a tensor with one element is a number, not one of shape {:?}",
                self.shape()
            )));
        }

        let bytes = self.read()?;
        let bits = unpack(&bytes, self.dtype().bits()).next().unwrap_or(0);

        Ok(self.dtype().decode(bits))
    }

    /// Replaces the elements by those of another tensor, which are converted and
    /// broadcast. All that share the memory see it.
    pub fn assign(&self, value: &Self) -> Result<()> {
        self.put(value.cast(self.dtype())?, false)
    }

    /// Replaces each element by a function of it and an operand, in place. All that
    /// share the memory see it.
    pub fn apply(&self, fun: Fun, other: impl Into<Operand>) -> Result<()> {
        let value = Self::call(fun, self, other)?;
        if value.dtype().is_float() && !self.dtype().is_float() {
            return Err(Error::new(format!(
                "{} cannot hold the result, which is {}",
                self.dtype(),
                value.dtype()
            )));
        }

        self.put(value.cast(self.dtype())?, true)
    }

    /// Writes the elements of `value`. If it is `ours`, nobody else has a handle of it.
    fn put(&self, value: Self, ours: bool) -> Result<()> {
        fits(value.shape(), self.shape())?;
        if self.is_empty() {
            return Ok(());
        }

        let place = self.place()?;
        let mut steps = place.strides.iter().zip(self.shape());
        if steps.any(|(&s, &d)| s == 0 && d > 1) {
            return Err(Error::new(
                "the elements of a repeated tensor share memory: take a copy to write them",
            ));
        }

        fuse::assign(
            &mut self.device().graph(),
            &place,
            self.shape(),
            &value,
            ours,
        )
    }

    /// Gives every element the same number.
    pub fn fill(&self, num: impl Into<Num>) -> Result<()> {
        let bits = self.dtype().encode(num.into()).map_err(Error)?;
        let place = self.place()?;

        if let Some(array) = place.array(self.shape()) {
            return array.fill(bits);
        }

        let num = Self::lazy(self.device(), self.dtype(), Vec::new(), Expr::Num(bits))?;
        self.assign(&num)
    }
}

/// Views, which share the memory. A pending tensor is computed first.
impl Tensor {
    fn view(&self, place: Place, shape: Vec<usize>) -> Result<Self> {
        if shape.len() > RANK {
            return Err(Error::new(format!("a tensor has at most {RANK} axes")));
        }

        let state = State::Ready(place);

        Ok(Self::new(
            self.device().clone(),
            self.dtype(),
            shape,
            1,
            state,
        ))
    }

    /// Returns a part, with an index for each axis from the first on. The others are
    /// kept as a whole.
    pub fn index(&self, at: &[At]) -> Result<Self> {
        let old = self.place()?;
        let mut offset = old.offset as isize;
        let (mut shape, mut strides) = (Vec::new(), Vec::new());
        let mut axes = self.shape().iter().copied().zip(old.strides);

        for &at in at {
            if at == At::New {
                shape.push(1);
                strides.push(0);
                continue;
            }

            let Some((extent, stride)) = axes.next() else {
                return Err(Error::new(format!(
                    "a tensor of shape {:?} takes no more than {} indices",
                    self.shape(),
                    self.shape().len()
                )));
            };

            match at {
                At::One(k) => {
                    let from = if k < 0 { k + extent as isize } else { k };
                    if from < 0 || from >= extent as isize {
                        return Err(Error::new(format!("{k} is not within {extent} elements")));
                    }
                    offset += from * stride;
                }

                At::Range { start, count, step } => {
                    let last = start as isize + step * (count.max(1) as isize - 1);
                    if count > 0 && (start >= extent || last < 0 || last >= extent as isize) {
                        return Err(Error::new(format!(
                            "{count} elements from {start} on in steps of {step} are not \
                             within {extent}"
                        )));
                    }

                    if count > 0 {
                        offset += start as isize * stride;
                    }
                    shape.push(count);
                    strides.push(stride * step);
                }

                At::All | At::New => {
                    shape.push(extent);
                    strides.push(stride);
                }
            }
        }

        for (extent, stride) in axes {
            shape.push(extent);
            strides.push(stride);
        }

        let place = Place {
            array: old.array,
            offset: offset as usize,
            strides,
        };

        self.view(place, shape)
    }

    /// Returns `count` neighbors along an axis, from `start` on.
    pub fn slice(&self, axis: usize, start: usize, count: usize) -> Result<Self> {
        let mut at = vec![At::All; axis];
        at.push(At::Range {
            start,
            count,
            step: 1,
        });

        self.index(&at)
    }

    /// Returns the axes in another order. `order` names the source of each.
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        let mut sorted = order.to_vec();
        sorted.sort_unstable();

        if !sorted.into_iter().eq(0..self.shape().len()) {
            return Err(Error::new(format!(
                "{order:?} does not name each of {} axes once",
                self.shape().len()
            )));
        }

        let old = self.place()?;
        let place = Place {
            strides: order.iter().map(|&k| old.strides[k]).collect(),
            ..old
        };

        self.view(place, order.iter().map(|&k| self.shape()[k]).collect())
    }

    /// Adds an axis of extent 1, whose number `k` counts from the end if it is negative.
    pub fn expand(&self, k: isize) -> Result<Self> {
        let k = axis(k, self.shape().len() + 1)?;
        let mut at = vec![At::All; k];
        at.push(At::New);

        self.index(&at)
    }

    /// Removes an axis of extent 1, or all of them.
    pub fn squeeze(&self, k: Option<isize>) -> Result<Self> {
        let k = k.map(|k| axis(k, self.shape().len())).transpose()?;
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
            .map(|x| if goes(x) { At::One(0) } else { At::All })
            .collect();

        self.index(&at)
    }

    /// Returns the elements whose indices along two axes are the same. The second axis goes
    /// away.
    pub fn join(&self, a: usize, b: usize) -> Result<Self> {
        let rank = self.shape().len();
        if a >= rank || b >= rank || a == b || self.shape()[a] != self.shape()[b] {
            return Err(Error::new(format!(
                "the axes {a} and {b} of {:?} have no diagonal",
                self.shape()
            )));
        }

        let mut place = self.place()?;
        let mut shape = self.shape().to_vec();
        place.strides[a] += place.strides[b];
        place.strides.remove(b);
        shape.remove(b);

        self.view(place, shape)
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

        self.view(Place { strides, ..old }, shape.to_vec())
    }

    /// Returns the elements in another shape. One extent may be -1. The result shares
    /// the memory unless the elements have gaps that do not fit the shape.
    pub fn reshape(&self, dims: &[isize]) -> Result<Self> {
        let wrong = || {
            Error::new(format!(
                "{} elements do not have the shape {dims:?}",
                self.len()
            ))
        };

        let known = (dims.iter().filter(|&&d| d != -1))
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
            .ok_or_else(wrong)?;
        let open = dims.iter().filter(|&&d| d == -1).count();

        let rest = match open {
            0 if known == self.len() => 1,
            1 if known > 0 && self.len().is_multiple_of(known) => self.len() / known,
            _ => return Err(wrong()),
        };
        let shape: Vec<usize> = (dims.iter())
            .map(|&d| if d == -1 { rest } else { d as usize })
            .collect();

        let place = self.place()?;
        if let Some(strides) = restride(self.shape(), &place.strides, &shape) {
            return self.view(Place { strides, ..place }, shape);
        }

        self.copy()?.reshape(dims)
    }
}

/// Returns the strides of another shape for the same elements, if there are any.
///
/// Axes of both shapes fall into the smallest groups with as many elements. Within a
/// group, the old ones have to be dense.
fn restride(from: &[usize], strides: &[isize], to: &[usize]) -> Option<Vec<isize>> {
    let old: Vec<(usize, isize)> = (from.iter().copied().zip(strides.iter().copied()))
        .filter(|&(d, _)| d != 1)
        .collect();

    if from.contains(&0) {
        return Some(dense(to));
    }

    let mut out = vec![0; to.len()];
    let (mut i, mut j) = (0, 0);

    while i < old.len() {
        let (first_old, first_new) = (i, j);
        let (mut a, mut b) = (old[i].0, 1);
        i += 1;

        while j < to.len() && b < a || b != a {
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

/// Returns how many outer axes a shape lacks to broadcast to another, or fails if it
/// does not.
fn fits(from: &[usize], to: &[usize]) -> Result<usize> {
    let skip = to.len().checked_sub(from.len());
    let known = skip.filter(|&skip| {
        let mut pairs = from.iter().zip(&to[skip..]);
        pairs.all(|(&a, &b)| a == b || a == 1)
    });

    known.ok_or_else(|| Error::new(format!("the shape {from:?} does not broadcast to {to:?}")))
}

/// Returns the number of elements of a shape.
pub(crate) fn count(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }

    (shape.iter())
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::new(format!("the shape {shape:?} is too large")))
}

/// Writes elements of 1 to 64 bits one after another, from the least bit on.
pub fn pack(items: impl Iterator<Item = u64>, bits: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(items.size_hint().0 * bits as usize / 8 + 1);

    if bits >= 8 {
        for v in items {
            out.extend_from_slice(&v.to_le_bytes()[..bits as usize / 8]);
        }

        return out;
    }

    let mut used = 8;
    for v in items {
        if used == 8 {
            out.push(0);
            used = 0;
        }

        if let Some(last) = out.last_mut() {
            *last |= (v as u8) << used;
        }
        used += bits;
    }

    out
}

/// Returns elements that [`pack`] wrote. The rest of the last byte gives more.
pub fn unpack(bytes: &[u8], bits: u32) -> impl Iterator<Item = u64> + '_ {
    let size = (bits as usize / 8).max(1);
    let each = 8 / bits.min(8);

    bytes.chunks_exact(size).flat_map(move |chunk| {
        let mut word = [0; 8];
        word[..size].copy_from_slice(chunk);
        let word = u64::from_le_bytes(word);
        let mask = u64::MAX >> (64 - bits);

        (0..each).map(move |k| word >> (k * bits) & mask)
    })
}
