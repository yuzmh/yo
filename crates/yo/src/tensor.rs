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
    unpack,
};

/// The most operations of a pending tensor. Its operands are computed if it would have
/// more, so that kernels stay small and nothing is recursive without bounds.
const MOST: u32 = 64;

/// The most bytes that the host fills. A kernel does it for more, which needs no copy to a
/// GPU, and on a CPU runs on all cores.
const FEW: usize = 1 << 14;

/// The most axes of a tensor.
const RANK: usize = 16;

/// An array with a shape, on a device.
///
/// Clones are the same tensor. Views, such as [`Tensor::index`] gives, share the
/// memory. Operations return new tensors, which are computed when they are needed.
///
/// Shapes broadcast, and types follow from those of the operands, as in NumPy. A `None`
/// or `..` in place of an axis means all of them.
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
    Line(isize, Vec<isize>),

    /// A function of elements, and the type of its operands.
    Fun(Fun, DType, Vec<Tensor>),

    /// Another type.
    Cast(Tensor),

    /// One of four words of noise for each number of an element and a seed, or a number
    /// with the normal distribution.
    Noise(Option<u8>, u64, Tensor),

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

/// Returns the strides of elements that follow each other in row-major order.
pub(crate) fn dense(shape: &[usize]) -> Vec<isize> {
    let mut out = vec![0; shape.len()];
    let mut n = 1isize;

    for (stride, &d) in out.iter_mut().zip(shape).rev() {
        *stride = n;
        // Without elements, some extents may have a product that is too large.
        n = n.saturating_mul(d as isize);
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
        if shape.contains(&0) {
            return self.array.slice(0, 0).ok();
        }
        if !self.is_dense(shape) {
            return None;
        }

        self.array.slice(self.offset, shape.iter().product()).ok()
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
    fn make(device: Device, dtype: DType, shape: Vec<usize>, size: u32, state: State) -> Self {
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

        Ok(Self::make(device.clone(), dtype, shape.to_vec(), 1, state))
    }

    /// Returns a new tensor with undefined elements.
    pub fn empty(device: &Device, shape: &[usize], dtype: DType) -> Result<Self> {
        let array = device.array(dtype.elem, count(shape)?)?;

        Self::from_array(device, array, dtype, shape)
    }

    /// Returns a tensor that `expr` gives the elements of.
    pub(crate) fn lazy(
        device: &Device,
        dtype: DType,
        shape: Vec<usize>,
        expr: Expr,
    ) -> Result<Self> {
        limit(&shape)?;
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
        let out = Self::make(device.clone(), dtype, shape, size, state);

        // Memory that the host may write at any time cannot be read later.
        let exposed = expr.args().iter().filter(|t| t.watch(&out)).count();
        if exposed > 0 {
            out.eval()?;
        }

        Ok(out)
    }

    /// Returns a tensor of the same type with other places in the same memory.
    pub(crate) fn part(&self, place: Place, shape: Vec<usize>) -> Result<Self> {
        limit(&shape)?;
        let state = State::Ready(place);

        Ok(Self::make(
            self.device().clone(),
            self.dtype(),
            shape,
            1,
            state,
        ))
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
        count(self.shape()).expect("the shape was checked")
    }

    /// Returns the size in bytes, as [`read`](Self::read) copies them.
    pub fn bytes(&self) -> usize {
        (self.len() * self.dtype().bits() as usize).div_ceil(8)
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
        if self.is_pending() {
            self.ready(&mut self.0.device.graph())?;
        }

        Ok(())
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
        self.dense()?.ok_or_else(|| {
            Error::new("the elements have gaps or another order in memory: take a copy")
        })
    }

    /// Returns the memory that the elements are in, the position of the first one, and the
    /// distance of neighbors along each axis, both in elements.
    pub fn memory(&self) -> Result<(Array, usize, Vec<isize>)> {
        let place = self.place()?;

        Ok((place.array, place.offset, place.strides))
    }

    /// Returns the elements as an array, unless they have gaps.
    pub(crate) fn dense(&self) -> Result<Option<Array>> {
        if let State::Ready(place) = &*self.state() {
            return Ok(place.array(self.shape()));
        }

        Ok(self.place()?.array(self.shape()))
    }

    /// Returns the elements as an array, which is a copy if they have gaps.
    pub fn flat(&self) -> Result<Array> {
        match self.dense()? {
            Some(array) => Ok(array),
            None => self.copy()?.array(),
        }
    }

    /// Copies the elements to the host, in the layout of the device: in row-major order,
    /// with those of less than a byte packed from the least bit on.
    pub fn read(&self) -> Result<Vec<u8>> {
        let mut out = vec![0; self.bytes()];
        self.read_to(&mut out)?;

        Ok(out)
    }

    /// Like [`read`](Self::read), to memory that is there already.
    pub fn read_to(&self, out: &mut [u8]) -> Result<()> {
        self.flat()?.read(out)
    }

    /// Replaces the elements by those of the host, in the layout of [`read`](Self::read).
    pub fn write(&self, bytes: &[u8]) -> Result<()> {
        if let Some(array) = self.dense()? {
            return array.write(bytes);
        }

        let new = Self::from_bytes(self.device(), bytes, self.shape(), self.dtype())?;

        self.assign(new)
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
        let items = unpack(&bytes, T::DTYPE.bits()).take(self.len());

        Ok(items.map(T::of).collect())
    }

    /// Copies the elements to the host as numbers, whatever their type.
    pub fn numbers(&self) -> Result<Vec<Num>> {
        let bytes = self.read()?;
        let items = unpack(&bytes, self.dtype().bits()).take(self.len());

        Ok(items.map(|bits| self.dtype().decode(bits)).collect())
    }

    /// Returns the only element.
    pub fn item(&self) -> Result<Num> {
        if self.len() != 1 {
            return Err(Error::new(format!(
                "only a tensor with one element is a number, not one of shape {:?}",
                self.shape()
            )));
        }

        Ok(self.numbers()?[0])
    }
}

/// Writes. All tensors that share the memory see them, but not expressions from before.
impl Tensor {
    /// Replaces the elements by those of an operand, which are converted and broadcast.
    pub fn assign(&self, value: impl Into<Operand>) -> Result<()> {
        match value.into() {
            Operand::Tensor(value) => self.put(value.cast(self.dtype())?, false),
            Operand::Num(num) => self.fill(num),
        }
    }

    /// Replaces each element by a function of it and an operand, in place.
    pub fn apply(&self, fun: Fun, other: impl Into<Operand>) -> Result<()> {
        self.put(self.applied(fun, other)?, true)
    }

    /// Returns what [`apply`](Self::apply) would write, without a write.
    pub fn applied(&self, fun: Fun, other: impl Into<Operand>) -> Result<Self> {
        let value = Self::call(fun, self, other)?;
        if value.dtype().is_float() && !self.dtype().is_float() {
            return Err(Error::new(format!(
                "{} cannot hold the result, which is {}",
                self.dtype(),
                value.dtype()
            )));
        }
        fits(value.shape(), self.shape())?;

        value.cast(self.dtype())
    }

    /// Writes the elements of `value`. If it is `ours`, nobody else has a handle of it.
    fn put(&self, value: Self, ours: bool) -> Result<()> {
        self.meets(&value)?;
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

        let mut cache = self.device().graph();

        fuse::assign(&mut cache, &place, self.shape(), &value, ours)
    }

    /// Gives every element the same number.
    pub fn fill(&self, num: impl Into<Num>) -> Result<()> {
        let bits = self.dtype().encode(num.into()).map_err(Error)?;
        let place = self.place()?;

        if let Some(array) = place.array(self.shape())
            && array.bytes() <= FEW
        {
            return array.fill(bits);
        }

        let num = Self::lazy(self.device(), self.dtype(), Vec::new(), Expr::Num(bits))?;

        self.put(num, true)
    }

    /// Fails if another tensor is on another device.
    pub(crate) fn meets(&self, other: &Self) -> Result<()> {
        if other.device() == self.device() {
            return Ok(());
        }

        Err(Error::new(format!(
            "the operands are on {} and {}: move one with `to`",
            self.device().name(),
            other.device().name()
        )))
    }
}

/// Fails if a shape has too many axes.
fn limit(shape: &[usize]) -> Result<()> {
    if shape.len() > RANK {
        return Err(Error::new(format!("a tensor has at most {RANK} axes")));
    }

    Ok(())
}

/// Returns how many outer axes a shape lacks to broadcast to another, or fails if it
/// does not.
pub(crate) fn fits(from: &[usize], to: &[usize]) -> Result<usize> {
    let skip = to.len().checked_sub(from.len());
    let known = skip.filter(|&skip| {
        let mut pairs = from.iter().zip(&to[skip..]);
        pairs.all(|(&a, &b)| a == b || a == 1)
    });

    known.ok_or_else(|| Error::new(format!("the shape {from:?} does not broadcast to {to:?}")))
}

/// Returns the number of elements of a shape, or fails if there are too many.
pub fn count(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }

    (shape.iter())
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::new(format!("the shape {shape:?} is too large")))
}
