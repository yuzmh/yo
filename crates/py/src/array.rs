//! Arrays: tensors with the interface of NumPy.
//!
//! All that computes is in [`yo::Tensor`]. Here are the conversions of arguments, and the
//! protocols of Python.

use std::{
    ffi::{c_int, c_void},
    path::PathBuf,
    ptr,
    sync::{Mutex, MutexGuard, PoisonError},
};

use pyo3::{
    exceptions::{PyBufferError, PyIndexError, PyOverflowError, PyTypeError, PyValueError},
    ffi,
    prelude::*,
    types::{
        PyByteArray, PyBytes, PyEllipsis, PyInt, PyList, PyMemoryView, PySequence, PySlice,
        PyString, PyTuple,
    },
};
use yo::{At, Fun, Num, Operand, Tensor, unpack};

use crate::{
    dev::{Device, Dims, ask, raise, run},
    dtype::{DType, expect, number, object},
    host::{Data, Host, nest},
    val::{Axes, Value, several},
};

/// An array on a device.
///
/// Operations on arrays work on each element, and broadcast as in NumPy. They only write
/// down what to compute. The elements are computed when they are needed, a whole
/// expression at once: to read them, for a kernel, for a slice, or with `eval()`. What a
/// variable still holds then is kept, and all else needs no memory.
///
/// Slices with any step, transposed and broadcast arrays share the memory, which goes back
/// to the device with the last of them.
///
/// A kernel gets a pointer to the first element, and the others behind it in row-major
/// order. If the elements lie in another way, it gets a copy, whose elements are written
/// back if the kernel changes them.
///
/// Types: two arrays give the smallest type that has all values of both. An integer next to
/// a float takes its type, and u64 next to a signed integer gives i64. A number of Python
/// takes the type of the array, but a float turns integers into f32, and an integer turns
/// Booleans into i32. `/` and functions such as `exp` take integers as f32. Sums of
/// integers have at least 32 bits.
#[pyclass(frozen, weakref, module = "yothon")]
pub struct Array {
    /// Nothing after `free`. An operation in place may replace it.
    tensor: Mutex<Option<Tensor>>,
    pub device: yo::Device,
    pub dtype: yo::DType,
    shape: Vec<usize>,
}

/// What stands next to an array in an operation.
#[derive(FromPyObject)]
pub enum Other<'py> {
    Array(Bound<'py, Array>),
    Any(Bound<'py, PyAny>),
}

/// What an operation gives: an array, or `NotImplemented`.
pub type Out = PyResult<Py<PyAny>>;

impl Array {
    pub fn new(tensor: Tensor) -> Self {
        Self {
            device: tensor.device().clone(),
            dtype: tensor.dtype(),
            shape: tensor.shape().to_vec(),
            tensor: Mutex::new(Some(tensor)),
        }
    }

    fn slot(&self) -> MutexGuard<'_, Option<Tensor>> {
        self.tensor.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns the tensor, which lives at least as long as the result.
    pub fn tensor(&self) -> PyResult<Tensor> {
        let tensor = self.slot().clone();

        tensor.ok_or_else(|| PyValueError::new_err("the array was freed"))
    }

    /// Returns the only element.
    fn num(&self, py: Python<'_>) -> PyResult<Num> {
        let tensor = self.tensor()?;

        ask(py, || tensor.item())
    }

    /// Returns the tensor after its elements were computed.
    pub fn ready(&self, py: Python<'_>) -> PyResult<Tensor> {
        let tensor = self.tensor()?;
        if tensor.is_pending() {
            run(py, || tensor.eval())?;
        }

        Ok(tensor)
    }

    /// Returns the elements for the host.
    pub fn host(&self, py: Python<'_>) -> PyResult<Host> {
        let tensor = self.tensor()?;
        let bytes = PyBytes::new_with(py, tensor.bytes(), |out| run(py, || tensor.read_to(out)))?;

        Ok(Host {
            shape: self.shape.clone(),
            dtype: self.dtype,
            data: Data::Bytes(bytes.into(), self.dtype.bits()),
        })
    }

    /// Returns an operand next to this array, or `None` if it is something else.
    pub fn operand(&self, py: Python<'_>, other: Other<'_>) -> PyResult<Option<Operand>> {
        let other = match other {
            Other::Array(array) => return Ok(Some(array.get().tensor()?.into())),
            Other::Any(other) => other,
        };

        if other.is_instance_of::<Value>() || other.is_none() || other.is_instance_of::<PyString>()
        {
            return Ok(None);
        }

        // NumPy gives its arrays the methods of numbers.
        let has_axes = match other.getattr_opt("ndim")? {
            Some(rank) => rank.extract::<usize>()? > 0,
            None => other.cast::<PySequence>().is_ok(),
        };
        if !has_axes {
            return Ok(number(&other)?.map(Operand::Num));
        }

        let array = Device(self.device.clone()).array(py, &other, None)?;

        Ok(Some(array.tensor()?.into()))
    }

    /// Like [`operand`](Self::operand), for a function that takes nothing else.
    pub fn expect(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Operand> {
        let known = self.operand(py, other.extract()?)?;

        known.ok_or_else(|| {
            let kind = other.get_type();
            PyTypeError::new_err(format!("{kind} is no array and no number"))
        })
    }

    /// Applies a function to this array and another operand, in the other order if they
    /// are `swapped`.
    pub fn with(&self, py: Python<'_>, fun: Fun, other: Other<'_>, swapped: bool) -> Out {
        let this = Operand::from(self.tensor()?);
        let Some(other) = self.operand(py, other)? else {
            return Ok(py.NotImplemented());
        };

        let args = if swapped {
            [other, this]
        } else {
            [this, other]
        };
        let out = ask(py, || Tensor::map(fun, &args))?;

        Ok(Py::new(py, Self::new(out))?.into_any())
    }

    pub fn alone(&self, py: Python<'_>, fun: Fun) -> PyResult<Self> {
        self.make(py, |t| Tensor::map(fun, &[t.into()]))
    }

    /// Returns a new array that follows from this one.
    pub fn make(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&Tensor) -> yo::Result<Tensor> + Send,
    ) -> PyResult<Self> {
        let tensor = self.tensor()?;

        ask(py, || f(&tensor)).map(Self::new)
    }

    /// Replaces each element by a function of it and another operand.
    ///
    /// If nobody shares the memory, this only writes down what to compute, which can be a
    /// part of what comes next. Else all that share it have to see the result.
    pub fn update(&self, py: Python<'_>, fun: Fun, other: Bound<'_, PyAny>) -> PyResult<()> {
        let other = self.expect(py, &other)?;
        let tensor = self.tensor()?;

        if tensor.is_shared() {
            return ask(py, || tensor.apply(fun, other));
        }

        let new = ask(py, || tensor.applied(fun, other))?;
        *self.slot() = Some(new);

        Ok(())
    }

    /// Combines elements along some axes, or along all without any.
    pub fn fold(
        &self,
        py: Python<'_>,
        axis: Option<Axes>,
        keep: bool,
        f: impl FnOnce(&Tensor, yo::Axes) -> yo::Result<Tensor> + Send,
    ) -> PyResult<Self> {
        let axes = match axis {
            None => yo::Axes::from(..),
            Some(Axes::One(k)) => (k as isize).into(),
            Some(Axes::Many(list)) => {
                let list: Vec<isize> = list.into_iter().map(|k| k as isize).collect();
                list.into()
            }
        };

        self.make(py, |t| f(t, axes.keep(keep)))
    }

    /// Returns a view for a key, and the positions in it along an axis if the key has any.
    fn find(&self, key: &Bound<'_, PyAny>) -> PyResult<(Tensor, Option<(Tensor, isize)>)> {
        let at: Vec<At> = match key.cast::<PyTuple>() {
            Ok(list) => list.iter().map(|k| self.at(&k)).collect::<PyResult<_>>()?,
            Err(_) => vec![self.at(key)?],
        };

        let tensor = self.ready(key.py())?;

        tensor.view(&at).map_err(|e| PyIndexError::new_err(e.0))
    }

    /// Reads the index of one axis.
    fn at(&self, key: &Bound<'_, PyAny>) -> PyResult<At> {
        if key.is_none() {
            return Ok(At::New);
        }
        if key.is_instance_of::<PyEllipsis>() {
            return Ok(At::Rest);
        }
        if let Ok(slice) = key.cast::<PySlice>() {
            return range(slice);
        }
        if !key.is_instance_of::<PyInt>() && is_list(key)? {
            return self.positions(key).map(At::List);
        }

        key.extract().map(At::One).map_err(|e| {
            if e.is_instance_of::<PyOverflowError>(key.py()) {
                return PyIndexError::new_err(format!("{key} is not within the axis"));
            }

            PyTypeError::new_err(format!(
                "an index is an integer, a slice, None, ... or an array of integers, not {}",
                key.get_type()
            ))
        })
    }

    /// Reads an array of integers.
    pub fn positions(&self, key: &Bound<'_, PyAny>) -> PyResult<Tensor> {
        let mut array = match key.cast::<Self>() {
            Ok(array) => array.get().tensor()?,
            Err(_) => Device(self.device.clone())
                .array(key.py(), key, None)?
                .tensor()?,
        };

        // An empty list has no integers that tell its type.
        if array.is_empty() {
            array = run(key.py(), || array.cast(yo::DType::I32))?;
        }
        if array.dtype() == yo::DType::U1 {
            return Err(PyIndexError::new_err(
                "how many elements a mask leaves depends on it: use yothon.where, or assign to a[mask]",
            ));
        }
        if array.dtype().is_float() {
            return Err(PyIndexError::new_err("an index is an integer, not a float"));
        }

        Ok(array)
    }

    /// Returns the memory of the tensor, the address of the first element for the host, and
    /// the strides, if the device is the CPU. The host may write only if `writes` is set.
    fn share(
        &self,
        py: Python<'_>,
        tensor: &Tensor,
        writes: bool,
    ) -> PyResult<(yo::Array, *mut u8, Vec<isize>)> {
        let (array, offset, strides) = run(py, || tensor.memory())?;

        if self.dtype.bits() < 8 {
            return Err(PyBufferError::new_err(format!(
                "{} has no elements of whole bytes to share: use numpy()",
                self.dtype.name()
            )));
        }

        let first = if writes {
            py.detach(|| array.expose().map(|p| p.map(|p| p as usize)))
                .map_err(raise)?
                .map(|p| p as *mut u8)
        } else {
            array.host()
        };
        let Some(first) = first else {
            return Err(PyBufferError::new_err(format!(
                "the host cannot see the memory of {}: use numpy(), or to(yothon.device(\"cpu\"))",
                self.device.name()
            )));
        };

        let first = first.wrapping_add(offset * self.dtype.bits() as usize / 8);

        Ok((array, first, strides))
    }
}

/// Returns whether an index is an array or a list.
fn is_list(key: &Bound<'_, PyAny>) -> PyResult<bool> {
    match key.getattr_opt("ndim")? {
        Some(rank) => Ok(rank.extract::<usize>()? > 0),
        None => Ok(key.is_instance_of::<PyList>() || key.is_instance_of::<Array>()),
    }
}

/// Reads a slice, whose ends clip as in Python.
fn range(slice: &Bound<'_, PySlice>) -> PyResult<At> {
    let (mut start, mut stop, mut step) = (0, 0, 0);

    // SAFETY: the object is a slice, and the pointers lead to three numbers.
    let state = unsafe { ffi::PySlice_Unpack(slice.as_ptr(), &mut start, &mut stop, &mut step) };
    if state < 0 {
        return Err(PyErr::fetch(slice.py()));
    }

    Ok(At::Range { start, stop, step })
}

/// What the memory of a shared array needs until Python lets it go.
struct Export {
    _array: yo::Array,
    shape: Vec<isize>,
    strides: Vec<isize>,
}

/// Properties, and copies to the host.
#[pymethods]
impl Array {
    /// The extents.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.shape)
    }

    /// The number of axes.
    #[getter]
    fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// The type of the elements.
    #[getter]
    fn dtype(&self) -> DType {
        self.dtype.into()
    }

    /// The device that holds the array.
    #[getter]
    fn device(&self) -> Device {
        Device(self.device.clone())
    }

    /// The number of elements.
    #[getter]
    fn size(&self) -> usize {
        yo::count(&self.shape).expect("the tensor exists")
    }

    /// The size in bytes. Elements of less than a byte are packed.
    #[getter]
    fn nbytes(&self) -> u128 {
        // The elements of a repeated array may be more than memory can have.
        (self.size() as u128 * u128::from(self.dtype.bits())).div_ceil(8)
    }

    /// Computes the elements now, and returns the array.
    fn eval(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        let tensor = slf.get().tensor()?;
        run(py, || tensor.eval())?;

        Ok(slf)
    }

    /// Copies the contents to an array of NumPy, after all launches so far.
    ///
    /// NumPy has no bf16, u2 and u4, which become float32 and uint8. u1 becomes bool. With
    /// `copy=False`, the result is the memory of the array itself, which only the CPU
    /// permits. Expressions are then computed at once, as either side may write it.
    #[pyo3(signature = (*, copy=true))]
    fn numpy<'py>(slf: &Bound<'py, Self>, copy: bool) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let numpy = py.import("numpy")?;

        if !copy {
            this.share(py, &this.tensor()?, true)?;
            // NumPy would take a copy of an array that has no view.
            return numpy.call_method1("asarray", (PyMemoryView::from(slf)?,));
        }

        let tensor = this.tensor()?;
        let (name, tensor) = run(py, || {
            let (name, tensor) = tensor.to_numpy()?;
            tensor.eval()?;

            Ok((name, tensor))
        })?;

        let bytes =
            PyByteArray::new_with(py, tensor.bytes(), |out| run(py, || tensor.read_to(out)))?;
        let shape = PyTuple::new(py, &this.shape)?;
        let flat = numpy.call_method1("frombuffer", (bytes, name))?;

        flat.call_method1("reshape", (shape,))
    }

    /// Lets `numpy.asarray` and the like read the array. On the CPU they use the memory
    /// itself.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        slf: &Bound<'py, Self>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "NumPy cannot use the memory of the device without a copy",
            ));
        }

        let out = Self::numpy(slf, true)?;

        slf.py()
            .import("numpy")?
            .call_method1("asarray", (out, dtype))
    }

    /// Lets the host see the memory of the CPU. It can write only what `numpy(copy=False)`
    /// has shared.
    ///
    /// # Safety
    ///
    /// Python gives a valid `view`, and releases it once.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        // SAFETY: the view is valid. Python wants no object in it after an error.
        unsafe { (*view).obj = ptr::null_mut() };

        let this = slf.get();
        let tensor = this.tensor()?;
        let asks = |flag| flags & flag == flag;
        let writes = asks(ffi::PyBUF_WRITABLE);
        let (array, first, strides) = this.share(slf.py(), &tensor, writes)?;

        let rows = || tensor.array().is_ok();
        let columns = || tensor.transpose().is_ok_and(|t| t.array().is_ok());
        let fits = if asks(ffi::PyBUF_C_CONTIGUOUS) || !asks(ffi::PyBUF_STRIDES) {
            rows()
        } else if asks(ffi::PyBUF_F_CONTIGUOUS) {
            columns()
        } else {
            !asks(ffi::PyBUF_ANY_CONTIGUOUS) || rows() || columns()
        };
        if !fits {
            return Err(PyBufferError::new_err(
                "the elements have gaps or another order: take a copy()",
            ));
        }

        let format = match this.dtype.name() {
            "u8" => c"B",
            "i8" => c"b",
            "u16" => c"H",
            "i16" => c"h",
            "u32" => c"I",
            "i32" => c"i",
            "u64" => c"Q",
            "i64" => c"q",
            "f16" => c"e",
            "f32" => c"f",
            "f64" => c"d",
            name => {
                return Err(PyBufferError::new_err(format!(
                    "Python has no format for {name}"
                )));
            }
        };

        let size = this.dtype.bits() as isize / 8;
        let is_exposed = writes || array.is_exposed();
        let mut export = Box::new(Export {
            _array: array,
            shape: this.shape.iter().map(|&d| d as isize).collect(),
            strides: strides.iter().map(|s| s * size).collect(),
        });

        // SAFETY: the view is valid. What it points to lives in the box, until
        // `__releasebuffer__` frees it.
        unsafe {
            (*view).buf = first.cast();
            (*view).len = this.size() as isize * size;
            (*view).readonly = c_int::from(!is_exposed);
            (*view).itemsize = size;
            (*view).format = if asks(ffi::PyBUF_FORMAT) {
                format.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).ndim = export.shape.len() as c_int;
            (*view).shape = if asks(ffi::PyBUF_ND) {
                export.shape.as_mut_ptr()
            } else {
                ptr::null_mut()
            };
            (*view).strides = if asks(ffi::PyBUF_STRIDES) {
                export.strides.as_mut_ptr()
            } else {
                ptr::null_mut()
            };
            (*view).suboffsets = ptr::null_mut();
            (*view).internal = Box::into_raw(export).cast::<c_void>();
            (*view).obj = slf.into_any().into_ptr();
        }

        Ok(())
    }

    /// # Safety
    ///
    /// The view comes from `__getbuffer__`.
    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        // SAFETY: the field has the box from `__getbuffer__`, and this is called once.
        unsafe { drop(Box::from_raw((*view).internal.cast::<Export>())) }
    }

    /// Copies the contents to nested lists, after all launches so far.
    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let tensor = self.tensor()?;
        let bytes = run(py, || tensor.read())?;

        // One after another, as a list of all numbers takes much more memory and time.
        let mut items = unpack(&bytes, self.dtype.bits()).map(|v| self.dtype.decode(v));

        nest(py, &self.shape, &mut items)
    }

    /// The only element as a number.
    fn item<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(py, self.num(py)?)
    }

    fn __bool__(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(self.num(py)?.real() != 0.0)
    }

    fn __float__(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.num(py)?.real())
    }

    fn __int__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.item(py)?.call_method0("__int__")
    }

    /// Writes the array to a file of NumPy, `.npy`. `Device.load` reads it.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let tensor = self.tensor()?;

        run(py, || tensor.save(&path))
    }

    /// Gives the memory back without waiting for Python to drop the array.
    ///
    /// Slices of it and running kernels keep the memory until they are done.
    fn free(&self) {
        self.slot().take();
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        const START: &str = "yothon.Array(";

        let text = match self.tensor() {
            Ok(tensor) => py.detach(|| tensor.text(START.len())),
            Err(_) => Ok("freed".into()),
        };
        let text = text.unwrap_or_else(|e| format!("<{e}>"));

        format!(
            "{START}{text}, dtype={}, device=\"{}\")",
            self.dtype.name(),
            self.device.name()
        )
    }
}

/// Copies, writes and views.
#[pymethods]
impl Array {
    /// The elements in another type, as a new array. Floats become integers with saturation.
    fn astype(&self, py: Python<'_>, dtype: DType) -> PyResult<Self> {
        let dtype = dtype.0;

        self.make(py, |t| {
            if t.dtype() == dtype {
                t.renew()
            } else {
                t.cast(dtype)
            }
        })
    }

    /// A new array with the same elements, one behind the other.
    fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        self.make(py, Tensor::copy)
    }

    /// The elements on another device.
    fn to(&self, py: Python<'_>, device: &Device) -> PyResult<Self> {
        self.make(py, |t| t.to(&device.0))
    }

    /// Gives every element the same number.
    fn fill(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let num = expect(value)?;
        self.dtype.encode(num).map_err(PyValueError::new_err)?;
        let tensor = self.tensor()?;

        run(py, || tensor.fill(num))
    }

    /// Replaces the contents by data of the same shape, which `Device.array` accepts.
    fn write(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let host = Host::read(data)?;
        if host.shape != self.shape {
            return Err(PyValueError::new_err(format!(
                "the array has the shape {:?}, and the data {:?}",
                self.shape, host.shape
            )));
        }

        let bytes = host.convert(py, self.dtype)?;
        let tensor = self.tensor()?;

        run(py, || tensor.write(&bytes))
    }

    /// The same elements in another shape. One extent may be -1. The result shares the
    /// memory if the elements follow each other.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, py: Python<'_>, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let dims = several(shape)?;

        self.make(py, |t| t.reshape(&dims))
    }

    /// The elements along one axis.
    fn flatten(&self, py: Python<'_>) -> PyResult<Self> {
        self.make(py, Tensor::flatten)
    }

    /// The array with its axes in another order, or in the opposite one without any.
    #[pyo3(signature = (*axes))]
    fn transpose(&self, py: Python<'_>, axes: &Bound<'_, PyTuple>) -> PyResult<Self> {
        if axes.is_empty() {
            return self.make(py, Tensor::transpose);
        }
        let order = several(axes)?;

        self.make(py, |t| t.permute(&order))
    }

    /// The array with its axes in the opposite order.
    #[getter]
    #[pyo3(name = "T")]
    fn flipped(&self, py: Python<'_>) -> PyResult<Self> {
        self.make(py, Tensor::transpose)
    }

    /// The array with axes of extent 1 repeated and new outer axes, without a copy.
    #[pyo3(signature = (*shape))]
    fn broadcast_to(&self, py: Python<'_>, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let dims: Dims = match shape.get_item(0) {
            Ok(first) if shape.len() == 1 => first.extract()?,
            _ => shape.extract()?,
        };

        self.make(py, |t| t.broadcast_to(&dims.0))
    }

    /// The array with a new axis of extent 1, whose number is `axis`.
    fn expand_dims(&self, py: Python<'_>, axis: isize) -> PyResult<Self> {
        self.make(py, |t| t.expand(axis))
    }

    /// The array without an axis of extent 1, or without all of them.
    #[pyo3(signature = (axis=None))]
    fn squeeze(&self, py: Python<'_>, axis: Option<isize>) -> PyResult<Self> {
        self.make(py, |t| t.squeeze(axis))
    }

    /// A part of the array, with integers, slices, `None` for a new axis and `...`, which
    /// shares the memory. An array of integers takes parts along its axis, as `take` does.
    fn __getitem__(&self, py: Python<'_>, at: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (view, positions) = self.find(at)?;
        let Some((positions, axis)) = positions else {
            return Ok(Self::new(view));
        };

        ask(py, || view.take(&positions, axis)).map(Self::new)
    }

    /// Replaces a part, or the elements where a Boolean array is true.
    fn __setitem__(
        &self,
        py: Python<'_>,
        at: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let value = self.expect(py, value)?;
        if let Operand::Num(n) = value {
            self.dtype.encode(n).map_err(PyValueError::new_err)?;
        }

        if let Some(mask) = self.mask(at)? {
            let tensor = self.tensor()?;
            let fits = tensor.shape().starts_with(mask.shape());
            let done = py.detach(|| tensor.assign_where(&mask, value));

            return done.map_err(|e| {
                if fits {
                    PyValueError::new_err(e.0)
                } else {
                    PyIndexError::new_err(e.0)
                }
            });
        }

        let (view, positions) = self.find(at)?;
        if positions.is_some() {
            return Err(PyIndexError::new_err(
                "elements at the positions of an array cannot be replaced",
            ));
        }

        ask(py, || view.assign(value))
    }

    fn __len__(&self) -> PyResult<usize> {
        let first = self.shape.first();

        first
            .copied()
            .ok_or_else(|| PyTypeError::new_err("the array has no axis"))
    }

    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let builtins = slf.py().import("builtins")?;
        let count = builtins.call_method1("range", (slf.len()?,))?;

        builtins.call_method1("map", (slf.getattr("__getitem__")?, count))
    }
}

impl Array {
    /// Returns a key that is a Boolean array.
    fn mask(&self, key: &Bound<'_, PyAny>) -> PyResult<Option<Tensor>> {
        if key.is_instance_of::<PyTuple>() || !is_list(key)? {
            return Ok(None);
        }

        Ok(match self.operand(key.py(), key.extract()?)? {
            Some(Operand::Tensor(mask)) if mask.dtype() == yo::DType::U1 => Some(mask),
            _ => None,
        })
    }
}
