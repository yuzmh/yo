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
    exceptions::{PyBufferError, PyIndexError, PyTypeError, PyValueError},
    ffi,
    prelude::*,
    types::{PyByteArray, PyEllipsis, PyInt, PyList, PySequence, PySlice, PyString, PyTuple},
};
use yo::{At, Fun, Operand, Tensor, unpack};
use yo_yl::Scalar;

use crate::{
    dev::{Device, Dims, ask, run},
    dtype::{DType, Num},
    host::{Data, Host, nest},
    val::{Axes, Value},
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
    pub dtype: DType,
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
            dtype: tensor.dtype().into(),
            shape: tensor.shape().to_vec(),
            tensor: Mutex::new(Some(tensor)),
        }
    }

    fn slot(&self) -> MutexGuard<'_, Option<Tensor>> {
        self.tensor.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns the extent of the last axis.
    pub fn last(&self) -> Option<usize> {
        self.shape.last().copied()
    }

    /// Returns the tensor, which lives at least as long as the result.
    pub fn tensor(&self) -> PyResult<Tensor> {
        let tensor = self.slot().clone();

        tensor.ok_or_else(|| PyValueError::new_err("the array was freed"))
    }

    /// Returns the memory for a kernel, or `None` if the elements have gaps.
    pub fn data(&self, py: Python<'_>) -> PyResult<Option<yo::Array>> {
        let tensor = self.tensor()?;

        if tensor.is_pending() {
            run(py, || tensor.eval())?;
        }

        Ok(tensor.array().ok())
    }

    /// Returns the elements for the host, with a byte for each of less than a byte.
    pub fn host(&self, py: Python<'_>) -> PyResult<Host> {
        let tensor = self.tensor()?;
        let mut bytes = run(py, || tensor.read())?;

        let bits = self.dtype.elem.bits();
        if bits < 8 {
            let items = unpack(&bytes, bits).take(tensor.len());
            bytes = items.map(|v| v as u8).collect();
        }

        Ok(Host {
            shape: self.shape.clone(),
            dtype: self.dtype,
            data: Data::Bytes(bytes),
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
            return Ok(Num::read(&other)?.map(|n| Operand::Num(n.into())));
        }

        let array = Device(self.device.clone()).array(py, &other, None)?;

        Ok(Some(array.tensor()?.into()))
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

    /// Like [`with`](Self::with), for a method, which takes nothing else.
    pub fn call(&self, py: Python<'_>, fun: Fun, other: Bound<'_, PyAny>) -> Out {
        let kind = other.get_type();
        let out = self.with(py, fun, other.extract()?, false)?;

        if out.is(py.NotImplemented()) {
            return Err(PyTypeError::new_err(format!(
                "{kind} is no array and no number"
            )));
        }

        Ok(out)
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
        let kind = other.get_type();
        let tensor = self.tensor()?;
        let Some(other) = self.operand(py, other.extract()?)? else {
            return Err(PyTypeError::new_err(format!(
                "{kind} is no array and no number"
            )));
        };

        if tensor.is_shared() {
            return ask(py, || tensor.apply(fun, other));
        }

        let dtype = tensor.dtype();
        let new = ask(py, || {
            let new = Tensor::call(fun, &tensor, other)?;
            if new.dtype().is_float() && !dtype.is_float() {
                return Err(yo::Error::new(format!(
                    "{dtype} cannot hold the result, which is {}",
                    new.dtype()
                )));
            }

            new.cast(dtype)
        })?;
        if new.shape() != self.shape {
            return Err(PyValueError::new_err(format!(
                "the shape {:?} does not broadcast to {:?}",
                new.shape(),
                self.shape
            )));
        }

        *self.slot() = Some(new);

        Ok(())
    }

    pub fn fold(
        &self,
        py: Python<'_>,
        axis: Option<Axes>,
        f: impl FnOnce(&Tensor, Option<&[isize]>) -> yo::Result<Tensor> + Send,
    ) -> PyResult<Self> {
        let axes = axis.map(|axes| match axes {
            Axes::One(k) => vec![k as isize],
            Axes::Many(list) => list.into_iter().map(|k| k as isize).collect(),
        });

        self.make(py, |t| f(t, axes.as_deref()))
    }

    /// Returns a view for a key, and the positions in it along an axis if the key has any.
    fn find<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<(Tensor, Option<(usize, Tensor)>)> {
        let py = key.py();
        let keys: Vec<Bound<'py, PyAny>> = match key.cast::<PyTuple>() {
            Ok(list) => list.iter().collect(),
            Err(_) => vec![key.clone()],
        };

        let is_axis = |k: &&Bound<'_, PyAny>| !k.is_none() && !k.is_instance_of::<PyEllipsis>();
        let used = keys.iter().filter(is_axis).count();
        let rank = self.shape.len();
        if used > rank {
            return Err(PyIndexError::new_err(format!(
                "{used} indices are too many for {rank} axes"
            )));
        }

        let mut at = Vec::with_capacity(rank);
        let mut positions = None;
        let mut axis = 0;
        let mut has_rest = false;

        for key in &keys {
            if key.is_none() {
                at.push(At::New);
                continue;
            }

            if key.is_instance_of::<PyEllipsis>() {
                if std::mem::replace(&mut has_rest, true) {
                    return Err(PyIndexError::new_err("an index has one ... at most"));
                }
                at.extend(vec![At::All; rank - used]);
                axis += rank - used;
                continue;
            }

            let extent = self.shape[axis] as isize;
            axis += 1;

            if let Ok(slice) = key.cast::<PySlice>() {
                let s = slice.indices(extent)?;
                at.push(At::Range {
                    start: s.start.max(0) as usize,
                    count: s.slicelength,
                    step: s.step,
                });
                continue;
            }

            if key.is_instance_of::<PyInt>() || !is_list(key)? {
                let k: isize = key.extract().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "an index is an integer, a slice, None, ... or an array of integers, \
                         not {}",
                        key.get_type()
                    ))
                })?;
                if k < -extent || k >= extent {
                    return Err(PyIndexError::new_err(format!(
                        "{k} is not within {extent} elements"
                    )));
                }
                at.push(At::One(k));
                continue;
            }

            if positions.is_some() {
                return Err(PyIndexError::new_err("an index has one array at most"));
            }
            let place = at.iter().filter(|k| !matches!(k, At::One(_))).count();
            positions = Some((place, self.positions(key)?));
            at.push(At::All);
        }

        let tensor = self.tensor()?;
        let view = run(py, || tensor.index(&at))?;

        Ok((view, positions))
    }

    /// Reads an array of integers.
    pub fn positions(&self, key: &Bound<'_, PyAny>) -> PyResult<Tensor> {
        let array = match key.cast::<Self>() {
            Ok(array) => array.get().tensor()?,
            Err(_) => Device(self.device.clone())
                .array(key.py(), key, None)?
                .tensor()?,
        };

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

    /// Returns the view and address for the host to share the memory, if the device is the
    /// CPU. It may write only if `writes` is set.
    fn share(&self, py: Python<'_>, writes: bool) -> PyResult<(yo::Array, *mut u8, Vec<isize>)> {
        let tensor = self.tensor()?;
        let whole = run(py, || tensor.memory())?;
        let (array, offset, strides) = whole;

        if self.dtype.elem.bits() < 8 {
            return Err(PyBufferError::new_err(format!(
                "{} has no elements of whole bytes to share: use numpy()",
                self.dtype.name()
            )));
        }

        let first = if writes {
            py.detach(|| array.expose().map(|p| p.map(|p| p as usize)))
                .map_err(crate::dev::raise)?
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

        let first = first.wrapping_add(offset * self.dtype.elem.bits() as usize / 8);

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

/// Reads a shape or an order, given as several numbers or as one tuple or list.
fn numbers(args: &Bound<'_, PyTuple>) -> PyResult<Vec<isize>> {
    match args.get_item(0) {
        Ok(first) if args.len() == 1 && !first.is_instance_of::<PyInt>() => first.extract(),
        _ => args.extract(),
    }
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
        self.dtype
    }

    /// The device that holds the array.
    #[getter]
    fn device(&self) -> Device {
        Device(self.device.clone())
    }

    /// The number of elements.
    #[getter]
    fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// The size in bytes. Elements of less than a byte are packed.
    #[getter]
    fn nbytes(&self) -> usize {
        (self.size() * self.dtype.elem.bits() as usize).div_ceil(8)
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
            this.share(py, true)?;
            return numpy.call_method1("asarray", (slf,));
        }

        let name = match this.dtype.name() {
            "u1" => "bool",
            "u2" | "u4" => "uint8",
            "bf16" => "float32",
            "f16" => "float16",
            "f32" => "float32",
            "f64" => "float64",
            name if this.dtype.signed => &format!("int{}", &name[1..]),
            name => &format!("uint{}", &name[1..]),
        };

        let host = this.host(py)?;
        let Data::Bytes(mut bytes) = host.data else {
            unreachable!("memory has bytes");
        };
        if this.dtype.elem == Scalar::BF16 {
            let (half, _) = bytes.as_chunks();
            bytes = half.iter().flat_map(|&[a, b]| [0, 0, a, b]).collect();
        }

        let shape = PyTuple::new(py, &this.shape)?;
        let flat = numpy.call_method1("frombuffer", (PyByteArray::new(py, &bytes), name))?;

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
        match dtype {
            Some(dtype) => out.call_method1("astype", (dtype,)),
            None => Ok(out),
        }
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
        let py = slf.py();
        let this = slf.get();
        let writes = flags & ffi::PyBUF_WRITABLE != 0;
        let (array, first, strides) = this.share(py, writes)?;

        let size = this.dtype.elem.bits() as isize / 8;
        let dense = this.tensor()?.array().is_ok();
        let takes_gaps = flags & ffi::PyBUF_STRIDES == ffi::PyBUF_STRIDES
            && flags & ffi::PyBUF_C_CONTIGUOUS != ffi::PyBUF_C_CONTIGUOUS
            && flags & ffi::PyBUF_F_CONTIGUOUS != ffi::PyBUF_F_CONTIGUOUS;
        if !dense && !takes_gaps {
            return Err(PyBufferError::new_err(
                "the elements have gaps: take a copy()",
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
            (*view).format = if flags & ffi::PyBUF_FORMAT == ffi::PyBUF_FORMAT {
                format.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).ndim = export.shape.len() as c_int;
            (*view).shape = export.shape.as_mut_ptr();
            (*view).strides = export.strides.as_mut_ptr();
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
        let mut items = unpack(&bytes, self.dtype.elem.bits()).map(|v| self.dtype.number(v));

        nest(py, &self.shape, &mut items)
    }

    /// The only element as a number.
    fn item(&self, py: Python<'_>) -> PyResult<Num> {
        let tensor = self.tensor()?;

        ask(py, || tensor.item()).map(Num::from)
    }

    fn __bool__(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(yo::Num::from(self.item(py)?).real() != 0.0)
    }

    fn __float__(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(yo::Num::from(self.item(py)?).real())
    }

    fn __int__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.item(py)?.into_pyobject(py)?.call_method0("__int__")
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
    /// The elements in another type. Floats become integers with saturation.
    fn astype(&self, py: Python<'_>, dtype: DType) -> PyResult<Self> {
        self.make(py, |t| t.cast(dtype.core()))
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
        let num = Num::expect(value)?;
        self.dtype.bits(num).map_err(PyValueError::new_err)?;
        let tensor = self.tensor()?;

        run(py, || tensor.fill(yo::Num::from(num)))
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

        run(py, || match tensor.array() {
            Ok(array) => array.write(&bytes),
            Err(_) => {
                let new = Tensor::empty(tensor.device(), tensor.shape(), tensor.dtype())?;
                new.array()?.write(&bytes)?;
                tensor.assign(&new)
            }
        })
    }

    /// The same elements in another shape. One extent may be -1. The result shares the
    /// memory if the elements follow each other.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, py: Python<'_>, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let dims = numbers(shape)?;

        self.make(py, |t| t.reshape(&dims))
    }

    /// The elements along one axis.
    fn flatten(&self, py: Python<'_>) -> PyResult<Self> {
        self.make(py, |t| t.reshape(&[-1]))
    }

    /// The array with its axes in another order, or in the opposite one without any.
    #[pyo3(signature = (*axes))]
    fn transpose(&self, py: Python<'_>, axes: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let rank = self.shape.len();
        if axes.is_empty() {
            return self.make(py, |t| t.permute(&(0..rank).rev().collect::<Vec<_>>()));
        }

        let from_end = |k: isize| if k < 0 { k + rank as isize } else { k } as usize;
        let order: Vec<usize> = numbers(axes)?.into_iter().map(from_end).collect();

        self.make(py, |t| t.permute(&order))
    }

    /// The array with its axes in the opposite order.
    #[getter]
    #[pyo3(name = "T")]
    fn flipped(&self, py: Python<'_>) -> PyResult<Self> {
        self.transpose(py, &PyTuple::empty(py))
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
        let Some((axis, positions)) = positions else {
            return Ok(Self::new(view));
        };

        ask(py, || view.take(&positions, axis as isize)).map(Self::new)
    }

    /// Replaces a part, or the elements where a Boolean array is true.
    fn __setitem__(
        &self,
        py: Python<'_>,
        at: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let kind = value.get_type();
        let Some(value) = self.operand(py, value.extract()?)? else {
            return Err(PyTypeError::new_err(format!(
                "{kind} is no array and no number"
            )));
        };
        if let Operand::Num(n) = value {
            self.dtype.bits(n.into()).map_err(PyValueError::new_err)?;
        }

        if let Some(mask) = self.mask(at)? {
            let tensor = self.tensor()?;
            return ask(py, || tensor.assign(&mask.choose(value, &tensor)?));
        }

        let (view, positions) = self.find(at)?;
        if positions.is_some() {
            return Err(PyIndexError::new_err(
                "elements at the positions of an array cannot be replaced",
            ));
        }

        ask(py, || match value {
            Operand::Tensor(value) => view.assign(&value),
            Operand::Num(n) => view.fill(n),
        })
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
    /// Returns a key that is a Boolean array, with an axis of extent 1 for each one that it
    /// does not have.
    fn mask(&self, key: &Bound<'_, PyAny>) -> PyResult<Option<Tensor>> {
        if key.is_instance_of::<PyTuple>() || !is_list(key)? {
            return Ok(None);
        }

        let Some(Operand::Tensor(mask)) = self.operand(key.py(), key.extract()?)? else {
            return Ok(None);
        };
        if mask.dtype() != yo::DType::U1 {
            return Ok(None);
        }

        let rank = mask.shape().len();
        if self.shape.get(..rank) != Some(mask.shape()) {
            return Err(PyIndexError::new_err(format!(
                "a mask of shape {:?} is not for an array of shape {:?}",
                mask.shape(),
                self.shape
            )));
        }

        let mut dims: Vec<isize> = mask.shape().iter().map(|&d| d as isize).collect();
        dims.resize(self.shape.len(), 1);

        ask(key.py(), || mask.reshape(&dims)).map(Some)
    }
}
