//! Devices and arrays.

use std::{
    hash::BuildHasher,
    sync::{Mutex, PoisonError},
};

use pyo3::{
    create_exception,
    exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyByteArray, PyBytes, PyList, PySequence, PySlice, PyString, PyTuple},
};
use rustc_hash::FxBuildHasher;
use yo::{Kind, Level};
use yo_yl::Scalar;

use crate::dtype::{DType, Num};

create_exception!(
    yo,
    Error,
    PyRuntimeError,
    "A device cannot do something, or a launch breaks a rule of its kernel."
);

/// Turns an error of a device into one of Python.
pub fn raise(e: yo::Error) -> PyErr {
    Error::new_err(e.0)
}

/// The extents of an array: one number or several.
pub struct Dims(Vec<usize>);

impl<'py> FromPyObject<'_, 'py> for Dims {
    type Error = PyErr;

    fn extract(v: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let one = v.extract().map(|n| vec![n]);

        one.or_else(|_| v.extract()).map(Self).map_err(|_| {
            PyValueError::new_err(format!("a shape is a count or several, not {}", *v))
        })
    }
}

/// Opens a device.
///
/// The names are "ref", an interpreter to test and debug kernels, "cpu", and
/// "vulkan:0" and so on. The same name and level always give the same device.
///
/// The level says how much work goes into fast code: "balanced" has everything that
/// pays for most kernels, and LLVM runs O2. With "max" LLVM runs O3, which compiles for
/// longer and makes only some kernels faster; a GPU knows no difference. "none" leaves
/// out the optimizer of Yo, which helps to find out whether it breaks a kernel.
#[pyfunction]
#[pyo3(signature = (name="ref", *, level="balanced"))]
pub fn device(py: Python<'_>, name: &str, level: &str) -> PyResult<Device> {
    let level = match level {
        "none" => Level::None,
        "balanced" => Level::Balanced,
        "max" => Level::Max,

        _ => {
            return Err(PyValueError::new_err(format!(
                "no level \"{level}\": there are \"none\", \"balanced\" and \"max\""
            )));
        }
    };

    let device = py.detach(|| yo::open(name, level)).map_err(raise)?;

    Ok(Device(device))
}

/// A device that holds arrays and runs kernels. `yo.device` opens one.
///
/// It stays open as long as it, one of its arrays or a kernel for it exists.
#[pyclass(frozen, module = "yo")]
pub struct Device(pub yo::Device);

impl Device {
    /// Returns a new array with undefined contents.
    fn reserve(&self, py: Python<'_>, dtype: DType, shape: Vec<usize>) -> PyResult<Array> {
        let len = (shape.iter())
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| PyValueError::new_err(format!("the shape {shape:?} is too large")))?;
        let data = py.detach(|| self.0.array(dtype.elem, len)).map_err(raise)?;

        Ok(Array {
            data: Mutex::new(Some(data)),
            device: self.0.clone(),
            dtype,
            shape,
        })
    }

    fn filled(&self, py: Python<'_>, dtype: DType, shape: Dims, value: Num) -> PyResult<Array> {
        let bits = dtype.bits(value).map_err(PyValueError::new_err)?;
        let out = self.reserve(py, dtype, shape.0)?;
        let data = out.data()?;
        py.detach(|| data.fill(bits)).map_err(raise)?;

        Ok(out)
    }
}

#[pymethods]
impl Device {
    /// The name that opens the device.
    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    /// What the device is called by its maker.
    #[getter]
    fn description(&self) -> &str {
        &self.0.caps().name
    }

    /// "cpu" or "gpu".
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.caps().kind {
            Kind::Cpu => "cpu",
            Kind::Gpu => "gpu",
        }
    }

    /// The most threads of a group that yl.group can ask for.
    #[getter]
    fn max_threads(&self) -> u32 {
        self.0.caps().max_threads
    }

    /// Copies numbers to a new array.
    ///
    /// `data` is an array of NumPy or anything else with the buffer protocol, or
    /// numbers in nested lists. Without `dtype`, the array has the type of the data,
    /// and lists have f32, i32 or u1. A number that the type cannot hold is an error;
    /// floats are rounded.
    #[pyo3(signature = (data, dtype=None))]
    fn array(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        dtype: Option<DType>,
    ) -> PyResult<Array> {
        let host = Host::read(data)?;
        let dtype = dtype.unwrap_or(host.dtype);
        let bytes = host.convert(py, dtype)?;

        let out = self.reserve(py, dtype, host.shape)?;
        let to = out.data()?;
        py.detach(|| to.write(&bytes)).map_err(raise)?;

        Ok(out)
    }

    /// A new array with undefined contents.
    #[pyo3(signature = (shape, dtype=DType::F32))]
    fn empty(&self, py: Python<'_>, shape: Dims, dtype: DType) -> PyResult<Array> {
        self.reserve(py, dtype, shape.0)
    }

    /// A new array of zeros.
    #[pyo3(signature = (shape, dtype=DType::F32))]
    fn zeros(&self, py: Python<'_>, shape: Dims, dtype: DType) -> PyResult<Array> {
        self.filled(py, dtype, shape, Num::Int(0))
    }

    /// A new array of ones.
    #[pyo3(signature = (shape, dtype=DType::F32))]
    fn ones(&self, py: Python<'_>, shape: Dims, dtype: DType) -> PyResult<Array> {
        self.filled(py, dtype, shape, Num::Int(1))
    }

    /// A new array with the same number everywhere.
    #[pyo3(signature = (shape, value, dtype=None))]
    fn full(
        &self,
        py: Python<'_>,
        shape: Dims,
        value: &Bound<'_, PyAny>,
        dtype: Option<DType>,
    ) -> PyResult<Array> {
        let value = Num::expect(value)?;

        self.filled(py, dtype.unwrap_or(value.dtype()), shape, value)
    }

    /// Waits for all launches.
    fn sync(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.0.sync()).map_err(raise)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        (other.cast::<Self>()).is_ok_and(|other| self.0.is(&other.get().0))
    }

    fn __hash__(&self) -> u64 {
        FxBuildHasher.hash_one(self.0.name())
    }

    fn __repr__(&self) -> String {
        let rest = match self.0.level() {
            Level::Balanced => "",
            Level::None => ", level=\"none\"",
            Level::Max => ", level=\"max\"",
        };

        format!("yo.device(\"{}\"{rest})", self.0.name())
    }
}

/// An array on a device.
///
/// The elements follow each other in row-major order. Slices along the first axis
/// and other shapes share the memory, which goes back to the device with the last
/// of them. Kernels get it as a pointer to the first element.
#[pyclass(frozen, weakref, module = "yo")]
pub struct Array {
    /// Nothing after `free`.
    data: Mutex<Option<yo::Array>>,
    pub device: yo::Device,
    pub dtype: DType,
    shape: Vec<usize>,
}

impl Array {
    /// Returns the memory, which lives at least as long as the result.
    pub fn data(&self) -> PyResult<yo::Array> {
        let data = self.data.lock().unwrap_or_else(PoisonError::into_inner);

        data.clone()
            .ok_or_else(|| PyValueError::new_err("the array was freed"))
    }

    fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Returns an array that shares the memory.
    fn view(&self, data: yo::Array, shape: Vec<usize>) -> Self {
        Self {
            data: Mutex::new(Some(data)),
            device: self.device.clone(),
            dtype: self.dtype,
            shape,
        }
    }

    /// Returns the contents after all launches, in the layout of the device.
    fn bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyByteArray>> {
        let data = self.data()?;

        // Nobody else knows the new bytes yet, so other threads can run meanwhile.
        PyByteArray::new_with(py, data.bytes(), |out| {
            py.detach(|| data.read(out)).map_err(raise)
        })
    }
}

#[pymethods]
impl Array {
    /// The extents.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.shape)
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
        self.len()
    }

    /// The size in bytes. Elements of less than a byte are packed.
    #[getter]
    fn nbytes(&self) -> usize {
        (self.len() * self.dtype.elem.bits() as usize).div_ceil(8)
    }

    /// Gives every element the same number.
    fn fill(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let bits = self.dtype.bits(Num::expect(value)?);
        let bits = bits.map_err(PyValueError::new_err)?;
        let data = self.data()?;

        py.detach(|| data.fill(bits)).map_err(raise)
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
        let to = self.data()?;

        py.detach(|| to.write(&bytes)).map_err(raise)
    }

    /// Copies the contents to an array of NumPy, after all launches so far.
    ///
    /// NumPy has no bf16, u2 and u4, which become float32 and uint8. u1 becomes bool.
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let numpy = py.import("numpy")?;
        let mut bytes = self.bytes(py)?;

        let name = match self.dtype.name() {
            "u1" => "bool",
            "u2" | "u4" => "uint8",
            "bf16" => "float32",
            "f16" => "float16",
            "f32" => "float32",
            "f64" => "float64",
            name if self.dtype.signed => &format!("int{}", &name[1..]),
            name => &format!("uint{}", &name[1..]),
        };

        let bits = self.dtype.elem.bits();
        if bits < 8 {
            let packed = bytes.to_vec();
            let wide: Vec<u8> = (unpack(&packed, bits).take(self.len()))
                .map(|v| v as u8)
                .collect();
            bytes = PyByteArray::new(py, &wide);
        } else if self.dtype.elem == Scalar::BF16 {
            let half = bytes.to_vec();
            let (half, _) = half.as_chunks();
            let wide: Vec<u8> = half.iter().flat_map(|&[a, b]| [0, 0, a, b]).collect();
            bytes = PyByteArray::new(py, &wide);
        }

        let shape = PyTuple::new(py, &self.shape)?;
        let flat = numpy.call_method1("frombuffer", (bytes, name))?;

        flat.call_method1("reshape", (shape,))
    }

    /// Lets `numpy.asarray` and the like read the array.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "NumPy cannot use the memory of a device without a copy",
            ));
        }

        let out = self.numpy(py)?;
        match dtype {
            Some(dtype) => out.call_method1("astype", (dtype,)),
            None => Ok(out),
        }
    }

    /// Copies the contents to nested lists, after all launches so far.
    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let bytes = self.bytes(py)?.to_vec();
        let mut items = unpack(&bytes, self.dtype.elem.bits()).map(|v| self.dtype.number(v));

        nest(py, &self.shape, &mut items)
    }

    /// The same elements in another shape. One extent may be -1.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let dims: Vec<i64> = match shape.get_item(0) {
            Ok(first) if shape.len() == 1 && !first.is_instance_of::<pyo3::types::PyInt>() => {
                first.extract()?
            }
            _ => shape.extract()?,
        };

        let len = self.len();
        let known = (dims.iter().filter(|&&d| d != -1))
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?));
        let open = dims.iter().filter(|&&d| d == -1).count();

        let rest = match (known, open) {
            (Some(n), 0) if n == len => 1,
            (Some(n), 1) if n > 0 && len.is_multiple_of(n) => len / n,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "{len} elements do not have the shape {dims:?}"
                )));
            }
        };
        let dims = (dims.into_iter())
            .map(|d| if d == -1 { rest } else { d as usize })
            .collect();

        Ok(self.view(self.data()?, dims))
    }

    /// A part along the first axis, which shares the memory.
    fn __getitem__(&self, at: &Bound<'_, PyAny>) -> PyResult<Self> {
        let Some((&extent, rest)) = self.shape.split_first() else {
            return Err(PyIndexError::new_err("the array has no axis to index"));
        };

        let (start, count, shape) = if let Ok(slice) = at.cast::<PySlice>() {
            let s = slice.indices(extent as isize)?;
            if s.step != 1 {
                return Err(PyValueError::new_err(
                    "the elements of a slice have to be neighbors",
                ));
            }

            let mut shape = self.shape.clone();
            shape[0] = s.slicelength;
            (s.start as usize, s.slicelength, shape)
        } else {
            let k: isize = at.extract().map_err(|_| {
                PyTypeError::new_err("an array takes an integer or a slice, along the first axis")
            })?;
            let k = if k < 0 { k + extent as isize } else { k };
            if k < 0 || k >= extent as isize {
                return Err(PyIndexError::new_err(format!(
                    "{at} is not within {extent} elements"
                )));
            }

            (k as usize, 1, rest.to_vec())
        };

        let row: usize = rest.iter().product();
        let data = self.data()?.slice(start * row, count * row);

        Ok(self.view(data.map_err(|e| PyValueError::new_err(e.0))?, shape))
    }

    fn __len__(&self) -> PyResult<usize> {
        let first = self.shape.first();

        first
            .copied()
            .ok_or_else(|| PyTypeError::new_err("the array has no axis"))
    }

    /// Gives the memory back without waiting for Python to drop the array.
    ///
    /// Slices of it and running kernels keep the memory until they are done.
    fn free(&self) {
        self.data
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
    }

    fn __repr__(&self) -> String {
        format!(
            "<yo.Array {:?} of {} on {}>",
            self.shape,
            self.dtype.name(),
            self.device.name()
        )
    }
}

/// Numbers that came from Python.
struct Host {
    shape: Vec<usize>,
    dtype: DType,
    data: Data,
}

enum Data {
    /// Elements as `dtype` has them, but Booleans take a byte each.
    Bytes(Vec<u8>),
    Numbers(Vec<Num>),
}

impl Host {
    fn read(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let view = data.py().import("builtins")?.getattr("memoryview")?;
        if let Ok(view) = view.call1((data,)) {
            return Self::buffer(&view);
        }

        let mut shape = Vec::new();
        let mut numbers = Vec::new();
        flatten(data, 0, &mut shape, &mut numbers)?;

        // The first type that has the others: Booleans, then integers, then floats.
        let rank = |n: &Num| match n {
            Num::Bool(_) => 0,
            Num::Int(_) => 1,
            Num::Real(_) => 2,
        };
        let widest = numbers.iter().max_by_key(|n| rank(n));

        Ok(Self {
            shape,
            dtype: widest.map_or(DType::F32, |n| n.dtype()),
            data: Data::Numbers(numbers),
        })
    }

    /// Reads an object with the buffer protocol.
    fn buffer(view: &Bound<'_, PyAny>) -> PyResult<Self> {
        let format: String = view.getattr("format")?.extract()?;
        let size: u32 = view.getattr("itemsize")?.extract()?;
        let kind = format.trim_start_matches(['@', '=', '<']);

        let dtype = match (kind, size) {
            ("?", 1) => Some(DType::U1),
            ("e", _) => DType::named("f16"),
            ("f", _) => DType::named("f32"),
            ("d", _) => DType::named("f64"),
            ("b" | "h" | "i" | "l" | "q", _) => DType::named(&format!("i{}", 8 * size)),
            ("B" | "H" | "I" | "L" | "Q", _) => DType::named(&format!("u{}", 8 * size)),
            _ => None,
        };
        let dtype = dtype.ok_or_else(|| {
            PyTypeError::new_err(format!(
                "there is no type for elements of the format {format:?}"
            ))
        })?;
        let bytes = view.call_method0("tobytes")?;

        Ok(Self {
            shape: view.getattr("shape")?.extract()?,
            dtype,
            data: Data::Bytes(bytes.cast::<PyBytes>()?.as_bytes().to_vec()),
        })
    }

    /// Returns the elements in the layout of a device.
    fn convert(&self, py: Python<'_>, to: DType) -> PyResult<Vec<u8>> {
        let bits = to.elem.bits();
        let from = self.dtype;

        let out: Result<Vec<u8>, String> = py.detach(|| match &self.data {
            Data::Bytes(bytes) if from == to && bits >= 8 => Ok(bytes.clone()),

            Data::Bytes(bytes) => pack(
                unpack(bytes, from.elem.bits().max(8)).map(|v| to.bits(from.number(v))),
                bits,
            ),

            Data::Numbers(numbers) => pack(numbers.iter().map(|&n| to.bits(n)), bits),
        });

        out.map_err(PyValueError::new_err)
    }
}

/// Adds the numbers of nested lists to `out`, and their extents to `shape`.
fn flatten(
    data: &Bound<'_, PyAny>,
    depth: usize,
    shape: &mut Vec<usize>,
    out: &mut Vec<Num>,
) -> PyResult<()> {
    let uneven = || PyValueError::new_err("the nested lists have different lengths");

    if let Some(num) = Num::read(data)? {
        // A number where another list has more lists.
        if depth < shape.len() {
            return Err(uneven());
        }

        out.push(num);
        return Ok(());
    }

    let list = (data.cast::<PySequence>().ok()).filter(|d| !d.is_instance_of::<PyString>());
    let Some(list) = list else {
        return Err(PyTypeError::new_err(format!(
            "{} holds no numbers",
            data.get_type()
        )));
    };

    let len = list.len()?;
    match shape.get(depth) {
        None if out.is_empty() => shape.push(len),
        Some(&n) if n == len => {}
        _ => return Err(uneven()),
    }

    for item in list.try_iter()? {
        flatten(&item?, depth + 1, shape, out)?;
    }

    Ok(())
}

/// Returns nested lists of the next numbers.
fn nest<'py>(
    py: Python<'py>,
    shape: &[usize],
    items: &mut dyn Iterator<Item = Num>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some((&n, rest)) = shape.split_first() else {
        let num = items.next().expect("the shape has as many elements");
        return num.into_pyobject(py);
    };

    let list = PyList::empty(py);
    for _ in 0..n {
        list.append(nest(py, rest, items)?)?;
    }

    Ok(list.into_any())
}

/// Writes elements of 1 to 64 bits one after another, from the least bit on.
fn pack(items: impl Iterator<Item = Result<u64, String>>, bits: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(items.size_hint().0 * bits as usize / 8 + 1);

    if bits >= 8 {
        for v in items {
            out.extend_from_slice(&v?.to_le_bytes()[..bits as usize / 8]);
        }

        return Ok(out);
    }

    let mut used = 8;
    for v in items {
        if used == 8 {
            out.push(0);
            used = 0;
        }

        *out.last_mut().expect("just added") |= (v? as u8) << used;
        used += bits;
    }

    Ok(out)
}

/// Returns elements that [`pack`] wrote. The rest of the last byte gives more.
fn unpack(bytes: &[u8], bits: u32) -> impl Iterator<Item = u64> + '_ {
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
