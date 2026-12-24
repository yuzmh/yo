//! Devices, and new arrays on them.

use std::{
    hash::{BuildHasher, RandomState},
    path::PathBuf,
};

use pyo3::{
    create_exception,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
};
use rustc_hash::FxBuildHasher;
use yo::{Kind, Level, Tensor};

use crate::{
    array::Array,
    dtype::{DType, Num},
    host::Host,
};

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
pub struct Dims(pub Vec<usize>);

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
    fn filled(&self, py: Python<'_>, dtype: DType, shape: Dims, value: Num) -> PyResult<Array> {
        dtype.bits(value).map_err(PyValueError::new_err)?;
        check(&shape.0)?;
        let out = run(py, || {
            Tensor::full(&self.0, &shape.0, yo::Num::from(value), dtype.core())
        })?;

        Ok(Array::new(out))
    }
}

/// Calls code that may take long, while other threads of Python run.
pub fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> yo::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(raise)
}

/// Like [`run`], for code that checks what the user gave.
pub fn ask<T: Send>(py: Python<'_>, f: impl FnOnce() -> yo::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| PyValueError::new_err(e.0))
}

/// Fails if a shape has too many elements to be counted.
fn check(shape: &[usize]) -> PyResult<()> {
    let count = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));

    count
        .map(drop)
        .ok_or_else(|| PyValueError::new_err(format!("the shape {shape:?} is too large")))
}

impl Device {
    fn line(
        &self,
        py: Python<'_>,
        start: Num,
        step: Num,
        count: usize,
        dtype: Option<DType>,
    ) -> PyResult<Array> {
        ask(py, || {
            let out = Tensor::range(&self.0, start, step, count)?;
            match dtype {
                Some(dtype) => out.cast(dtype.core()),
                None => Ok(out),
            }
        })
        .map(Array::new)
    }
}

/// Fails for types without fractions.
fn float(dtype: DType) -> PyResult<()> {
    if dtype.is_float() {
        return Ok(());
    }

    Err(PyTypeError::new_err(format!(
        "{} holds no fractions",
        dtype.name()
    )))
}

/// Returns a seed, which is a new one each time unless the user gave it.
fn seed(given: Option<u64>) -> u64 {
    given.unwrap_or_else(|| RandomState::new().hash_one(0))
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
    pub fn array(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        dtype: Option<DType>,
    ) -> PyResult<Array> {
        let host = Host::read(data)?;
        let dtype = dtype.unwrap_or(host.dtype);
        let bytes = host.convert(py, dtype)?;

        let shape = host.shape;
        let out = run(py, || {
            let out = Tensor::empty(&self.0, &shape, dtype.core())?;
            if !out.is_empty() {
                out.array()?.write(&bytes)?;
            }

            Ok(out)
        })?;

        Ok(Array::new(out))
    }

    /// A new array with undefined contents.
    #[pyo3(signature = (shape, dtype=DType::F32))]
    fn empty(&self, py: Python<'_>, shape: Dims, dtype: DType) -> PyResult<Array> {
        check(&shape.0)?;

        run(py, || Tensor::empty(&self.0, &shape.0, dtype.core())).map(Array::new)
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

    /// The numbers from `start` on in steps of `step`, before `stop`. With one number, it
    /// is `stop`. They are i32 or i64, or f32 if one of them is a float.
    #[pyo3(signature = (start, stop=None, step=None, dtype=None))]
    fn arange(
        &self,
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        stop: Option<&Bound<'_, PyAny>>,
        step: Option<&Bound<'_, PyAny>>,
        dtype: Option<DType>,
    ) -> PyResult<Array> {
        let mut first = Num::expect(start)?;
        let last = match stop {
            Some(stop) => Num::expect(stop)?,
            None => std::mem::replace(&mut first, Num::Int(0)),
        };
        let step = step.map_or(Ok(Num::Int(1)), Num::expect)?;

        let [a, b, by] = [first, last, step].map(|n| yo::Num::from(n).real());
        if by == 0.0 || !(b - a).is_finite() {
            return Err(PyValueError::new_err(
                "the step is not zero, and the ends are finite",
            ));
        }

        let count = match (first, last, step) {
            (Num::Int(a), Num::Int(b), Num::Int(by)) => {
                (b - a + by - by.signum()).div_euclid(by).max(0) as usize
            }
            _ => ((b - a) / by).ceil().max(0.0) as usize,
        };

        self.line(py, first, step, count, dtype)
    }

    /// `count` numbers from `start` to `stop`, with the same distance.
    #[pyo3(signature = (start, stop, count=50, dtype=DType::F32))]
    fn linspace(
        &self,
        py: Python<'_>,
        start: f64,
        stop: f64,
        count: usize,
        dtype: DType,
    ) -> PyResult<Array> {
        let step = (stop - start) / (count.max(2) - 1) as f64;

        self.line(py, Num::Real(start), Num::Real(step), count, Some(dtype))
    }

    /// A matrix with ones where the column is the row plus `k`.
    #[pyo3(signature = (rows, columns=None, k=0, dtype=DType::F32))]
    fn eye(
        &self,
        py: Python<'_>,
        rows: usize,
        columns: Option<usize>,
        k: i64,
        dtype: DType,
    ) -> PyResult<Array> {
        let columns = columns.unwrap_or(rows);

        ask(py, || Tensor::eye(&self.0, rows, columns, k, dtype.core())).map(Array::new)
    }

    /// Random floats from `low` to `high`. One seed gives the same numbers on every device,
    /// and none gives others each time.
    #[pyo3(signature = (shape, low=0.0, high=1.0, *, seed=None, dtype=DType::F32))]
    fn uniform(
        &self,
        py: Python<'_>,
        shape: Dims,
        low: f64,
        high: f64,
        seed: Option<u64>,
        dtype: DType,
    ) -> PyResult<Array> {
        float(dtype)?;
        let seed = self::seed(seed);

        ask(py, || {
            let out = Tensor::uniform(&self.0, &shape.0, seed, dtype.core())?;
            out.mul(high - low)?.add(low)
        })
        .map(Array::new)
    }

    /// Random floats with the normal distribution. See `uniform` for the seed.
    #[pyo3(signature = (shape, mean=0.0, std=1.0, *, seed=None, dtype=DType::F32))]
    fn normal(
        &self,
        py: Python<'_>,
        shape: Dims,
        mean: f64,
        std: f64,
        seed: Option<u64>,
        dtype: DType,
    ) -> PyResult<Array> {
        float(dtype)?;
        let seed = self::seed(seed);

        ask(py, || {
            let out = Tensor::normal(&self.0, &shape.0, seed)?.cast(dtype.core())?;
            out.mul(std)?.add(mean)
        })
        .map(Array::new)
    }

    /// Random integers from `low` to `high`, without `high`. See `uniform` for the seed.
    #[pyo3(signature = (shape, low, high, *, seed=None, dtype=DType::I32))]
    fn integers(
        &self,
        py: Python<'_>,
        shape: Dims,
        low: i64,
        high: i64,
        seed: Option<u64>,
        dtype: DType,
    ) -> PyResult<Array> {
        let seed = self::seed(seed);

        ask(py, || {
            Tensor::integers(&self.0, &shape.0, [low, high], seed, dtype.core())
        })
        .map(Array::new)
    }

    /// Reads an array from a file of NumPy, `.npy`. `Array.save` writes one.
    fn load(&self, py: Python<'_>, path: PathBuf) -> PyResult<Array> {
        run(py, || Tensor::load(&self.0, &path)).map(Array::new)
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
