//! Memory in kernels: arrays, and memory of a group or thread.

use pyo3::{exceptions::PyTypeError, prelude::*};

use crate::{
    dtype::DType,
    trace::{self, operand},
    val::Value,
};

/// Memory that a kernel reads and writes, as in `y[i] = a[i]`.
///
/// Indices count elements. They are scalars, vectors or tiles, and so is what they
/// lead to. An index out of bounds is an error of the kernel that nothing detects,
/// unless `yl.load` and `yl.store` get `boundary=True`.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Pointer(pub yo_lang::Pointer);

#[pymethods]
impl Pointer {
    /// The type of the elements.
    #[getter]
    fn dtype(&self) -> DType {
        self.0.dtype.into()
    }

    /// The lanes of each element, or `None` if the elements are no vectors.
    #[getter]
    fn lanes(&self) -> Option<u32> {
        self.0.lanes
    }

    /// The number of elements or vectors, as an i32. The launch finds it from the array.
    #[getter]
    fn size(&self, py: Python<'_>) -> PyResult<Value> {
        trace::with(py, |t| Ok(Value(t.size(self.0)?)))
    }

    fn __getitem__(&self, py: Python<'_>, i: &Bound<'_, PyAny>) -> PyResult<Value> {
        trace::with(py, |t| Ok(Value(t.load(self.0, operand(t, i)?)?)))
    }

    fn __setitem__(
        &self,
        py: Python<'_>,
        i: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        trace::with(py, |t| {
            Ok(t.store(self.0, operand(t, i)?, operand(t, v)?)?)
        })
    }

    /// Iteration would never end, as Python cannot see the extent.
    fn __iter__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "memory cannot be iterated: load it with an index",
        ))
    }

    fn __repr__(&self) -> String {
        format!("<pointer to {}>", self.0.dtype)
    }
}
