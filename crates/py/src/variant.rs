//! Variants of kernels: how Python looks at them.

use std::sync::Arc;

use pyo3::{
    prelude::*,
    types::{PyDict, PyString},
};
use yo::Variant;
use yo_yl::ParamKind;

use crate::{dev::Device, dtype::DType};

/// A variant of a kernel, to look at.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Compiled {
    pub variant: Arc<Variant<Py<PyAny>>>,
    /// The names of the constants.
    pub names: Vec<Py<PyString>>,

    /// What the type parameters stand for, by name.
    #[pyo3(get)]
    pub types: Py<PyDict>,
}

#[pymethods]
impl Compiled {
    /// The kernel in Yolang, as it was traced.
    #[getter]
    fn yl(&self) -> String {
        self.variant.kernel.source().to_string()
    }

    /// The kernel in Yolang after optimization for the device.
    #[getter]
    fn opt(&self) -> String {
        self.variant.kernel.func().to_string()
    }

    /// The assembly, or what the device has in its place.
    #[getter]
    fn asm(&self, py: Python<'_>) -> String {
        py.detach(|| self.variant.kernel.text())
    }

    /// The size of the code in bytes.
    #[getter]
    fn size(&self) -> usize {
        self.variant.kernel.bytes()
    }

    /// The device.
    #[getter]
    fn device(&self) -> Device {
        Device(self.variant.key.device.clone())
    }

    /// The constants by name.
    #[getter]
    fn constants<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, v) in self.names.iter().zip(&self.variant.constants) {
            out.set_item(name, v)?;
        }

        Ok(out)
    }

    /// The types of the arrays in order.
    #[getter]
    fn dtypes(&self) -> Vec<DType> {
        (self.variant.key.dtypes.iter())
            .map(|&dtype| dtype.into())
            .collect()
    }

    /// Whether some arrays share memory that the kernel writes.
    #[getter]
    fn overlap(&self) -> bool {
        let params = &self.variant.kernel.source().params;

        (params.iter()).any(|p| matches!(p.kind, ParamKind::Ptr { noalias: false, .. }))
    }

    /// Whether all arrays start at a multiple of 64 bytes.
    #[getter]
    fn aligned(&self) -> bool {
        self.variant.key.aligned
    }

    /// Whether groups that are inside of all bounds run a version without checks.
    #[getter]
    fn versioned(&self) -> bool {
        self.variant.kernel.report().versioned
    }

    /// Whether elements of less than a byte are computed many at once, in words.
    #[getter]
    fn packed(&self) -> bool {
        self.variant.kernel.report().packed
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "<{} for {} with {}>",
            self.variant.kernel.source().name,
            self.variant.key.device.name(),
            self.constants(py)?
        ))
    }
}

/// What the cache of a kernel did.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Stats(pub yo::Stats);

#[pymethods]
impl Stats {
    /// Launches that found their variant.
    #[getter]
    fn hits(&self) -> u64 {
        self.0.hits
    }

    /// Variants that had to be compiled.
    #[getter]
    fn misses(&self) -> u64 {
        self.0.misses
    }

    /// Variants that exist.
    #[getter]
    fn variants(&self) -> usize {
        self.0.variants
    }

    /// The time spent on compilation.
    #[getter]
    fn seconds(&self) -> f64 {
        self.0.seconds
    }

    fn __repr__(&self) -> String {
        let yo::Stats {
            hits,
            misses,
            variants,
            seconds,
        } = self.0;

        format!("Stats(hits={hits}, misses={misses}, variants={variants}, seconds={seconds:.3})")
    }
}
