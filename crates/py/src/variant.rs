//! Variants of kernels: what they are compiled for, and how Python looks at them.

use std::sync::Arc;

use pyo3::{
    prelude::*,
    types::{PyDict, PyString},
};
use yo_yl::ParamKind;

use crate::{dev::Device, dtype::DType, generic::Pick};

/// What a variant is compiled for, apart from the device and constants.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Key {
    /// The types of the arrays.
    pub dtypes: Vec<DType>,
    /// What the type parameters stand for.
    pub types: Vec<Pick>,
    /// Pairs of arrays that overlap, as [`yo::overlaps`] gives them.
    pub overlap: u64,
    /// All arrays are aligned to [`ALIGN`](crate::param::ALIGN).
    pub aligned: bool,
}

/// A compiled kernel for one key.
pub struct Variant {
    pub key: Key,
    pub constants: Vec<Py<PyAny>>,
    pub device: yo::Device,
    pub kernel: Arc<yo::Kernel>,

    /// The greatest number of indices that a group owns along each axis.
    pub spans: [u32; 3],

    /// The arrays whose extents follow the arguments, by their position among them.
    pub extents: Vec<usize>,
}

/// A variant of a kernel, to look at.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Compiled {
    pub variant: Arc<Variant>,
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
        Device(self.variant.device.clone())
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
        self.variant.key.dtypes.clone()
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
            self.variant.device.name(),
            self.constants(py)?
        ))
    }
}

/// What the cache of a kernel did.
#[pyclass(frozen, get_all, module = "yothon.lang")]
pub struct Stats {
    /// Launches that found their variant.
    pub hits: u64,
    /// Variants that had to be compiled.
    pub misses: u64,
    /// Variants that exist.
    pub variants: usize,
    /// The time spent on compilation.
    pub seconds: f64,
}

#[pymethods]
impl Stats {
    fn __repr__(&self) -> String {
        format!(
            "Stats(hits={}, misses={}, variants={}, seconds={:.3})",
            self.hits, self.misses, self.variants, self.seconds
        )
    }
}
