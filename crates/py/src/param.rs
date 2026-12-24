//! What annotations say about the parameters of a kernel.

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};

use crate::dtype::DType;

/// The alignment that a variant may rely on if all arrays have it.
pub const ALIGN: u64 = 64;

/// What the annotation of a parameter says. `yl.ptr`, `yl.scalar` and `yl.const` make
/// one.
#[pyclass(frozen, module = "yothon.lang", from_py_object)]
#[derive(Clone, Debug)]
pub enum Contract {
    /// An array, with the types that it may have, or none for all.
    Ptr {
        dtypes: Vec<DType>,
        noalias: bool,
        align: u32,
    },
    /// A number that each launch gives.
    Scalar {
        dtype: DType,
        range: Option<(i64, i64)>,
    },
    /// An object that is known while the kernel is compiled.
    Const {},
}

#[pymethods]
impl Contract {
    fn __repr__(&self) -> String {
        match self {
            Self::Ptr { dtypes, .. } => {
                let names: Vec<_> = dtypes.iter().map(|d| format!("yl.{}", d.name())).collect();
                format!("yl.ptr({})", names.join(", "))
            }
            Self::Scalar { dtype, .. } => format!("yl.scalar(yl.{})", dtype.name()),
            Self::Const {} => "yl.const".into(),
        }
    }
}

/// The parameter is an array on the device.
///
/// It accepts arrays of the given types, or of every type without any. The kernel is
/// compiled for each. `noalias=True` states that the kernel writes no memory that
/// this and another parameter share, and `align=64` that the first element is
/// aligned to so many bytes. Launches check both.
#[pyfunction]
#[pyo3(signature = (*dtypes, noalias=false, align=1))]
pub fn ptr(dtypes: Vec<DType>, noalias: bool, align: u32) -> PyResult<Contract> {
    if !align.is_power_of_two() || u64::from(align) > ALIGN {
        return Err(PyValueError::new_err(format!(
            "arrays are aligned to 1, 2, 4, ... or {ALIGN} bytes, not {align}"
        )));
    }

    Ok(Contract::Ptr {
        dtypes,
        noalias,
        align,
    })
}

/// The parameter is a number that each launch gives, as with the type alone.
///
/// Launches check that an integer is not below `min` and not above `max`, on which
/// the compiler relies.
#[pyfunction]
#[pyo3(signature = (dtype, min=None, max=None))]
pub fn scalar(dtype: DType, min: Option<i64>, max: Option<i64>) -> PyResult<Contract> {
    let range = if min.is_none() && max.is_none() {
        None
    } else {
        if dtype.is_float() {
            return Err(PyTypeError::new_err("only integers have min and max"));
        }

        // The compiler knows ranges with a sign only.
        let (least, greatest) = dtype.limits();
        let most = (1i128 << (dtype.elem.bits() - 1)) - 1;
        let low = min.map_or(least, i128::from);
        let high = max.map_or(greatest, i128::from);

        if low > high || low < least || high > most {
            return Err(PyValueError::new_err(format!(
                "{low} to {high} is no range of {}: give min and max from {least} to {most}",
                dtype.name()
            )));
        }

        Some((low as i64, high as i64))
    };

    Ok(Contract::Scalar { dtype, range })
}
