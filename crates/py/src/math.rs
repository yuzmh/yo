//! Operators and functions of arrays.
//!
//! The code that `pymethods` makes for operators of a macro calls its unsafe functions
//! without a block, which only this file can permit.
#![allow(unsafe_op_in_unsafe_fn)]

use pyo3::{prelude::*, pyclass::CompareOp};
use yo::{Fun, Operand, Tensor};

use crate::{
    array::{Array, Other, Out},
    dev::ask,
    val::{Axes, check_modulo},
};

/// Defines methods that apply a function to each element.
macro_rules! elements {
    ($($(#[$doc:meta])* $name:ident $fun:ident;)*) => {
        #[pymethods]
        impl Array {
            $($(#[$doc])* fn $name(&self, py: Python<'_>) -> PyResult<Self> {
                self.alone(py, Fun::$fun)
            })*
        }
    };
}

/// Defines operators in both orders and in place.
macro_rules! operators {
    ($($name:ident $swapped:ident $own:ident $fun:ident;)*) => {
        #[pymethods]
        impl Array {
            $(fn $name(&self, py: Python<'_>, other: Other<'_>) -> Out {
                self.with(py, Fun::$fun, other, false)
            }

            fn $swapped(&self, py: Python<'_>, other: Other<'_>) -> Out {
                self.with(py, Fun::$fun, other, true)
            }

            fn $own(&self, py: Python<'_>, other: Bound<'_, PyAny>) -> PyResult<()> {
                self.update(py, Fun::$fun, other)
            })*
        }
    };
}

elements! {
    /// The square root of each element.
    sqrt Sqrt;
    /// The natural exponential of each element.
    exp Exp;
    /// Two to the power of each element.
    exp2 Exp2;
    /// The natural logarithm of each element.
    log Log;
    /// The binary logarithm of each element.
    log2 Log2;
    /// The sine of each element.
    sin Sin;
    /// The cosine of each element.
    cos Cos;
    /// The hyperbolic tangent of each element.
    tanh Tanh;
    /// Rounds each element down.
    floor Floor;
    /// Rounds each element up.
    ceil Ceil;
    /// Rounds each element to the nearest integer, and halves to the even one.
    round Round;
    /// Rounds each element toward zero.
    trunc Trunc;
    /// The magnitude of each element.
    __abs__ Abs;
    __neg__ Neg;
    __invert__ Not;
}

operators! {
    __add__ __radd__ __iadd__ Add;
    __sub__ __rsub__ __isub__ Sub;
    __mul__ __rmul__ __imul__ Mul;
    __truediv__ __rtruediv__ __itruediv__ Div;
    __floordiv__ __rfloordiv__ __ifloordiv__ FloorDiv;
    __mod__ __rmod__ __imod__ Mod;
    __and__ __rand__ __iand__ And;
    __or__ __ror__ __ior__ Or;
    __xor__ __rxor__ __ixor__ Xor;
    __lshift__ __rlshift__ __ilshift__ Shl;
    __rshift__ __rrshift__ __irshift__ Shr;
}

/// Combinations of elements. `axis` is one axis or several, and all without it.
#[pymethods]
impl Array {
    /// The sums. Integers of less than 32 bits are added as i32 or u32.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn sum(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis, keepdims, Tensor::sum)
    }

    /// The products, in the types of `sum`.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn prod(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis, keepdims, Tensor::prod)
    }

    /// The least elements. A NaN counts only if there is nothing else.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn min(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis, keepdims, Tensor::min)
    }

    /// The greatest elements. A NaN counts only if there is nothing else.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn max(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis, keepdims, Tensor::max)
    }

    /// Whether any element is not zero.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn any(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis, keepdims, Tensor::any)
    }

    /// Whether no element is zero.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn all(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis, keepdims, Tensor::all)
    }

    /// The averages, as f32 for integers.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn mean(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis, keepdims, Tensor::mean)
    }

    /// The average squares of the distances to the average. The sums are divided by the
    /// number of elements minus `ddof`.
    #[pyo3(signature = (axis=None, keepdims=false, ddof=0))]
    fn var(
        &self,
        py: Python<'_>,
        axis: Option<Axes>,
        keepdims: bool,
        ddof: usize,
    ) -> PyResult<Self> {
        self.fold(py, axis, keepdims, |t, axes| t.var(axes, ddof))
    }

    /// The square roots of `var`.
    #[pyo3(signature = (axis=None, keepdims=false, ddof=0))]
    fn std(
        &self,
        py: Python<'_>,
        axis: Option<Axes>,
        keepdims: bool,
        ddof: usize,
    ) -> PyResult<Self> {
        self.fold(py, axis, keepdims, |t, axes| t.std(axes, ddof))
    }

    /// The position of the first least element along an axis, or in row-major order.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn argmin(&self, py: Python<'_>, axis: Option<i64>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis.map(Axes::One), keepdims, Tensor::argmin)
    }

    /// The position of the first greatest element along an axis, or in row-major order.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn argmax(&self, py: Python<'_>, axis: Option<i64>, keepdims: bool) -> PyResult<Self> {
        self.fold(py, axis.map(Axes::One), keepdims, Tensor::argmax)
    }

    /// The running sums along an axis, or over all elements in row-major order.
    #[pyo3(signature = (axis=None))]
    fn cumsum(&self, py: Python<'_>, axis: Option<isize>) -> PyResult<Self> {
        self.make(py, |t| t.cumsum(axis))
    }

    /// The running products along an axis, or over all elements in row-major order.
    #[pyo3(signature = (axis=None))]
    fn cumprod(&self, py: Python<'_>, axis: Option<isize>) -> PyResult<Self> {
        self.make(py, |t| t.cumprod(axis))
    }
}

/// Functions of two arrays.
#[pymethods]
impl Array {
    /// The elements of `a` where this array is true or not zero, else those of `b`.
    #[pyo3(name = "where")]
    fn choose(&self, py: Python<'_>, a: Bound<'_, PyAny>, b: Bound<'_, PyAny>) -> PyResult<Self> {
        let args = [
            self.tensor()?.into(),
            self.expect(py, &a)?,
            self.expect(py, &b)?,
        ];

        ask(py, || Tensor::map(Fun::Where, &args)).map(Array::new)
    }

    /// The parts along an axis at the positions that `indices` has. Negative ones count
    /// from the end, and those outside of the axis give zeros.
    #[pyo3(signature = (indices, axis=0))]
    fn take(&self, py: Python<'_>, indices: &Bound<'_, PyAny>, axis: isize) -> PyResult<Self> {
        let at = self.positions(indices)?;

        self.make(py, |t| t.take(&at, axis))
    }

    fn __pow__(&self, py: Python<'_>, other: Other<'_>, modulo: Option<&Bound<'_, PyAny>>) -> Out {
        check_modulo(modulo)?;

        self.with(py, Fun::Pow, other, false)
    }

    fn __rpow__(&self, py: Python<'_>, other: Other<'_>, modulo: Option<&Bound<'_, PyAny>>) -> Out {
        check_modulo(modulo)?;

        self.with(py, Fun::Pow, other, true)
    }

    /// The product of matrices, in the last two axes.
    fn __matmul__(&self, py: Python<'_>, other: Other<'_>) -> Out {
        self.product(py, other, false)
    }

    fn __rmatmul__(&self, py: Python<'_>, other: Other<'_>) -> Out {
        self.product(py, other, true)
    }

    fn __richcmp__(&self, py: Python<'_>, other: Other<'_>, op: CompareOp) -> Out {
        let (fun, swapped) = match op {
            CompareOp::Eq => (Fun::Eq, false),
            CompareOp::Ne => (Fun::Ne, false),
            CompareOp::Lt => (Fun::Lt, false),
            CompareOp::Le => (Fun::Le, false),
            CompareOp::Gt => (Fun::Lt, true),
            CompareOp::Ge => (Fun::Le, true),
        };

        self.with(py, fun, other, swapped)
    }

    /// Has NumPy leave operators to this class.
    #[classattr]
    fn __array_ufunc__() -> Option<bool> {
        None
    }
}

impl Array {
    fn product(&self, py: Python<'_>, other: Other<'_>, swapped: bool) -> Out {
        let this = self.tensor()?;
        let Some(Operand::Tensor(other)) = self.operand(py, other)? else {
            return Ok(py.NotImplemented());
        };

        let (a, b) = if swapped {
            (other, this)
        } else {
            (this, other)
        };
        let out = ask(py, || a.matmul(&b))?;

        Ok(Py::new(py, Array::new(out))?.into_any())
    }
}

/// The elements of `a` where the condition is true or not zero, else those of `b`.
#[pyfunction]
#[pyo3(name = "where")]
pub fn choose(
    py: Python<'_>,
    condition: &Array,
    a: Bound<'_, PyAny>,
    b: Bound<'_, PyAny>,
) -> PyResult<Array> {
    condition.choose(py, a, b)
}

/// The lesser or the greater of the elements of two arrays, or of an array and a number.
#[pyfunction]
pub fn _pick(py: Python<'_>, x: &Array, y: Bound<'_, PyAny>, least: bool) -> PyResult<Array> {
    let y = x.expect(py, &y)?;
    let fun = if least { Fun::Min } else { Fun::Max };

    x.make(py, |x| Tensor::call(fun, x, y))
}

/// Puts arrays one after another along an axis.
#[pyfunction]
#[pyo3(signature = (arrays, axis=0))]
pub fn concatenate(py: Python<'_>, arrays: Vec<Bound<'_, Array>>, axis: isize) -> PyResult<Array> {
    let list = tensors(&arrays)?;

    ask(py, || Tensor::concat(&list, axis)).map(Array::new)
}

/// Puts arrays of one shape together along a new axis.
#[pyfunction]
#[pyo3(signature = (arrays, axis=0))]
pub fn stack(py: Python<'_>, arrays: Vec<Bound<'_, Array>>, axis: isize) -> PyResult<Array> {
    let list = tensors(&arrays)?;

    ask(py, || Tensor::stack(&list, axis)).map(Array::new)
}

/// Cuts an array along an axis, into equal parts or before the given positions. The parts
/// share the memory of the array.
#[pyfunction]
#[pyo3(signature = (array, parts, axis=0))]
pub fn split(
    py: Python<'_>,
    array: &Array,
    parts: &Bound<'_, PyAny>,
    axis: isize,
) -> PyResult<Vec<Array>> {
    let tensor = array.ready(py)?;

    let list = if let Ok(count) = parts.extract() {
        ask(py, || tensor.split(count, axis))?
    } else {
        let ends: PyResult<Vec<isize>> = parts.try_iter()?.map(|k| k?.extract()).collect();
        let ends = ends?;

        ask(py, || tensor.split_at(&ends, axis))?
    };

    Ok(list.into_iter().map(Array::new).collect())
}

fn tensors(arrays: &[Bound<'_, Array>]) -> PyResult<Vec<Tensor>> {
    arrays.iter().map(|a| a.get().tensor()).collect()
}
