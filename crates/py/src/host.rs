//! Numbers of the host: lists, and objects with memory such as arrays of NumPy.

use std::borrow::Cow;

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    pybacked::PyBackedBytes,
    types::{PyList, PySequence, PyString},
};
use yo::{Num, pack, unpack};

use crate::{
    array::Array,
    dtype::{number, object},
};

/// Numbers that came from Python.
pub struct Host {
    pub shape: Vec<usize>,
    pub dtype: yo::DType,
    pub data: Data,
}

pub enum Data {
    /// Elements as `dtype` has them, and the bits that each takes. Those of less than a
    /// byte are packed, or take one each.
    Bytes(PyBackedBytes, u32),
    Numbers(Vec<Num>),
}

impl Host {
    /// Reads an object that `Device.array` accepts.
    pub fn read(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(array) = data.cast::<Array>() {
            return array.get().host(data.py());
        }

        let view = data.py().import("builtins")?.getattr("memoryview")?;
        if let Ok(view) = view.call1((data,)) {
            return Self::buffer(&view);
        }

        let mut shape = Vec::new();
        let mut numbers = Vec::new();
        flatten(data, 0, &mut shape, &mut numbers)?;

        // The first type that has the others: Booleans, then integers, then floats.
        let first = numbers.first().map_or(yo::DType::F32, |_| yo::DType::U1);
        let dtype = (numbers.iter()).fold(first, |dtype, &n| dtype.with(n));

        Ok(Self {
            shape,
            dtype,
            data: Data::Numbers(numbers),
        })
    }

    /// Reads an object with the buffer protocol.
    fn buffer(view: &Bound<'_, PyAny>) -> PyResult<Self> {
        let format: String = view.getattr("format")?.extract()?;
        let size: u32 = view.getattr("itemsize")?.extract()?;
        let kind = format.trim_start_matches(['@', '=', '<']);

        let dtype = match (kind, size) {
            ("?", 1) => Some(yo::DType::U1),
            ("e", _) => yo::DType::named("f16"),
            ("f", _) => yo::DType::named("f32"),
            ("d", _) => yo::DType::named("f64"),
            ("b" | "h" | "i" | "l" | "q", _) => yo::DType::named(&format!("i{}", 8 * size)),
            ("B" | "H" | "I" | "L" | "Q", _) => yo::DType::named(&format!("u{}", 8 * size)),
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
            data: Data::Bytes(bytes.extract()?, 8 * size),
        })
    }

    /// Returns the elements in the layout of a device.
    pub fn convert(&self, py: Python<'_>, to: yo::DType) -> PyResult<Cow<'_, [u8]>> {
        let bits = to.bits();
        let from = self.dtype;

        let out: Result<Cow<'_, [u8]>, String> = py.detach(|| match &self.data {
            Data::Bytes(bytes, width) if from == to && *width == bits => {
                Ok(Cow::Borrowed(&bytes[..]))
            }

            Data::Bytes(bytes, width) => {
                let items = unpack(bytes, *width).take(self.shape.iter().product());
                let items: Result<Vec<u64>, _> = items.map(|v| to.encode(from.decode(v))).collect();

                Ok(pack(items?.into_iter(), bits).into())
            }

            Data::Numbers(numbers) => {
                let items: Result<Vec<u64>, _> = numbers.iter().map(|&n| to.encode(n)).collect();

                Ok(pack(items?.into_iter(), bits).into())
            }
        });

        out.map_err(PyValueError::new_err)
    }
}

/// The most lists inside of each other. A list that contains itself has no end.
const DEPTH: usize = 64;

/// Adds the numbers of nested lists to `out`, and their extents to `shape`.
fn flatten(
    data: &Bound<'_, PyAny>,
    depth: usize,
    shape: &mut Vec<usize>,
    out: &mut Vec<Num>,
) -> PyResult<()> {
    let uneven = || PyValueError::new_err("the nested lists have different lengths");

    if let Some(num) = number(data)? {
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

    if depth == DEPTH {
        return Err(PyValueError::new_err(format!(
            "there are more than {DEPTH} lists inside of each other"
        )));
    }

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
pub fn nest<'py>(
    py: Python<'py>,
    shape: &[usize],
    items: &mut dyn Iterator<Item = Num>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some((&n, rest)) = shape.split_first() else {
        let num = items.next().expect("the shape has as many elements");
        return object(py, num);
    };

    let list = PyList::empty(py);
    for _ in 0..n {
        list.append(nest(py, rest, items)?)?;
    }

    Ok(list.into_any())
}
