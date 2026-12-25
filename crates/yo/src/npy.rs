//! Files in the format of NumPy, `.npy`.
//!
//! A file has a header, which is a dictionary of Python with the type, the order and the
//! shape, and then the elements. Types that NumPy lacks are stored wider: u2 and u4 as
//! u8, and bf16 as f32.

use std::{fs, path::Path};

use yo_device::{Error, Result};

use crate::{DType, Device, Tensor, tensor::count, unpack};

/// What each file starts with.
const MAGIC: &[u8] = b"\x93NUMPY";

/// The start of the elements is a multiple of this.
const ALIGN: usize = 64;

/// Types with their names in files.
const TYPES: [(&str, DType); 12] = [
    ("|b1", DType::U1),
    ("|u1", DType::U8),
    ("<u2", DType::U16),
    ("<u4", DType::U32),
    ("<u8", DType::U64),
    ("|i1", DType::I8),
    ("<i2", DType::I16),
    ("<i4", DType::I32),
    ("<i8", DType::I64),
    ("<f2", DType::F16),
    ("<f4", DType::F32),
    ("<f8", DType::F64),
];

/// What a header says.
struct Header {
    dtype: DType,
    shape: Vec<usize>,

    /// Whether the first axis is the innermost one.
    is_reversed: bool,
}

impl Tensor {
    /// Copies the elements to the host in a type that NumPy has. Returns its name there,
    /// such as `<f4`, and the bytes in row-major order. Elements of less than a byte take
    /// one each, and bf16 becomes f32.
    pub fn to_numpy(&self) -> Result<(&'static str, Vec<u8>)> {
        let dtype = self.dtype();
        let bytes = self.read()?;

        if dtype == DType::BF16 {
            let (halves, _) = bytes.as_chunks();
            let wide = halves.iter().flat_map(|&[low, high]| [0, 0, low, high]);

            return Ok(("<f4", wide.collect()));
        }

        let known = TYPES.iter().find(|(_, t)| *t == dtype);
        let name = known.map_or("|u1", |(name, _)| name);
        if dtype.bits() >= 8 {
            return Ok((name, bytes));
        }

        let items = unpack(&bytes, dtype.bits()).take(self.len());

        Ok((name, items.map(|v| v as u8).collect()))
    }

    /// Writes the elements to a file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let (name, bytes) = self.to_numpy()?;
        let mut out = header(name, self.shape());
        out.extend(bytes);

        fs::write(&path, out).map_err(|e| failed(path.as_ref(), &e.to_string()))
    }

    /// Reads a file.
    pub fn load(device: &Device, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|e| failed(path, &e.to_string()))?;
        let (header, data) = split(&bytes).ok_or_else(|| failed(path, "it is no .npy file"))?;
        let Header {
            dtype,
            mut shape,
            is_reversed,
        } = Header::parse(header).map_err(|why| failed(path, &why))?;

        // A Boolean takes a byte there.
        let stored = if dtype == DType::U1 { DType::U8 } else { dtype };
        let size = count(&shape)?.checked_mul(stored.bits() as usize / 8);
        let data = size
            .and_then(|size| data.get(..size))
            .ok_or_else(|| failed(path, "it is shorter than its shape"))?;

        if !is_reversed {
            return Self::from_bytes(device, data, &shape, stored)?.cast(dtype);
        }

        shape.reverse();

        Self::from_bytes(device, data, &shape, stored)?
            .cast(dtype)?
            .transpose()?
            .copy()
    }
}

/// Returns the start of a file, up to the elements.
fn header(name: &str, shape: &[usize]) -> Vec<u8> {
    let mut dims: String = shape.iter().map(|d| format!("{d}, ")).collect();
    if shape.len() > 1 {
        dims.truncate(dims.len() - 2);
    }
    let text = format!("{{'descr': '{name}', 'fortran_order': False, 'shape': ({dims}), }}");

    // The version and the length are before the text, and a new line is behind it.
    let start = (MAGIC.len() + 4 + text.len() + 1).next_multiple_of(ALIGN);
    let width = start - MAGIC.len() - 4;

    let mut out = MAGIC.to_vec();
    out.extend([1, 0]);
    out.extend((width as u16).to_le_bytes());
    out.extend(text.as_bytes());
    out.resize(start - 1, b' ');
    out.push(b'\n');

    out
}

/// Splits a file into header and elements.
fn split(bytes: &[u8]) -> Option<(&str, &[u8])> {
    let rest = bytes.strip_prefix(MAGIC)?;
    let (version, rest) = rest.split_first_chunk::<2>()?;

    let (len, rest) = if version[0] == 1 {
        let (len, rest) = rest.split_first_chunk()?;
        (u16::from_le_bytes(*len) as usize, rest)
    } else {
        let (len, rest) = rest.split_first_chunk()?;
        (u32::from_le_bytes(*len) as usize, rest)
    };
    let (header, data) = rest.split_at_checked(len)?;

    Some((std::str::from_utf8(header).ok()?, data))
}

impl Header {
    /// Reads the text of a header, or returns what is wrong with it.
    fn parse(text: &str) -> Result<Self, String> {
        let after = |key: &str| text.split_once(key).map(|(_, rest)| rest);

        let name = after("'descr':").and_then(|s| s.split('\'').nth(1));
        let name = name.unwrap_or("a structure");
        let known = TYPES.iter().find(|(n, _)| *n == name);
        let Some(&(_, dtype)) = known else {
            return Err(format!(
                "there is no type for elements of the format {name}"
            ));
        };

        let dims = after("'shape':").and_then(|s| s.split(['(', ')']).nth(1));
        let shape = dims.and_then(|s| {
            let dims = s.split(',').map(str::trim).filter(|s| !s.is_empty());
            dims.map(|s| s.parse().ok()).collect::<Option<_>>()
        });
        let order = after("'fortran_order':");

        Ok(Self {
            dtype,
            shape: shape.ok_or("its shape is broken")?,
            is_reversed: order.is_some_and(|s| s.trim_start().starts_with("True")),
        })
    }
}

fn failed(path: &Path, why: &str) -> Error {
    Error::new(format!("{}: {why}", path.display()))
}
