//! Files in the format of NumPy, `.npy`.
//!
//! A file has a header, which is a dictionary of Python with the type, the order and the
//! shape, and then the elements. Types that NumPy lacks are stored wider: u2 and u4 as
//! u8, and bf16 as f32.

use std::{fs, path::Path};

use yo_device::{Error, Result};

use crate::{DType, Device, Tensor, tensor::count};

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

impl Tensor {
    /// Writes the elements to a file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let known = TYPES.iter().find(|(_, t)| *t == self.dtype());
        let (name, dtype) = match known {
            // A Boolean takes a byte there.
            Some((name, DType::U1)) => (*name, DType::U8),
            Some(&known) => known,
            None if self.dtype().is_float() => ("<f4", DType::F32),
            None => ("|u1", DType::U8),
        };

        let mut dims: String = self.shape().iter().map(|d| format!("{d}, ")).collect();
        if self.shape().len() > 1 {
            dims.truncate(dims.len() - 2);
        }

        let mut header =
            format!("{{'descr': '{name}', 'fortran_order': False, 'shape': ({dims}), }}");
        let start = (MAGIC.len() + 4 + header.len() + 1).next_multiple_of(ALIGN);
        while MAGIC.len() + 4 + header.len() + 1 < start {
            header.push(' ');
        }
        header.push('\n');

        let mut out = MAGIC.to_vec();
        out.extend([1, 0]);
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());

        let bytes = self.cast(dtype)?.read()?;
        out.extend(&bytes[..self.len() * dtype.bits() as usize / 8]);

        fs::write(&path, out).map_err(|e| failed(path.as_ref(), &e.to_string()))
    }

    /// Reads a file.
    pub fn load(device: &Device, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|e| failed(path, &e.to_string()))?;
        let (header, data) = split(&bytes).ok_or_else(|| failed(path, "it is no .npy file"))?;

        let name = after(header, "'descr':").and_then(|s| s.split('\'').nth(1));
        let name = name.unwrap_or("a structure");
        let known = TYPES.iter().find(|(n, _)| *n == name);
        let Some(&(_, dtype)) = known else {
            return Err(failed(
                path,
                &format!("there is no type for elements of the format {name}"),
            ));
        };

        let shape = after(header, "'shape':")
            .and_then(|s| s.split(['(', ')']).nth(1))
            .and_then(|s| {
                let dims = s.split(',').map(str::trim).filter(|s| !s.is_empty());
                dims.map(|s| s.parse().ok()).collect::<Option<Vec<usize>>>()
            })
            .ok_or_else(|| failed(path, "its shape is broken"))?;
        let is_reversed =
            after(header, "'fortran_order':").is_some_and(|s| s.trim_start().starts_with("True"));

        let stored = if dtype == DType::U1 { DType::U8 } else { dtype };
        let size = count(&shape)? * stored.bits() as usize / 8;
        let data =
            (data.get(..size)).ok_or_else(|| failed(path, "it is shorter than its shape"))?;

        let mut dims = shape;
        if is_reversed {
            dims.reverse();
        }

        let out = Self::empty(device, &dims, stored)?;
        if !data.is_empty() {
            out.array()?.write(data)?;
        }
        let out = out.cast(dtype)?;

        if is_reversed {
            let order: Vec<usize> = (0..dims.len()).rev().collect();
            return out.permute(&order)?.copy();
        }

        Ok(out)
    }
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

/// Returns what follows a key of the header.
fn after<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    header.split_once(key).map(|(_, rest)| rest)
}

fn failed(path: &Path, why: &str) -> Error {
    Error::new(format!("{}: {why}", path.display()))
}
