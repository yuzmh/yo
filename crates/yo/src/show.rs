//! Tensors as text.

use std::fmt;

use yo_device::Result;

use crate::{Num, Tensor, unpack};

/// The most elements that are all shown.
const ALL: usize = 1000;

/// How many are shown at both ends of an axis if there are more.
const ENDS: usize = 3;

/// Which parts of a tensor are shown.
struct Text {
    items: Vec<String>,
    shape: Vec<usize>,

    /// The axes of which only the ends are there.
    cut: Vec<bool>,
}

impl Text {
    /// Reads the elements that are shown.
    fn new(t: &Tensor) -> Result<Self> {
        let is_long = t.len() > ALL;
        let mut part = t.clone();
        let mut cut = Vec::new();

        for (k, &n) in t.shape().iter().enumerate() {
            let has_gap = is_long && n > 2 * ENDS;
            cut.push(has_gap);

            if has_gap {
                let ends = [part.slice(k, 0, ENDS)?, part.slice(k, n - ENDS, ENDS)?];
                part = Tensor::concat(&ends, k as isize)?;
            }
        }

        let bytes = part.read()?;
        let dtype = part.dtype();
        let items: Vec<String> = (unpack(&bytes, dtype.bits()).take(part.len()))
            .map(|bits| short(dtype.decode(bits)))
            .collect();

        Ok(Self {
            items,
            shape: part.shape().to_vec(),
            cut,
        })
    }

    /// Writes the elements from the one numbered `at` on that belong to an axis.
    fn write(&self, out: &mut String, axis: usize, at: usize, indent: usize, width: usize) {
        let Some(&n) = self.shape.get(axis) else {
            let item = &self.items[at];
            out.extend(std::iter::repeat_n(' ', width - item.len()));
            out.push_str(item);
            return;
        };

        let rest = self.shape.len() - axis - 1;
        let row: usize = self.shape[axis + 1..].iter().product();
        let gap = if rest == 0 {
            ", ".to_owned()
        } else {
            format!(",{}{}", "\n".repeat(rest), " ".repeat(indent + axis + 1))
        };

        out.push('[');

        for k in 0..n {
            if k > 0 {
                out.push_str(&gap);
            }
            if k == ENDS && self.cut[axis] {
                out.push_str("...");
                out.push_str(&gap);
            }

            self.write(out, axis + 1, at + k * row, indent, width);
        }

        out.push(']');
    }
}

/// Writes a number with at most six digits that count.
fn short(num: Num) -> String {
    let Num::Real(v) = num else {
        return num.to_string();
    };
    let rounded = format!("{v:.5e}").parse().unwrap_or(v);

    Num::Real(rounded).to_string()
}

impl Tensor {
    /// Returns the elements in nested brackets, and only the ends of long axes. All lines
    /// but the first start with `indent` spaces.
    pub fn text(&self, indent: usize) -> Result<String> {
        let text = Text::new(self)?;
        let width = text.items.iter().map(String::len).max().unwrap_or(0);

        let mut out = String::new();
        text.write(&mut out, 0, 0, indent, width);

        Ok(out)
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.text(0) {
            Ok(text) => f.write_str(&text),
            Err(e) => write!(f, "<{e}>"),
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor({} {:?} on {})",
            self.dtype(),
            self.shape(),
            self.device().name()
        )
    }
}
