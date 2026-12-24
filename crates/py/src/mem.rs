//! Memory in kernels: arrays, and memory of a group or thread.

use pyo3::prelude::*;
use yo_yl::{Inst, Op, Scalar, Ty, Val};

use crate::{
    dtype::{DType, Num},
    trace::{self, Arith, Fault, Operand, Res, Trace, fits},
    val::Value,
};

/// Where the number of elements comes from.
#[derive(Clone, Copy)]
pub enum Extent {
    /// The array that the launch gives for the parameter with this number.
    Param(usize),
    /// A constant.
    Count(u32),
}

/// Memory that a kernel reads and writes, as in `y[i] = a[i]`.
///
/// Indices count elements. They are scalars, vectors or tiles, and so is what they
/// lead to. An index out of bounds is an error of the kernel that nothing detects,
/// unless `yl.load` and `yl.store` get `boundary=True`.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Pointer {
    pub scope: u64,
    pub val: Val,
    pub dtype: DType,
    pub extent: Extent,
}

/// Which elements an access leaves out.
#[derive(Clone, Copy, Default)]
pub struct Guard {
    /// Those out of bounds.
    pub boundary: bool,
    /// Those where this is false.
    pub mask: Option<Operand>,
}

impl Trace {
    /// Returns an index with 32 or 64 bits.
    fn index(&mut self, i: Operand) -> Res<Val> {
        let dtype = self.dtype(i);

        let to = match i {
            Operand::Num(Num::Int(k)) if k < 0 => {
                return Fault::value(format!("the index {k} is negative"));
            }
            Operand::Num(Num::Int(k)) if k > i128::from(i32::MAX) => DType::I64,
            _ if dtype.is_float() || dtype == DType::U1 => {
                return Fault::ty(format!("an index is an integer, not {}", dtype.name()));
            }
            _ if DType::I32.holds(dtype) => DType::I32,
            _ => DType::I64,
        };

        self.convert(i, to)
    }

    /// Returns the number of elements, in the type of an index.
    pub fn extent(&mut self, p: &Pointer, elem: Scalar) -> Val {
        let ty = Ty::scalar(elem);

        match p.extent {
            Extent::Count(n) => self.b.int(ty, i64::from(n)),

            Extent::Param(k) => {
                let known = (self.extents.iter()).find(|(p, e, _)| (*p, *e) == (k, elem));
                if let Some(&(.., v)) = known {
                    return v;
                }

                // Parameters come first, so this one has to wait for the next trace.
                if !self.missing.contains(&(k, elem)) {
                    self.missing.push((k, elem));
                }

                self.b.int(ty, 1)
            }
        }
    }

    /// Returns the elements that an access touches, or `None` if it is all.
    fn mask(&mut self, p: &Pointer, at: Val, data: Ty, guard: Guard) -> Res<Option<Val>> {
        let mut out = None;

        if guard.boundary {
            let elem = self.ty(at).elem();
            let extent = self.extent(p, elem);
            let extent = self.b.splat(extent, data);
            let mut at = at;

            // A vector with a scalar index has neighbors.
            if self.ty(at).is_scalar() && data.is_vector() {
                let first = self.b.splat(at, data);
                let lane = self.b.iota(data.with(elem));
                at = self.b.binary(Op::Add, first, lane);
            }

            // Negative indices are large without a sign.
            out = Some(self.b.binary(Op::Ult, at, extent));
        }

        if let Some(mask) = guard.mask {
            let mask = self.boolean(mask)?;
            let mask = self.spread(mask, data, "the mask")?;

            out = Some(match out {
                Some(old) => self.b.binary(Op::And, old, mask),
                None => mask,
            });
        }

        Ok(out)
    }

    /// Broadcasts a value to the elements that an index leads to.
    fn spread(&mut self, v: Val, to: Ty, what: &str) -> Res<Val> {
        let ty = self.ty(v);
        let common = self.common(ty, to)?;

        if !fits(common, to) {
            return Fault::value(format!(
                "{what} is {}, and the index leads to {}",
                self.shape_text(ty),
                self.shape_text(to)
            ));
        }

        Ok(self.b.broadcast(v, to))
    }

    pub fn load(
        &mut self,
        p: &Pointer,
        i: Operand,
        lanes: Option<u32>,
        guard: Guard,
        other: Option<Operand>,
    ) -> Res<Value> {
        self.check_scope(p.scope)?;
        let at = self.index(i)?;
        let elem = p.dtype.elem;

        let ty = match lanes {
            None => self.ty(at).with(elem),
            Some(n) => {
                if !self.ty(at).is_scalar() {
                    return Fault::ty("lanes=... needs a scalar index, that of the first lane");
                }
                self.vector(elem, n)?
            }
        };

        let Some(mask) = self.mask(p, at, ty, guard)? else {
            if other.is_some() {
                return Fault::value("other=... has no use without boundary=True or where=...");
            }

            let v = self.b.load(ty, p.val, at);
            return Ok(self.wrap(v, p.dtype));
        };

        // Elements that are left out are zero already.
        let mut v = self.b.load_mask(ty, p.val, at, mask);
        if let Some(other) = other {
            let other = self.convert(other, p.dtype)?;

            if self.func().bits(other) != Some(0) {
                let other = self.spread(other, ty, "other")?;
                v = self.b.select(mask, v, other);
            }
        }

        Ok(self.wrap(v, p.dtype))
    }

    pub fn store(&mut self, p: &Pointer, i: Operand, v: Operand, guard: Guard) -> Res<()> {
        self.check_scope(p.scope)?;
        let at = self.index(i)?;
        let mut v = self.convert(v, p.dtype)?;

        // A vector at a scalar index goes to neighbors. All others follow the index.
        let near = self.ty(at).is_scalar() && self.ty(v).is_vector();
        if !near {
            v = self.spread(v, self.ty(at), "the value")?;
        }

        match self.mask(p, at, self.ty(v), guard)? {
            Some(mask) => self.b.store_mask(p.val, at, v, mask),
            None => self.b.store(p.val, at, v),
        }

        Ok(())
    }

    /// Changes elements at once and returns the old ones. Without an operation, the
    /// value replaces them.
    pub fn atomic(&mut self, p: &Pointer, i: Operand, v: Operand, op: Option<Arith>) -> Res<Value> {
        let (at, [v]) = self.atomic_args(p, i, [v])?;

        let op = match op {
            Some(op) => self.pick(op, p.dtype)?,
            None => Op::Select,
        };
        let inst = Inst::new(Op::Atomic, self.ty(v), &[p.val, at, v]).with_sub(op as u8);
        let old = self.b.push(inst);

        Ok(self.wrap(old, p.dtype))
    }

    pub fn cas(&mut self, p: &Pointer, i: Operand, expected: Operand, new: Operand) -> Res<Value> {
        let (at, [expected, new]) = self.atomic_args(p, i, [expected, new])?;

        let ty = self.ty(new);
        let func = self.b.func_mut();
        let inst = func.make(Op::Cas, ty, &[p.val, at, expected, new]);
        let old = self.b.push(inst);

        Ok(self.wrap(old, p.dtype))
    }

    fn atomic_args<const N: usize>(
        &mut self,
        p: &Pointer,
        i: Operand,
        vals: [Operand; N],
    ) -> Res<(Val, [Val; N])> {
        self.check_scope(p.scope)?;
        if p.dtype.elem.bits() < 32 {
            return Fault::ty(format!(
                "atomics work on elements of 32 and 64 bits, not on {}",
                p.dtype.name()
            ));
        }

        let at = self.index(i)?;
        let ty = self.ty(at);
        let mut out = [Val::NONE; N];

        for (slot, v) in out.iter_mut().zip(vals) {
            let v = self.convert(v, p.dtype)?;
            *slot = self.spread(v, ty, "the value")?;
        }

        Ok((at, out))
    }

    /// Returns the type of a vector.
    pub fn vector(&self, elem: Scalar, lanes: u32) -> Res<Ty> {
        if !(2..=64).contains(&lanes) {
            return Fault::value(format!("vectors have 2 to 64 lanes, not {lanes}"));
        }

        Ok(Ty::vector(elem, lanes))
    }
}

#[pymethods]
impl Pointer {
    /// The type of the elements.
    #[getter]
    fn dtype(&self) -> DType {
        self.dtype
    }

    /// The number of elements, as an i32. The launch finds it from the array.
    #[getter]
    fn size(&self, py: Python<'_>) -> PyResult<Value> {
        trace::with(py, |t| {
            t.check_scope(self.scope)?;
            let v = t.extent(self, Scalar::I32);

            Ok(t.wrap(v, DType::I32))
        })
    }

    fn __getitem__(&self, py: Python<'_>, i: &Bound<'_, PyAny>) -> PyResult<Value> {
        trace::with(py, |t| {
            let i = t.operand(i)?;
            t.load(self, i, None, Guard::default(), None)
        })
    }

    fn __setitem__(
        &self,
        py: Python<'_>,
        i: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        trace::with(py, |t| {
            let (i, v) = (t.operand(i)?, t.operand(v)?);
            t.store(self, i, v, Guard::default())
        })
    }

    /// Iteration would never end, as Python cannot see the extent.
    fn __iter__(&self) -> PyResult<()> {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "memory cannot be iterated: load it with an index",
        ))
    }

    fn __repr__(&self) -> String {
        format!("<pointer to {}>", self.dtype.name())
    }
}
