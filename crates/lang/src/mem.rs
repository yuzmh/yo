//! Memory of kernels: arrays, and memory of a group or thread.

use yo_yl::{Inst, Op, Scalar, Space, Ty, Val};

use crate::{
    Arith, DType, Fault, Num, Operand, Res, Trace, Value,
    trace::{check_lanes, fits, vector},
};

/// Where the number of elements comes from.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Extent {
    /// The array that a launch gives for the pointer with this number.
    Param(usize),
    /// A constant.
    Count(u32),
}

/// Memory that a kernel reads and writes.
///
/// Indices count elements. They are scalars, vectors or tiles, and so is what they
/// lead to. An index out of bounds is an error of the kernel that nothing detects,
/// unless the access has [`Guard::INSIDE`].
#[derive(Clone, Copy, Debug)]
pub struct Pointer {
    /// The type of the elements.
    pub dtype: DType,

    /// The lanes that an index leads to, if the elements are vectors.
    pub lanes: Option<u32>,

    pub(crate) scope: u64,
    pub(crate) val: Val,
    pub(crate) extent: Extent,
}

/// Which elements an access leaves out.
#[derive(Clone, Copy, Default, Debug)]
pub struct Guard {
    /// Those out of bounds.
    pub boundary: bool,
    /// Those where this is false.
    pub mask: Option<Operand>,
}

impl Guard {
    /// Leaves out the elements out of bounds.
    pub const INSIDE: Self = Self {
        boundary: true,
        mask: None,
    };

    /// Leaves out the elements where a mask is false.
    pub fn mask(mask: impl Into<Operand>) -> Self {
        Self {
            boundary: false,
            mask: Some(mask.into()),
        }
    }
}

/// Where the elements of an access are, the type of all of them, and those that are not
/// left out if that is not all.
type Place = (Val, Ty, Option<Val>);

impl Trace {
    /// Returns memory of `count` elements, or vectors, that the threads of the group
    /// share. Its contents are undefined at first.
    pub fn shared(&self, dtype: DType, lanes: Option<u32>, count: u32) -> Res<Pointer> {
        self.local(Space::Shared, dtype, lanes, count)
    }

    /// Returns memory of `count` elements, or vectors, for this thread. Its contents are
    /// undefined at first.
    pub fn private(&self, dtype: DType, lanes: Option<u32>, count: u32) -> Res<Pointer> {
        self.local(Space::Private, dtype, lanes, count)
    }

    fn local(&self, space: Space, dtype: DType, lanes: Option<u32>, count: u32) -> Res<Pointer> {
        lanes.map_or(Ok(()), check_lanes)?;
        let count = count.saturating_mul(lanes.unwrap_or(1));
        if count == 0 || count > i32::MAX as u32 {
            return Fault::value(format!("{count} elements are none or too many"));
        }

        Ok(Pointer {
            dtype,
            lanes,
            scope: self.scope(),
            val: self.emit(|b| b.alloc(space, dtype.elem, count)),
            extent: Extent::Count(count),
        })
    }

    /// Returns the number of elements or vectors, as an i32. The launch finds it from the
    /// array.
    pub fn size(&self, p: Pointer) -> Res<Value> {
        self.see(p.scope)?;
        let mut v = self.extent(p, Scalar::I32);

        if let Some(n) = p.lanes {
            v = self.emit(|b| {
                let n = b.int(Ty::I32, i64::from(n));
                b.binary(Op::UDiv, v, n)
            });
        }

        Ok(self.wrap(v, DType::I32))
    }

    /// Returns the number of elements, in the type of an index.
    fn extent(&self, p: Pointer, elem: Scalar) -> Val {
        let ty = Ty::scalar(elem);

        let k = match p.extent {
            Extent::Count(n) => return self.emit(|b| b.int(ty, i64::from(n))),
            Extent::Param(k) => k,
        };

        let sizes = self.0.sizes.borrow();
        let known = sizes.iter().find(|(p, e, _)| (*p, *e) == (k, elem));
        if let Some(&(.., v)) = known {
            return v;
        }

        // Parameters come first, so this one has to wait for the next trace.
        let mut missing = self.0.missing.borrow_mut();
        if !missing.contains(&(k, elem)) {
            missing.push((k, elem));
        }

        self.emit(|b| b.int(ty, 1))
    }

    /// Returns an index with 32 or 64 bits.
    fn position(&self, i: Operand) -> Res<Val> {
        let dtype = i.dtype();

        let to = match i {
            Operand::Num(Num::Int(k)) if k < 0 => {
                return Fault::value(format!("the index {k} is negative"));
            }
            Operand::Num(Num::Int(k)) if k > i128::from(i32::MAX) => DType::I64,
            _ if dtype.is_float() || dtype == DType::U1 => {
                return Fault::ty(format!("an index is an integer, not {dtype}"));
            }
            _ if DType::I32.holds(dtype) => DType::I32,
            _ => DType::I64,
        };

        self.convert(i, to)
    }

    /// Returns the elements that an access touches, or `None` if it is all.
    fn inside(&self, p: Pointer, at: Val, data: Ty, guard: Guard) -> Res<Option<Val>> {
        let mut out = None;

        if guard.boundary {
            let index = self.ty(at);
            let extent = self.extent(p, index.elem());

            out = Some(self.emit(|b| {
                let extent = b.splat(extent, data);
                let mut at = at;

                // A vector with a scalar index has neighbors.
                if index.is_scalar() && data.is_vector() {
                    let first = b.splat(at, data);
                    let lane = b.iota(data.with(index.elem()));
                    at = b.binary(Op::Add, first, lane);
                }

                // Negative indices are large without a sign.
                b.binary(Op::Ult, at, extent)
            }));
        }

        let Some(mask) = guard.mask else {
            return Ok(out);
        };
        let mask = self.boolean(mask)?;

        self.both(out, mask, data).map(Some)
    }

    /// Returns where a mask is true, and another one if there is one.
    fn both(&self, other: Option<Val>, mask: Val, data: Ty) -> Res<Val> {
        let mask = self.spread(mask, data, "the mask")?;

        Ok(match other {
            Some(other) => self.emit(|b| b.binary(Op::And, other, mask)),
            None => mask,
        })
    }

    /// Returns the place of vectors with some indices. A tile of indices gets one more axis
    /// for the lanes.
    fn rows(&self, p: Pointer, i: Operand, lanes: u32, guard: Guard) -> Res<Place> {
        let mut at = self.position(i)?;
        let ty = self.ty(at);
        let index = ty.elem();
        let count = self.emit(|b| b.int(Ty::scalar(index), i64::from(lanes)));

        if ty.is_vector() {
            return Fault::ty("the index of vectors is a scalar or a tile, not a vector");
        }

        let mut rank = 0;
        let data = if ty.is_tile() {
            let mut dims = self.extents(at)?;
            rank = dims.len();
            at = self.widen(at)?;
            dims.push(lanes);

            self.tile(p.dtype.elem, &dims)?
        } else {
            vector(p.dtype.elem, lanes)?
        };
        let ty = self.ty(at);

        // The product could wrap into the bounds, so the index itself is compared.
        let mut inside = None;
        if guard.boundary {
            let extent = self.extent(p, index);

            inside = Some(self.emit(|b| {
                let extent = b.binary(Op::UDiv, extent, count);
                let extent = b.broadcast(extent, ty);
                let v = b.binary(Op::Ult, at, extent);

                b.broadcast(v, data)
            }));
        }

        if let Some(mask) = guard.mask {
            let mut mask = self.boolean(mask)?;

            // One for each vector, unless there is one for each lane.
            if rank > 0 && self.ty(mask).is_tile() && self.extents(mask)?.len() <= rank {
                mask = self.widen(mask)?;
            }

            inside = Some(self.both(inside, mask, data)?);
        }

        at = self.emit(|b| {
            let count = b.broadcast(count, ty);
            b.binary(Op::Mul, at, count)
        });

        // A vector at a scalar index has neighbors. Tiles name each element.
        if rank > 0 {
            let to = data.with(index);
            let line = self.tile(index, &[lanes])?;

            at = self.emit(|b| {
                let lane = b.iota(line);
                let lane = b.broadcast(lane, to);
                let first = b.broadcast(at, to);

                b.binary(Op::Add, first, lane)
            });
        }

        Ok((at, data, inside))
    }

    /// Adds an axis of one element to the end of a tile.
    fn widen(&self, v: Val) -> Res<Val> {
        let mut dims: Vec<i64> = self.extents(v)?.into_iter().map(i64::from).collect();
        dims.push(1);

        self.form(v, &dims)
    }

    /// Broadcasts a value to the elements that an index leads to.
    fn spread(&self, v: Val, to: Ty, what: &str) -> Res<Val> {
        let ty = self.ty(v);

        if !fits(self.common(ty, to)?, to) {
            return Fault::value(format!(
                "{what} is {}, and the index leads to {}",
                self.describe(ty),
                self.describe(to)
            ));
        }

        Ok(self.emit(|b| b.broadcast(v, to)))
    }

    /// Reads the elements with some indices.
    pub fn load(&self, p: Pointer, i: impl Into<Operand>) -> Res<Value> {
        self.load_with(p, i, None, Guard::default(), None)
    }

    /// Reads the elements with some indices, and gives `other`, or zero, for those that the
    /// guard leaves out. With `lanes`, it reads a vector: the element `i` and its
    /// neighbors.
    pub fn load_with(
        &self,
        p: Pointer,
        i: impl Into<Operand>,
        lanes: Option<u32>,
        guard: Guard,
        other: Option<Operand>,
    ) -> Res<Value> {
        self.see(p.scope)?;
        let i = i.into();

        let (at, ty, mask) = if let Some(n) = p.lanes {
            if lanes.is_some() {
                return Fault::ty("the pointer has vectors already, so lanes=... has no use");
            }

            self.rows(p, i, n, guard)?
        } else {
            let at = self.position(i)?;
            let ty = match lanes {
                None => self.ty(at).with(p.dtype.elem),
                Some(_) if !self.ty(at).is_scalar() => {
                    return Fault::ty("lanes=... needs a scalar index, that of the first lane");
                }
                Some(n) => vector(p.dtype.elem, n)?,
            };

            (at, ty, self.inside(p, at, ty, guard)?)
        };

        let Some(mask) = mask else {
            if other.is_some() {
                return Fault::value("other=... has no use without boundary=True or where=...");
            }

            return Ok(self.wrap(self.emit(|b| b.load(ty, p.val, at)), p.dtype));
        };

        // Elements that are left out are zero already.
        let mut v = self.emit(|b| b.load_mask(ty, p.val, at, mask));
        if let Some(other) = other {
            let other = self.convert(other, p.dtype)?;

            if self.known(other) != Some(0) {
                let other = self.spread(other, ty, "other")?;
                v = self.emit(|b| b.select(mask, v, other));
            }
        }

        Ok(self.wrap(v, p.dtype))
    }

    /// Writes a value to the elements with some indices. A vector at a scalar index goes
    /// to neighbors.
    pub fn store(&self, p: Pointer, i: impl Into<Operand>, v: impl Into<Operand>) -> Res<()> {
        self.store_with(p, i, v, Guard::default())
    }

    /// Like [`store`](Self::store), without the elements that the guard leaves out.
    pub fn store_with(
        &self,
        p: Pointer,
        i: impl Into<Operand>,
        v: impl Into<Operand>,
        guard: Guard,
    ) -> Res<()> {
        self.see(p.scope)?;
        let mut v = self.convert(v.into(), p.dtype)?;

        let (at, mask) = if let Some(n) = p.lanes {
            let (at, data, mask) = self.rows(p, i.into(), n, guard)?;
            v = self.spread(v, data, "the value")?;

            (at, mask)
        } else {
            let at = self.position(i.into())?;

            // A vector at a scalar index goes to neighbors. All others follow the index.
            let near = self.ty(at).is_scalar() && self.ty(v).is_vector();
            if !near {
                v = self.spread(v, self.ty(at), "the value")?;
            }

            (at, self.inside(p, at, self.ty(v), guard)?)
        };

        self.emit(|b| match mask {
            Some(mask) => b.store_mask(p.val, at, v, mask),
            None => b.store(p.val, at, v),
        });

        Ok(())
    }

    /// Changes elements at once and returns the old ones. Without an operation, the
    /// value replaces them.
    pub fn atomic(
        &self,
        p: Pointer,
        i: impl Into<Operand>,
        v: impl Into<Operand>,
        op: Option<Arith>,
    ) -> Res<Value> {
        let (at, [v]) = self.atomic_args(p, i.into(), [v.into()])?;
        let op = op.map_or(Ok(Op::Select), |op| op.monoid_for(p.dtype))?;

        let old = self.emit(|b| {
            let inst = Inst::new(Op::Atomic, b.ty(v), &[p.val, at, v]);
            b.push(inst.with_sub(op as u8))
        });

        Ok(self.wrap(old, p.dtype))
    }

    /// Replaces elements that equal `expected` by `new`, and returns the old ones.
    pub fn atomic_cas(
        &self,
        p: Pointer,
        i: impl Into<Operand>,
        expected: impl Into<Operand>,
        new: impl Into<Operand>,
    ) -> Res<Value> {
        let (at, [expected, new]) = self.atomic_args(p, i.into(), [expected.into(), new.into()])?;

        let old = self.emit(|b| {
            let ty = b.ty(new);
            let inst = (b.func_mut()).make(Op::Cas, ty, &[p.val, at, expected, new]);

            b.push(inst)
        });

        Ok(self.wrap(old, p.dtype))
    }

    fn atomic_args<const N: usize>(
        &self,
        p: Pointer,
        i: Operand,
        vals: [Operand; N],
    ) -> Res<(Val, [Val; N])> {
        self.see(p.scope)?;
        if p.lanes.is_some() {
            return Fault::ty("atomics work on single elements, not on vectors");
        }
        if p.dtype.bits() < 32 {
            return Fault::ty(format!(
                "atomics work on elements of 32 and 64 bits, not on {}",
                p.dtype
            ));
        }

        let at = self.position(i)?;
        let ty = self.ty(at);
        let mut out = [Val::NONE; N];

        for (slot, v) in out.iter_mut().zip(vals) {
            let v = self.convert(v, p.dtype)?;
            *slot = self.spread(v, ty, "the value")?;
        }

        Ok((at, out))
    }
}
