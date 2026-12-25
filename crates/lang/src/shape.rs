//! Tiles and vectors: how they come to be, change their shape, and combine elements.

use yo_yl::{Builder, Inst, Op, Scalar, Val, word};

use crate::{
    Arith, DType, Fault, Operand, Res, Trace, Value,
    trace::{check_lanes, fits, vector},
};

impl Trace {
    /// Returns the extents of a tile. Scalars and vectors have none.
    pub fn dims(&self, v: Value) -> Res<Vec<u32>> {
        self.see(v.scope)?;

        Ok(self.shape(self.ty(v.val)).dims().to_vec())
    }

    /// Returns the number of lanes of a vector, and 1 for others.
    pub fn lanes(&self, v: Value) -> Res<u32> {
        self.see(v.scope)?;

        Ok(self.ty(v.val).lanes())
    }

    /// Returns the shape in words, such as `a vector of 4 lanes`.
    pub fn text(&self, v: Value) -> Res<String> {
        self.see(v.scope)?;

        Ok(self.describe(self.ty(v.val)))
    }

    /// Returns the extents of a tile, or fails for others.
    pub(crate) fn extents(&self, v: Val) -> Res<Vec<u32>> {
        let ty = self.ty(v);
        if !ty.is_tile() {
            return Fault::ty(format!("this needs a tile, not {}", self.describe(ty)));
        }

        Ok(self.shape(ty).dims().to_vec())
    }

    // New tiles and vectors.

    /// Returns a tile with the number of each element in row-major order.
    pub fn iota(&self, dims: &[u32]) -> Res<Value> {
        let ty = self.tile(Scalar::I32, dims)?;

        Ok(self.wrap(self.emit(|b| b.iota(ty)), DType::I32))
    }

    /// Returns a vector with the number of each lane.
    pub fn iota_lanes(&self, lanes: u32) -> Res<Value> {
        let ty = vector(Scalar::I32, lanes)?;

        Ok(self.wrap(self.emit(|b| b.iota(ty)), DType::I32))
    }

    /// Returns a vector of the given scalars.
    pub fn vec(&self, lanes: &[Operand]) -> Res<Value> {
        let dtype = self.join(lanes)?;
        let vals: Res<Vec<Val>> = lanes.iter().map(|&x| self.convert(x, dtype)).collect();

        self.pack(&vals?, dtype)
    }

    /// Returns a vector of scalars that have its type already.
    pub(crate) fn pack(&self, vals: &[Val], dtype: DType) -> Res<Value> {
        check_lanes(vals.len() as u32)?;
        if vals.iter().any(|&v| !self.ty(v).is_scalar()) {
            return Fault::ty("a vector consists of scalars");
        }

        Ok(self.wrap(self.emit(|b| b.vector(vals)), dtype))
    }

    /// Returns a vector with a scalar in every lane.
    pub fn splat(&self, x: impl Into<Operand>, lanes: u32) -> Res<Value> {
        let x = x.into();
        let v = self.plain(x)?;
        let ty = vector(x.dtype().elem, lanes)?;
        if !self.ty(v).is_scalar() {
            return Fault::ty(format!("{} is no scalar", self.describe(self.ty(v))));
        }

        Ok(self.wrap(self.emit(|b| b.splat(v, ty)), x.dtype()))
    }

    /// Converts one operand, which gives every lane or is a vector already, or one for
    /// each lane, to a vector.
    pub fn to_vec(&self, xs: &[Operand], dtype: DType, lanes: u32) -> Res<Value> {
        let vals: Res<Vec<Value>> = xs.iter().map(|&x| self.cast(x, dtype)).collect();
        let vals = vals?;

        if let &[one] = &vals[..] {
            let ty = self.ty(one.val);
            if ty.is_scalar() {
                return self.splat(one, lanes);
            }
            if ty == vector(dtype.elem, lanes)? {
                return Ok(one);
            }

            return Fault::value(format!(
                "{} does not become a vector of {lanes} lanes",
                self.describe(ty)
            ));
        }

        if vals.len() != lanes as usize {
            return Fault::value(format!(
                "a vector of {lanes} lanes takes 1 or {lanes} values, not {}",
                vals.len()
            ));
        }

        let vals: Vec<Val> = vals.iter().map(|v| v.val).collect();

        self.pack(&vals, dtype)
    }

    // The same elements in another shape.

    /// Repeats a value so that it has the shape of a tile.
    pub fn broadcast_to(&self, x: impl Into<Operand>, dims: &[u32]) -> Res<Value> {
        let x = x.into();
        let v = self.plain(x)?;
        let from = self.ty(v);
        let ty = self.tile(from.elem(), dims)?;

        if !fits(self.common(ty, from)?, ty) {
            return Fault::value(format!(
                "{} does not broadcast to {}",
                self.describe(from),
                self.describe(ty)
            ));
        }

        Ok(self.wrap(self.emit(|b| b.broadcast(v, ty)), x.dtype()))
    }

    /// Gives a tile or scalar another shape. One extent may be -1.
    pub fn reshape(&self, x: impl Into<Operand>, dims: &[i64]) -> Res<Value> {
        let x = x.into();
        let v = self.form(self.plain(x)?, dims)?;

        Ok(self.wrap(v, x.dtype()))
    }

    pub(crate) fn form(&self, v: Val, dims: &[i64]) -> Res<Val> {
        let from = self.ty(v);
        if from.is_vector() {
            return Fault::ty("a vector has no shape to change");
        }

        let count = i64::from(self.emit(|b| b.func().count(from)));
        let open = dims.iter().filter(|&&d| d == -1).count();
        let mut known = dims.iter().filter(|&&d| d != -1);

        // What is left for the open extent.
        let rest = known
            .try_fold(1i64, |n, &d| n.checked_mul(d))
            .filter(|&n| n > 0 && count % n == 0)
            .map(|n| count / n)
            .filter(|&rest| open == 1 || open == 0 && rest == 1);

        let Some(rest) = rest.filter(|_| dims.iter().all(|&d| d >= -1)) else {
            return Fault::value(format!("{count} elements do not have the shape {dims:?}"));
        };

        let dims: Vec<u32> = (dims.iter())
            .map(|&d| if d == -1 { rest } else { d } as u32)
            .collect();
        let ty = self.tile(from.elem(), &dims)?;

        Ok(self.emit(|b| {
            if from.is_scalar() {
                return b.splat(v, ty);
            }
            if from == ty {
                return v;
            }

            b.push(Inst::new(Op::Reshape, ty, &[v]))
        }))
    }

    /// Exchanges the dimensions of a tile. Each number names the old axis that goes there.
    pub fn permute(&self, x: impl Into<Operand>, axes: &[i64]) -> Res<Value> {
        let x = x.into();
        let v = self.plain(x)?;
        let rank = self.extents(v)?.len();
        let order: Res<Vec<usize>> = axes.iter().map(|&k| axis(k, rank)).collect();

        Ok(self.wrap(self.order(v, &order?)?, x.dtype()))
    }

    /// Returns a tile with its dimensions in the opposite order.
    pub fn transpose(&self, x: impl Into<Operand>) -> Res<Value> {
        let x = x.into();
        let v = self.plain(x)?;
        let order: Vec<usize> = (0..self.extents(v)?.len()).rev().collect();

        Ok(self.wrap(self.order(v, &order)?, x.dtype()))
    }

    /// Exchanges dimensions. `order` names the source of each.
    fn order(&self, v: Val, order: &[usize]) -> Res<Val> {
        let dims = self.extents(v)?;
        let mut sorted = order.to_vec();
        sorted.sort_unstable();

        if !sorted.iter().copied().eq(0..dims.len()) {
            return Fault::value(format!(
                "{order:?} does not name each of {} axes once",
                dims.len()
            ));
        }
        if order.is_sorted() {
            return Ok(v);
        }

        let to: Vec<u32> = order.iter().map(|&k| dims[k]).collect();
        let imm = (order.iter().enumerate()).fold(0, |out, (k, &a)| out | (a as u32) << (4 * k));
        let ty = self.tile(self.ty(v).elem(), &to)?;

        Ok(self.emit(|b| b.push(Inst::new(Op::Permute, ty, &[v]).with_imm(imm))))
    }

    // Combinations of elements.

    /// Returns what a combination takes for `x`: sums count Booleans in i32.
    pub(crate) fn counted(&self, x: Operand, op: Arith) -> Res<Value> {
        let dtype = match (op, x.dtype()) {
            (Arith::Add, DType::U1) => DType::I32,
            (_, dtype) => dtype,
        };

        Ok(self.wrap(self.convert(x, dtype)?, dtype))
    }

    /// Combines the elements of a tile along some axes, or all of them, or the lanes of a
    /// vector. The order is unspecified. `op` is one that [`Arith::monoid`] knows, and with
    /// `keep` the axes stay, with one element. The sum of Booleans is their count, in i32.
    pub fn reduce(
        &self,
        x: impl Into<Operand>,
        op: Arith,
        axes: Option<&[i64]>,
        keep: bool,
    ) -> Res<Value> {
        let x = self.counted(x.into(), op)?;

        Ok(self.wrap(self.fold(x.val, x.dtype, op, axes, keep)?, x.dtype))
    }

    fn fold(&self, v: Val, dtype: DType, op: Arith, axes: Option<&[i64]>, keep: bool) -> Res<Val> {
        let ty = self.ty(v);
        let op = op.monoid_for(dtype)?;

        if !ty.is_tile() {
            if axes.is_some() || keep {
                return Fault::ty(format!("{} has no axes", self.describe(ty)));
            }

            return Ok(if ty.is_scalar() {
                v
            } else {
                self.emit(|b| b.reduce(op, v, 1))
            });
        }

        let mut dims: Vec<i64> = self.extents(v)?.into_iter().map(i64::from).collect();
        let all: Vec<i64> = (0..dims.len() as i64).collect();

        let mut set = 0;
        for &k in axes.unwrap_or(&all) {
            let k = axis(k, dims.len())?;
            set |= 1 << k;
            dims[k] = 1;
        }
        if set == 0 {
            return Ok(v);
        }

        let out = self.emit(|b| b.reduce(op, v, set));

        if keep { self.form(out, &dims) } else { Ok(out) }
    }

    /// Returns whether any element is true, along some axes or all, as in
    /// [`reduce`](Self::reduce).
    pub fn any(&self, x: impl Into<Operand>, axes: Option<&[i64]>, keep: bool) -> Res<Value> {
        let v = self.boolean(x.into())?;

        Ok(self.wrap(self.fold(v, DType::U1, Arith::Or, axes, keep)?, DType::U1))
    }

    /// Returns whether all elements are true, along some axes or all, as in
    /// [`reduce`](Self::reduce).
    pub fn all(&self, x: impl Into<Operand>, axes: Option<&[i64]>, keep: bool) -> Res<Value> {
        let v = self.boolean(x.into())?;

        Ok(self.wrap(self.fold(v, DType::U1, Arith::And, axes, keep)?, DType::U1))
    }

    /// Combines each element of a tile with all before it along an axis. Sums count Booleans
    /// in i32.
    pub fn scan(&self, x: impl Into<Operand>, op: Arith, along: i64) -> Res<Value> {
        let x = self.counted(x.into(), op)?;
        let op = op.monoid_for(x.dtype)?;
        let rank = self.extents(x.val)?.len();
        let along = axis(along, rank)?;

        // Only the last dimension can be scanned, so the axis goes there and back.
        let mut order: Vec<usize> = (0..rank).collect();
        order.swap(along, rank - 1);

        let v = self.order(x.val, &order)?;
        let v = self.emit(|b| b.push(Inst::new(Op::Scan, b.ty(v), &[v]).with_sub(op as u8)));

        Ok(self.wrap(self.order(v, &order)?, x.dtype))
    }

    /// Sorts several values at each place: the first result has the least of them there.
    /// NaN stay among them, but at any place.
    pub fn sort(&self, vals: &[Operand]) -> Res<Vec<Value>> {
        if vals.is_empty() {
            return Ok(Vec::new());
        }

        let dtype = self.join(vals)?;
        let list: Res<Vec<Val>> = vals.iter().map(|&x| self.convert(x, dtype)).collect();
        let mut list = list?;
        self.fit(&mut list)?;

        let less = Arith::Lt.pick(dtype)?;
        self.emit(|b| word::sort(b, &mut list, less));

        Ok(list.into_iter().map(|v| self.wrap(v, dtype)).collect())
    }

    // Lanes.

    /// Returns one lane of a vector. A negative number counts from the end.
    pub fn lane(&self, v: impl Into<Operand>, lane: i64) -> Res<Value> {
        let v = v.into();
        let val = self.plain(v)?;
        let ty = self.ty(val);

        if !ty.is_vector() {
            return Fault::ty(format!(
                "{} has no lanes to index: use sum, reshape, permute or yl.select",
                self.describe(ty)
            ));
        }

        let lanes = i64::from(ty.lanes());
        let at = if lane < 0 { lane + lanes } else { lane };
        if at < 0 || at >= lanes {
            return Fault::value(format!("no lane {lane} among {lanes}"));
        }

        Ok(self.wrap(self.emit(|b| b.lane(val, at as u32)), v.dtype()))
    }

    /// Returns a vector and its type.
    pub(crate) fn row(&self, x: Operand) -> Res<(DType, Val)> {
        let v = self.plain(x)?;
        if !self.ty(v).is_vector() {
            return Fault::ty(format!(
                "this needs a vector, as yl.vec(..) gives, not {}",
                self.describe(self.ty(v))
            ));
        }

        Ok((x.dtype(), v))
    }

    /// Appends a function of a vector and a mask with its lanes.
    pub(crate) fn masked(
        &self,
        x: Operand,
        mask: Operand,
        f: fn(&mut Builder, Val, Val) -> Val,
    ) -> Res<Value> {
        let (dtype, x) = self.row(x)?;
        let mask = self.boolean(mask)?;
        let to = self.ty(x).with(Scalar::BOOL);

        if self.ty(mask) != to && !self.ty(mask).is_scalar() {
            return Fault::value("the mask and the vector have different lanes");
        }

        let out = self.emit(|b| {
            let mask = b.broadcast(mask, to);
            f(b, x, mask)
        });

        Ok(self.wrap(out, dtype))
    }

    /// Returns a vector of the lanes of `x` with the given numbers, in this order. Numbers
    /// from the count of lanes on are those of `y`.
    pub fn shuffle(&self, x: impl Into<Operand>, lanes: &[u32], y: Option<Operand>) -> Res<Value> {
        let x = x.into();
        let count = if y.is_some() { 2 } else { 1 };
        let (dtype, [x, y]) = self.unify([x, y.unwrap_or(x)])?;
        let ty = self.ty(x);

        if !ty.is_vector() || self.ty(y) != ty {
            return Fault::ty("this needs vectors with the same number of lanes");
        }

        let count = count * ty.lanes();
        if lanes.is_empty() || lanes.len() > 64 || lanes.iter().any(|&k| k >= count) {
            return Fault::value(format!("1 to 64 numbers from 0 to {}", count - 1));
        }

        Ok(self.wrap(self.emit(|b| word::shuffle(b, x, y, lanes)), dtype))
    }
}

/// Returns the number of an axis, which counts from the end if it is negative.
fn axis(axis: i64, rank: usize) -> Res<usize> {
    let at = if axis < 0 { axis + rank as i64 } else { axis };
    if at < 0 || at >= rank as i64 {
        return Fault::value(format!("there is no axis {axis} among {rank}"));
    }

    Ok(at as usize)
}
