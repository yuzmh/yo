//! Construction of kernels.

use std::mem;

use crate::{Blk, Class, Flags, Func, Inst, Op, Param, Scalar, Shape, Space, Ty, Val};

/// Appends instructions to a kernel.
///
/// Methods panic if operand types do not fit, since that is a mistake of
/// the compiler. Interfaces for users check their input first.
#[derive(Debug)]
pub struct Builder {
    func: Func,

    /// The current block, which grows at its end.
    at: Blk,
}

/// A loop whose body is not complete.
#[derive(Debug)]
#[must_use = "a loop has to be closed"]
pub struct Open {
    /// The block that the loop stands in.
    outer: Blk,

    /// The body.
    inner: Blk,

    /// The bounds, the step and the initial values.
    args: Vec<Val>,
}

/// The kernel and the place in it.
impl Builder {
    /// Starts a kernel.
    pub fn new(name: &str) -> Self {
        Self::on(Func::new(name), Blk::ENTRY)
    }

    /// Goes on at the end of a block.
    pub fn on(func: Func, at: Blk) -> Self {
        Self { func, at }
    }

    /// Adds a parameter. Parameters come before anything else.
    pub fn param(&mut self, param: Param) -> Val {
        self.func.add_param(param)
    }

    /// Returns the kernel.
    pub fn finish(self) -> Func {
        self.func
    }

    /// Returns the kernel under construction.
    pub fn func(&self) -> &Func {
        &self.func
    }

    /// Returns the kernel under construction to change it.
    pub fn func_mut(&mut self) -> &mut Func {
        &mut self.func
    }

    /// Returns the current block.
    pub fn block(&self) -> Blk {
        self.at
    }

    /// Goes to the end of a block, and returns the one before.
    pub fn enter(&mut self, at: Blk) -> Blk {
        mem::replace(&mut self.at, at)
    }

    /// Returns the type of a value.
    pub fn ty(&self, v: Val) -> Ty {
        self.func.ty(v)
    }

    fn types(&self, vals: &[Val]) -> Vec<Ty> {
        vals.iter().map(|&v| self.ty(v)).collect()
    }

    /// Appends an instruction.
    pub fn push(&mut self, inst: Inst) -> Val {
        self.func.push(self.at, inst)
    }
}

/// Constants and operations on elements.
impl Builder {
    /// Returns a constant with the given bits in every element.
    pub fn bits(&mut self, ty: Ty, bits: u64) -> Val {
        self.func.constant(ty, bits)
    }

    /// Returns an integer constant.
    pub fn int(&mut self, ty: Ty, v: i64) -> Val {
        assert!(ty.elem().is_int(), "{ty:?} is not an integer");

        self.bits(ty, v as u64)
    }

    /// Returns a floating-point constant, rounded to its type.
    pub fn real(&mut self, ty: Ty, v: f64) -> Val {
        assert!(ty.elem().is_float(), "{ty:?} is not a floating-point type");

        self.bits(ty, ty.elem().round(v))
    }

    /// Appends an operation that works on each element. Comparisons give Booleans.
    #[track_caller]
    pub fn elem(&mut self, op: Op, args: &[Val], flags: Flags) -> Val {
        assert!(op.has(Class::ELEM) && !op.has(Class::CAST) && args.len() == op.arity());

        let ty = self.ty(args[args.len() - 1]);

        // The condition of `select` is Boolean, whatever the choices are.
        let first = usize::from(op == Op::Select);

        for &a in &args[first..] {
            let other = self.ty(a);
            assert!(other == ty, "{op:?} of {other:?} and {ty:?}");
        }

        let out = if op.has(Class::CMP) {
            ty.with(Scalar::BOOL)
        } else {
            ty
        };

        self.push(Inst::new(op, out, args).with_flags(flags))
    }

    /// Appends an operation whose second operand is a constant.
    pub fn with(&mut self, op: Op, x: Val, c: i64) -> Val {
        let c = self.int(self.ty(x), c);

        self.binary(op, x, c)
    }

    /// Appends an operation on two operands.
    #[track_caller]
    pub fn binary(&mut self, op: Op, a: Val, b: Val) -> Val {
        self.elem(op, &[a, b], Flags::NONE)
    }

    /// Appends an operation on one operand.
    #[track_caller]
    pub fn unary(&mut self, op: Op, a: Val) -> Val {
        self.elem(op, &[a], Flags::NONE)
    }

    /// Appends a choice between two values.
    #[track_caller]
    pub fn select(&mut self, cond: Val, a: Val, b: Val) -> Val {
        self.elem(Op::Select, &[cond, a, b], Flags::NONE)
    }

    /// Appends a conversion of the elements. Does nothing if they have the type.
    pub fn cast(&mut self, op: Op, v: Val, to: Scalar) -> Val {
        assert!(op.has(Class::CAST), "{op:?} is no conversion");

        let ty = self.ty(v);

        if ty.elem() == to {
            return v;
        }

        self.push(Inst::new(op, ty.with(to), &[v]))
    }

    /// Converts an integer to another width.
    pub fn resize(&mut self, v: Val, signed: bool, to: Scalar) -> Val {
        let narrower = self.ty(v).elem().bits() > to.bits();

        let op = match (narrower, signed) {
            (true, _) => Op::Trunc,
            (false, true) => Op::Sext,
            (false, false) => Op::Zext,
        };

        self.cast(op, v, to)
    }
}

/// Vectors and tiles.
impl Builder {
    /// Returns the type of tiles of a shape.
    pub fn tile(&mut self, elem: Scalar, dims: &[u32]) -> Ty {
        let shape = Shape::new(dims).expect("the shape is valid");

        Ty::tile(elem, self.func.add_shape(shape))
    }

    /// Gives every element of a tile or vector type the value of a scalar. The
    /// elements have the type of the scalar.
    pub fn splat(&mut self, v: Val, ty: Ty) -> Val {
        assert!(self.ty(v).is_scalar(), "only scalars have one value");

        if ty.is_scalar() {
            return v;
        }

        let ty = ty.with(self.ty(v).elem());

        if let Some(bits) = self.func.bits(v) {
            return self.bits(ty, bits);
        }

        self.push(Inst::new(Op::Splat, ty, &[v]))
    }

    /// Repeats a scalar or a tile so that it has the shape of `ty`.
    pub fn broadcast(&mut self, v: Val, ty: Ty) -> Val {
        let from = self.ty(v);

        if from.fits(ty) {
            return v;
        }

        if from.is_scalar() {
            return self.splat(v, ty);
        }

        let ty = ty.with(from.elem());

        if let Some(bits) = self.func.bits(v) {
            return self.bits(ty, bits);
        }

        self.push(Inst::new(Op::Broadcast, ty, &[v]))
    }

    /// Returns the lane of a vector that each element of an index names.
    pub fn lookup(&mut self, table: Val, index: Val) -> Val {
        let ty = self.ty(index).with(self.ty(table).elem());

        self.push(Inst::new(Op::Lookup, ty, &[table, index]))
    }

    /// Moves the lanes where a mask is true to the front, before zeros.
    pub fn compress(&mut self, v: Val, mask: Val) -> Val {
        self.push(Inst::new(Op::Compress, self.ty(v), &[v, mask]))
    }

    /// Returns one lane, or a scalar itself.
    pub fn lane(&mut self, v: Val, k: u32) -> Val {
        let ty = self.ty(v);

        if ty.is_scalar() {
            return v;
        }

        self.push(Inst::new(Op::Extract, Ty::scalar(ty.elem()), &[v]).with_imm(k))
    }

    /// Returns a vector of scalars of one type.
    pub fn vector(&mut self, lanes: &[Val]) -> Val {
        let ty = Ty::vector(self.ty(lanes[0]).elem(), lanes.len() as u32);
        let none = self.bits(ty, 0);

        (lanes.iter().zip(0..)).fold(none, |out, (&v, k)| {
            self.push(Inst::new(Op::Insert, ty, &[out, v]).with_imm(k))
        })
    }

    /// Combines the dimensions of a tile in the bit set `axes`, or all lanes of a
    /// vector.
    pub fn reduce(&mut self, op: Op, v: Val, axes: u32) -> Val {
        assert!(op.is_monoid(), "{op:?} cannot reduce");

        let from = self.ty(v);
        let dims = self.func.shape(from).dims();

        let kept: Vec<u32> = (0..dims.len())
            .filter(|k| axes >> k & 1 == 0)
            .map(|k| dims[k])
            .collect();

        let ty = if kept.is_empty() {
            Ty::scalar(from.elem())
        } else {
            self.tile(from.elem(), &kept)
        };

        let inst = Inst::new(Op::Reduce, ty, &[v])
            .with_sub(op as u8)
            .with_imm(axes);

        self.push(inst)
    }

    /// Returns the index of each element or lane.
    pub fn iota(&mut self, ty: Ty) -> Val {
        self.push(Inst::new(Op::Iota, ty, &[]))
    }
}

/// The grid and memory.
impl Builder {
    /// Returns the index of the grid point.
    pub fn group_id(&mut self, dim: u8) -> Val {
        self.push(Inst::new(Op::GroupId, Ty::I32, &[]).with_sub(dim))
    }

    /// Returns the extent of the grid.
    pub fn grid(&mut self, dim: u8) -> Val {
        self.push(Inst::new(Op::Grid, Ty::I32, &[]).with_sub(dim))
    }

    /// Reserves memory of the group or thread.
    pub fn alloc(&mut self, space: Space, elem: Scalar, count: u32) -> Val {
        let ty = Ty::scalar(Scalar::ptr(space));

        let inst = Inst::new(Op::Alloc, ty, &[])
            .with_sub(elem.code())
            .with_imm(count);

        self.push(inst)
    }

    /// Reads elements.
    pub fn load(&mut self, ty: Ty, ptr: Val, idx: Val) -> Val {
        self.push(Inst::new(Op::Load, ty, &[ptr, idx]))
    }

    /// Reads elements where a mask is true, and gives zero elsewhere.
    pub fn load_mask(&mut self, ty: Ty, ptr: Val, idx: Val, mask: Val) -> Val {
        self.push(Inst::new(Op::LoadMask, ty, &[ptr, idx, mask]))
    }

    /// Writes elements.
    pub fn store(&mut self, ptr: Val, idx: Val, v: Val) {
        self.push(Inst::new(Op::Store, Ty::VOID, &[ptr, idx, v]));
    }

    /// Writes elements where a mask is true.
    pub fn store_mask(&mut self, ptr: Val, idx: Val, v: Val, mask: Val) {
        let args = [ptr, idx, v, mask];
        let inst = self.func.make(Op::StoreMask, Ty::VOID, &args);

        self.push(inst);
    }
}

/// Loops and conditions.
impl Builder {
    /// Ends the current block.
    pub fn ret(&mut self, args: &[Val]) {
        let inst = self.func.make(Op::Yield, Ty::VOID, args);

        self.push(inst);
    }

    /// Appends a counted loop. `body` gets the counter and the carried values, and
    /// returns their next values. Returns the final ones.
    ///
    /// ```
    /// use yo_yl::{Builder, Flags, Op, Ty};
    ///
    /// let mut b = Builder::new("sum");
    /// let bounds = [0, 10, 1].map(|v| b.int(Ty::I32, v));
    ///
    /// // The sum of the numbers from 0 to 9.
    /// let sum = b.for_loop(bounds, &[bounds[0]], Flags::NONE, |b, i, sum| {
    ///     vec![b.binary(Op::Add, sum[0], i)]
    /// });
    /// # assert_eq!(b.ty(sum[0]), Ty::I32);
    /// ```
    pub fn for_loop(
        &mut self,
        bounds: [Val; 3],
        init: &[Val],
        flags: Flags,
        body: impl FnOnce(&mut Self, Val, &[Val]) -> Vec<Val>,
    ) -> Vec<Val> {
        let (open, counter, carried) = self.open(bounds, init);
        let next = body(self, counter, &carried);

        self.end(open, &next, flags)
    }

    /// Starts a counted loop whose body follows in the current block. `bounds` are
    /// the first value, the exclusive end and the step. Returns the counter and the
    /// carried values. [`close`](Self::close) ends it.
    pub fn open(&mut self, bounds: [Val; 3], init: &[Val]) -> (Open, Val, Vec<Val>) {
        let mut types = vec![self.ty(bounds[0])];
        types.extend(init.iter().map(|&v| self.ty(v)));

        let inner = self.func.add_block(&types);
        let mut params = self.func.block(inner).params();
        let counter = params.next().expect("a loop has a counter");

        let open = Open {
            outer: self.enter(inner),
            inner,
            args: [&bounds, init].concat(),
        };

        (open, counter, params.collect())
    }

    /// Ends a loop, and returns the final values of what it carries.
    pub fn close(&mut self, open: Open, next: &[Val]) -> Vec<Val> {
        self.end(open, next, Flags::NONE)
    }

    /// Does what [`close`](Self::close) does, and gives the loop flags.
    pub fn end(&mut self, open: Open, next: &[Val], flags: Flags) -> Vec<Val> {
        let Open { outer, inner, args } = open;
        let types = self.types(&args[3..]);

        self.ret(next);
        self.enter(outer);

        let v = self
            .func
            .push_flow(outer, Op::Loop, &args, &[inner], &types);
        self.func.inst_mut(v).flags = flags;

        self.func.results(v).collect()
    }

    /// Appends a loop that runs `body` until its first result is false.
    pub fn repeat(
        &mut self,
        init: &[Val],
        body: impl FnOnce(&mut Self, &[Val]) -> (Val, Vec<Val>),
    ) -> Vec<Val> {
        let types = self.types(init);
        let inner = self.func.add_block(&types);
        let params: Vec<Val> = self.func.block(inner).params().collect();

        let outer = self.enter(inner);
        let (cond, mut next) = body(self, &params);
        next.insert(0, cond);
        self.ret(&next);
        self.enter(outer);

        let v = self
            .func
            .push_flow(outer, Op::Repeat, init, &[inner], &types);

        self.func.results(v).collect()
    }

    /// Appends a condition. Both arms return as many values of the same types.
    pub fn branch(
        &mut self,
        cond: Val,
        then: impl FnOnce(&mut Self) -> Vec<Val>,
        other: impl FnOnce(&mut Self) -> Vec<Val>,
    ) -> Vec<Val> {
        let arms = [self.func.add_block(&[]), self.func.add_block(&[])];

        let outer = self.enter(arms[0]);
        let first = then(self);
        self.ret(&first);

        self.enter(arms[1]);
        let second = other(self);
        self.ret(&second);

        self.enter(outer);

        let types = self.types(&first);
        let v = self.func.push_flow(outer, Op::If, &[cond], &arms, &types);

        self.func.results(v).collect()
    }
}
