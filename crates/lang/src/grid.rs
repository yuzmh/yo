//! Places in the grid, and the threads of a group.

use yo_yl::{Builder, Flags, Inst, Op, Scalar, Ty, Val};

use crate::{Arith, DType, Fault, Operand, Res, Trace, Value};

impl Trace {
    /// Returns the index of this group along an axis of the grid, from 0 to 2.
    pub fn group_id(&self, axis: u8) -> Res<Value> {
        check_axis(axis)?;

        Ok(self.index(|b| b.group_id(axis)))
    }

    /// Returns the extent of the grid along an axis.
    pub fn grid(&self, axis: u8) -> Res<Value> {
        check_axis(axis)?;

        Ok(self.index(|b| b.grid(axis)))
    }

    /// Returns the tile of `n` indices that this group owns: `group_id(axis) * n` and
    /// following. All groups together have every index below `grid * n` once.
    ///
    /// The launch makes sure that these fit into an i32.
    pub fn range(&self, n: u32, axis: u8) -> Res<Value> {
        check_axis(axis)?;
        if n > i32::MAX as u32 {
            return Fault::value(format!("a group cannot own {n} indices"));
        }

        let ty = self.tile(Scalar::I32, &[n])?;

        Ok(self.owned(axis, n, ty, |b| b.iota(ty)))
    }

    /// Returns `group_id * n + lane`, and has each launch check that it fits.
    fn owned(&self, axis: u8, n: u32, ty: Ty, lane: impl FnOnce(&mut Builder) -> Val) -> Value {
        let mut spans = self.0.spans.get();
        let span = &mut spans[usize::from(axis)];
        *span = (*span).max(n);
        self.0.spans.set(spans);

        self.index(|b| {
            let flags = Flags::NSW | Flags::NUW;
            let group = b.group_id(axis);
            let count = b.int(Ty::I32, i64::from(n));
            let base = b.elem(Op::Mul, &[group, count], flags);
            let base = b.splat(base, ty);
            let lane = lane(b);

            b.elem(Op::Add, &[base, lane], flags)
        })
    }

    fn index(&self, f: impl FnOnce(&mut Builder) -> Val) -> Value {
        self.wrap(self.emit(f), DType::I32)
    }

    // Threads.

    /// Gives the group `threads` threads, which run the rest of the kernel side by side.
    ///
    /// Such a kernel works with scalars and vectors instead of tiles, and tells its
    /// threads apart with [`thread_id`](Self::thread_id). `subgroup` is the number of
    /// threads that [`sub_reduce`](Self::sub_reduce) and [`sub_scan`](Self::sub_scan)
    /// combine. This comes before anything else.
    pub fn group(&self, threads: u32, subgroup: Option<u32>) -> Res<()> {
        // Parameters that are vectors consist of insertions.
        let is_first = self.emit(|b| {
            let f = b.func();
            let free = |v| {
                matches!(f.inst(v).op, Op::Param | Op::Const | Op::Insert) && !f.ty(v).is_tile()
            };

            f.threads == 1 && (0..f.len() as u32).map(Val).all(free)
        });

        if !is_first || self.is_inside() {
            return Fault::value("yl.group comes first, and only once");
        }
        if threads == 0 {
            return Fault::value("a group has at least one thread");
        }
        if subgroup.is_some_and(|s| s == 0 || !threads.is_multiple_of(s)) {
            return Fault::value("the threads of a group make up whole subgroups");
        }

        self.emit(|b| {
            let f = b.func_mut();
            f.threads = threads;
            f.subgroup = subgroup.unwrap_or(0);
        });

        Ok(())
    }

    /// Returns the number of this thread within its group.
    pub fn thread_id(&self) -> Value {
        self.index(thread)
    }

    /// Returns the number of this thread among all of the grid:
    /// `group_id(axis) * threads + thread_id()`.
    pub fn thread_range(&self, axis: u8) -> Res<Value> {
        check_axis(axis)?;
        let n = self.emit(|b| b.func().threads);

        Ok(self.owned(axis, n, Ty::I32, thread))
    }

    /// Returns the number of this subgroup within its group.
    pub fn sub_id(&self) -> Res<Value> {
        let size = self.subgroup()?;

        Ok(self.index(|b| {
            if size == 1 {
                b.int(Ty::I32, 0)
            } else {
                b.push(Inst::new(Op::SubId, Ty::I32, &[]))
            }
        }))
    }

    /// Returns the number of threads of a subgroup.
    fn subgroup(&self) -> Res<u32> {
        match self.emit(|b| (b.func().subgroup, b.func().threads)) {
            (0, 1) => Ok(1),
            (0, _) => Fault::value("give the size of subgroups: yl.group(threads, subgroup=...)"),
            (n, _) => Ok(n),
        }
    }

    /// Combines a scalar over the threads of the subgroup. `op` is one that
    /// [`Arith::monoid`] knows. Sums count Booleans in i32.
    pub fn sub_reduce(&self, x: impl Into<Operand>, op: Arith) -> Res<Value> {
        self.combine(x.into(), op, Op::SubReduce)
    }

    /// Combines a scalar over the threads of the subgroup up to this one. Sums count Booleans
    /// in i32.
    pub fn sub_scan(&self, x: impl Into<Operand>, op: Arith) -> Res<Value> {
        self.combine(x.into(), op, Op::SubScan)
    }

    fn combine(&self, x: Operand, op: Arith, how: Op) -> Res<Value> {
        let x = self.counted(x, op)?;
        let op = op.monoid_for(x.dtype)?;
        let mut v = x.val;

        if self.subgroup()? > 1 {
            v = self.emit(|b| b.push(Inst::new(how, b.ty(v), &[v]).with_sub(op as u8)));
        }

        Ok(self.wrap(v, x.dtype))
    }

    /// Waits until all threads of the group are here, and makes their writes visible to
    /// each other. Kernels on tiles need none.
    pub fn barrier(&self) {
        self.emit(|b| {
            if b.func().threads > 1 {
                b.push(Inst::new(Op::Barrier, Ty::VOID, &[]));
            }
        });
    }
}

fn thread(b: &mut Builder) -> Val {
    if b.func().threads == 1 {
        return b.int(Ty::I32, 0);
    }

    b.push(Inst::new(Op::LocalId, Ty::I32, &[]))
}

fn check_axis(axis: u8) -> Res<()> {
    if axis > 2 {
        return Fault::value(format!("the grid has the axes 0, 1 and 2, not {axis}"));
    }

    Ok(())
}
