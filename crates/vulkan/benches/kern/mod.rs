//! Kernels on tiles that the benchmarks share.

use yo_yl::{Access, Builder, Class, Flags, Func, Op, Param, ParamKind, Scalar, Ty, Val};

pub const F32: Scalar = Scalar::F32;
pub const EXACT: Flags = Flags(Flags::NSW.0 | Flags::NUW.0);

/// A kernel under construction, with the indices that each group owns.
pub struct Kernel {
    pub b: Builder,
    pub ptrs: Vec<Val>,
    pub t: Ty,
    pub at: Val,
}

impl Kernel {
    /// Starts a kernel. The last buffer is written, the others are read.
    pub fn new(name: &str, elems: &[Scalar], tile: u32) -> Self {
        let mut b = Builder::new(name);
        let ptrs = (elems.iter().enumerate())
            .map(|(k, &elem)| {
                let access = if k + 1 == elems.len() {
                    Access::ReadWrite
                } else {
                    Access::Read
                };

                let mut param = Param::ptr("p", elem, access);
                param.kind = ParamKind::Ptr {
                    access,
                    noalias: true,
                    align: 64,
                };
                b.param(param)
            })
            .collect();

        let t = b.tile(Scalar::I32, &[tile]);
        let i = b.group_id(0);
        let size = b.int(Ty::I32, i64::from(tile));

        let base = b.elem(Op::Mul, &[i, size], EXACT);
        let base = b.splat(base, t);

        let lane = b.iota(t);
        let at = b.elem(Op::Add, &[base, lane], EXACT);

        Self { b, ptrs, t, at }
    }

    pub fn load(&mut self, k: usize, elem: Scalar) -> Val {
        self.b.load(self.t.with(elem), self.ptrs[k], self.at)
    }

    pub fn fast(&mut self, op: Op, args: &[Val]) -> Val {
        self.b.elem(op, args, Flags::FAST)
    }

    /// Stores the elements of a tile, or one number for the group.
    pub fn finish(mut self, v: Val) -> Func {
        let to = *self.ptrs.last().expect("there is an output");
        let at = if self.b.ty(v).is_scalar() {
            self.b.group_id(0)
        } else {
            self.at
        };

        self.b.store(to, at, v);

        self.b.finish()
    }

    pub fn sum(&mut self, op: Op, v: Val) -> Val {
        let sum = self.b.reduce(op, v, 1);
        if op.has(Class::FLOAT) {
            self.b.func_mut().inst_mut(sum).flags = Flags::FAST;
        }

        sum
    }
}

/// Multiplies square matrices. Each group computes `tile` rows and columns of the result.
pub fn matmul(n: u32, tile: u32) -> Func {
    let mut k = Kernel::new("matmul", &[F32, F32, F32], tile * tile);
    let b = &mut k.b;
    let t = b.tile(Scalar::I32, &[tile, tile]);
    let real = t.with(F32);
    let side = b.int(t, i64::from(n));

    // The place of the group plus that in the tile, along one dimension.
    let mut place = |dims: [u32; 2], dim: u8| {
        let line = b.tile(Scalar::I32, &dims);
        let inner = b.iota(line);
        let inner = b.broadcast(inner, t);

        let i = b.group_id(dim);
        let size = b.int(Ty::I32, i64::from(tile));
        let base = b.elem(Op::Mul, &[i, size], EXACT);
        let base = b.splat(base, t);
        b.elem(Op::Add, &[base, inner], EXACT)
    };
    let (row, col) = (place([tile, 1], 1), place([1, tile], 0));

    let start = b.elem(Op::Mul, &[row, side], EXACT);
    let zero = b.real(real, 0.0);
    let bounds = [0, n, 1].map(|v| b.int(Ty::I32, i64::from(v)));
    let ptrs = k.ptrs.clone();
    let out = b.for_loop(bounds, &[zero], Flags::NONE, |b, i, acc| {
        let i = b.splat(i, t);
        let at = b.elem(Op::Add, &[start, i], EXACT);
        let x = b.load(real, ptrs[0], at);
        let at = b.elem(Op::Mul, &[i, side], EXACT);
        let at = b.elem(Op::Add, &[at, col], EXACT);
        let y = b.load(real, ptrs[1], at);
        vec![b.elem(Op::Fma, &[x, y, acc[0]], Flags::FAST)]
    });
    let at = b.elem(Op::Add, &[start, col], EXACT);
    b.store(ptrs[2], at, out[0]);

    k.b.finish()
}
