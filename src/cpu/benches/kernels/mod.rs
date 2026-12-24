//! Kernels on tiles that stand for common work, and the memory to run them.

#![allow(dead_code, reason = "each benchmark uses a part of this")]

use std::time::Instant;

use yo_cpu::Cpu;
use yo_device::{Device, Mem};
use yo_yl::{Access, Builder, Flags, Func, Inst, Op, Param, ParamKind, Scalar, Ty, Val};

/// Returns the median nanoseconds of `f`, which runs for about 0.2 seconds.
pub fn median(mut f: impl FnMut()) -> f64 {
    let mut time = || {
        let start = Instant::now();
        f();

        start.elapsed().as_nanos() as f64
    };
    let first = (0..3).map(|_| time()).fold(f64::MAX, f64::min);

    let count = (2e8 / first.max(1.0)).clamp(5.0, 20_001.0) as usize;
    let mut times: Vec<f64> = (0..count).map(|_| time()).collect();
    times.sort_by(f64::total_cmp);

    times[count / 2]
}

/// Reserves memory with small whole numbers of single precision.
pub fn numbers(cpu: &Cpu, count: usize) -> Mem {
    let mem = cpu.alloc(count * 4).unwrap();
    let bytes: Vec<u8> = (0..count)
        .flat_map(|k| ((k * 7 % 13) as f32 / 4.0).to_ne_bytes())
        .collect();
    cpu.write(mem, 0, &bytes).unwrap();

    mem
}

/// A builder whose pointers are unique and aligned.
pub struct Kernel {
    pub b: Builder,
}

impl Kernel {
    pub fn new(name: &str) -> Self {
        Self {
            b: Builder::new(name),
        }
    }

    pub fn ptr(&mut self, name: &str, elem: Scalar, access: Access) -> Val {
        let mut param = Param::ptr(name, elem, access);
        param.kind = ParamKind::Ptr {
            access,
            noalias: true,
            align: 64,
        };

        self.b.param(param)
    }

    /// The elements of a tile that belong to this grid point, out of a flat array.
    pub fn own(&mut self, dims: &[u32]) -> (Ty, Val) {
        let b = &mut self.b;
        let flags = Flags::NSW | Flags::NUW;
        let ty = b.tile(Scalar::I32, dims);
        let i = b.group_id(0);
        let size = b.int(Ty::I32, i64::from(dims.iter().product::<u32>()));
        let base = b.elem(Op::Mul, &[i, size], flags);
        let base = b.splat(base, ty);
        let lane = b.iota(ty);

        (ty, b.elem(Op::Add, &[base, lane], flags))
    }
}

/// `z = x + y` in tiles of `n` elements.
pub fn add(elem: Scalar, op: Op, n: u32) -> Func {
    let mut k = Kernel::new("add");
    let x = k.ptr("x", elem, Access::Read);
    let y = k.ptr("y", elem, Access::Read);
    let z = k.ptr("z", elem, Access::Write);
    let (ty, at) = k.own(&[n]);
    let v = k.b.load(ty.with(elem), x, at);
    let w = k.b.load(ty.with(elem), y, at);
    let v = k.b.binary(op, v, w);
    k.b.store(z, at, v);

    k.b.finish()
}

/// `z = x + y` with one element for each grid point, which leaves vectors to LLVM.
pub fn add_points() -> Func {
    let mut k = Kernel::new("points");
    let x = k.ptr("x", Scalar::F32, Access::Read);
    let y = k.ptr("y", Scalar::F32, Access::Read);
    let z = k.ptr("z", Scalar::F32, Access::Write);
    let i = k.b.group_id(0);
    let v = k.b.load(Ty::F32, x, i);
    let w = k.b.load(Ty::F32, y, i);
    let v = k.b.binary(Op::FAdd, v, w);
    k.b.store(z, i, v);

    k.b.finish()
}

/// Sums of `n` elements each, of `x` or of `x * y`.
pub fn sum(n: u32, dot: bool) -> Func {
    let mut k = Kernel::new("sum");
    let x = k.ptr("x", Scalar::F32, Access::Read);
    let y = k.ptr("y", Scalar::F32, Access::Read);
    let z = k.ptr("z", Scalar::F32, Access::Write);
    let (ty, at) = k.own(&[n]);
    let b = &mut k.b;
    let mut v = b.load(ty.with(Scalar::F32), x, at);
    if dot {
        let w = b.load(ty.with(Scalar::F32), y, at);
        v = b.elem(Op::FMul, &[v, w], Flags::CONTRACT);
    }
    let v = b.reduce(Op::FAdd, v, 1);
    b.func_mut().inst_mut(v).flags = Flags::CONTRACT | Flags::REASSOC;
    let i = b.group_id(0);
    b.store(z, i, v);

    k.b.finish()
}

/// The sum of narrow elements without sign.
pub fn count(bits: u32, n: u32) -> Func {
    let mut k = Kernel::new("count");
    let x = k.ptr("x", Scalar::int(bits), Access::Read);
    let z = k.ptr("z", Scalar::I32, Access::Write);
    let (ty, at) = k.own(&[n]);
    let b = &mut k.b;
    let v = b.load(ty.with(Scalar::int(bits)), x, at);
    let v = b.cast(Op::Zext, v, Scalar::I32);
    let v = b.reduce(Op::Add, v, 1);
    let i = b.group_id(0);
    b.store(z, i, v);

    k.b.finish()
}

/// The softmax of rows of `n` elements.
pub fn softmax(n: u32) -> Func {
    let mut k = Kernel::new("softmax");
    let x = k.ptr("x", Scalar::F32, Access::Read);
    let z = k.ptr("z", Scalar::F32, Access::Write);
    let (ty, at) = k.own(&[n]);
    let ty = ty.with(Scalar::F32);
    let b = &mut k.b;
    let v = b.load(ty, x, at);
    let most = b.reduce(Op::FMax, v, 1);
    let most = b.splat(most, ty);
    let v = b.binary(Op::FSub, v, most);
    let v = b.unary(Op::Exp, v);
    let all = b.reduce(Op::FAdd, v, 1);
    let one = b.real(Ty::F32, 1.0);
    let part = b.binary(Op::FDiv, one, all);
    let part = b.splat(part, ty);
    let v = b.binary(Op::FMul, v, part);
    b.store(z, at, v);

    k.b.finish()
}

/// The sums of products of bytes with a sign, `n` for each grid point.
pub fn dot8(n: u32) -> Func {
    let mut k = Kernel::new("dot8");
    let x = k.ptr("x", Scalar::I8, Access::Read);
    let y = k.ptr("y", Scalar::I8, Access::Read);
    let z = k.ptr("z", Scalar::I32, Access::Write);
    let (ty, at) = k.own(&[n]);
    let b = &mut k.b;

    let [v, w] = [x, y].map(|ptr| {
        let v = b.load(ty.with(Scalar::I8), ptr, at);
        b.cast(Op::Sext, v, Scalar::I32)
    });
    let v = b.binary(Op::Mul, v, w);
    let v = b.reduce(Op::Add, v, 1);
    let i = b.group_id(0);
    b.store(z, i, v);

    k.b.finish()
}

/// Blocks of a product, whose factors are packed in panels: `rows` of `x` and `cols` of
/// `y` for each of `n` steps.
pub fn matmul(rows: u32, cols: u32, n: u32) -> Func {
    let mut k = Kernel::new("matmul");
    let x = k.ptr("x", Scalar::F32, Access::Read);
    let y = k.ptr("y", Scalar::F32, Access::Read);
    let z = k.ptr("z", Scalar::F32, Access::Write);
    let (ty, at) = k.own(&[rows, cols]);
    let flags = Flags::NSW | Flags::NUW;

    let b = &mut k.b;
    let [col, row] = [[rows, 1], [1, cols]].map(|dims| b.tile(Scalar::I32, &dims));
    let real = ty.with(Scalar::F32);
    let init = b.bits(real, 0);
    let bounds = [0, i64::from(n), 1].map(|c| b.int(Ty::I32, c));

    let out = b.for_loop(bounds, &[init], Flags::NONE, |b, step, c| {
        let [v, w] = [(x, col, rows), (y, row, cols)].map(|(ptr, part, width)| {
            let width = b.int(Ty::I32, i64::from(width));
            let base = b.elem(Op::Mul, &[step, width], flags);
            let base = b.splat(base, part);
            let lane = b.iota(part);
            let at = b.elem(Op::Add, &[base, lane], flags);
            let v = b.load(part.with(Scalar::F32), ptr, at);
            b.push(Inst::new(Op::Broadcast, real, &[v]))
        });
        vec![b.elem(Op::Fma, &[v, w, c[0]], Flags::NONE)]
    });
    b.store(z, at, out[0]);

    k.b.finish()
}
