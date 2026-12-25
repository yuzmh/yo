//! Typical kernels on tiles, and what they cost once they are optimized.

use Access::{Read, ReadWrite, Write};
use Scalar as S;
use yo_ana::trips;
use yo_device::{Caps, Kind};
use yo_opt::cost;
use yo_yl::{
    Access, Blk, Builder, Class, Flags, Func, Inst, Op, Param, ParamKind, Scalar, Space, Ty, Val,
};

/// How often a loop runs whose bounds are unknown.
const TRIPS: f64 = 16.0;

/// How likely the first arm of a condition is, if the second does something, too.
const LIKELY: f64 = 0.875;

/// What waiting for the group costs, in additions.
const BARRIER: f64 = 40.0;

/// What an access to memory costs, in additions.
const ACCESS: f64 = 4.0;

/// A name, and a kernel on tiles.
pub type Kernel = (&'static str, Func);

/// The estimates for a kernel.
#[derive(Default)]
pub struct Sum {
    pub cost: f64,
    pub loads: f64,
    pub stores: f64,
    pub barriers: f64,
    pub private: u32,
    pub shared: u32,
    pub insts: u32,
}

impl Sum {
    /// Returns the estimates for one thread.
    pub fn new(f: &Func) -> Self {
        let mut out = Self::default();
        out.block(f, Blk::ENTRY, 1.0);

        out
    }

    /// Adds a block that runs `times` times.
    fn block(&mut self, f: &Func, b: Blk, times: f64) {
        for &v in &f.block(b).insts {
            let inst = f.inst(v);
            self.insts += 1;

            match inst.op {
                Op::Loop | Op::Repeat => {
                    let count = match inst.op {
                        Op::Loop => trips(f, v).map(|n| n as f64),
                        _ => None,
                    };
                    let times = times * count.unwrap_or(TRIPS);

                    self.cost += times;
                    self.block(f, inst.body(), times);
                }

                Op::If => {
                    let [then, other] = inst.arms();
                    let is_empty = |b: Blk| f.block(b).insts.len() < 2;

                    let first = match (is_empty(then), is_empty(other)) {
                        (true, _) => 1.0 - LIKELY,
                        (_, true) => 1.0,
                        _ => LIKELY,
                    };

                    self.cost += times;
                    self.block(f, then, times * first);
                    self.block(f, other, times * (1.0 - first).max(1.0 - LIKELY));
                }

                Op::Alloc => {
                    let elem = Scalar::from_code(inst.sub);
                    let bytes = elem.bits() * inst.imm() / 8;

                    if inst.ty.elem().space() == Some(Space::Shared) {
                        self.shared += bytes;
                    } else {
                        self.private += bytes;
                    }
                }

                Op::Barrier => {
                    self.barriers += times;
                    self.cost += times * BARRIER;
                }

                Op::Yield | Op::Assume => {}

                op if op.has(Class::READ) || op.has(Class::WRITE) => {
                    // Lanes that are apart are accessed one by one.
                    let lanes = f64::from(f.ty(f.args(v)[1]).lanes());

                    if op.has(Class::WRITE) {
                        self.stores += times * lanes;
                    }
                    if op.has(Class::READ) {
                        self.loads += times * lanes;
                    }

                    self.cost += times * lanes * ACCESS;
                }

                op => self.cost += times * f64::from(cost(op)),
            }
        }
    }
}

/// A CPU with vectors of 256 bits.
pub fn cpu() -> Caps {
    Caps {
        name: "cpu".into(),
        kind: Kind::Cpu,
        vector_bits: 256,
        max_threads: 1,
        subgroups: (1, 1),
        shared_bytes: 0,
        f16: false,
        f64: true,
        small_ints: true,
        i64: true,
        atomic_f32: true,
        native_math: false,
        tag: String::new(),
    }
}

/// A GPU with subgroups of 32 threads.
pub fn gpu() -> Caps {
    Caps {
        name: "gpu".into(),
        kind: Kind::Gpu,
        vector_bits: 32,
        max_threads: 1024,
        subgroups: (32, 32),
        shared_bytes: 1 << 15,
        f16: true,
        native_math: true,
        ..cpu()
    }
}

/// Everything that a kernel on tiles needs to begin.
struct Draft {
    b: Builder,
}

impl Draft {
    fn new(name: &str) -> Self {
        Self {
            b: Builder::new(name),
        }
    }

    /// Adds a pointer that may alias.
    fn shared(&mut self, name: &str, elem: Scalar, access: Access) -> Val {
        self.b.param(Param::ptr(name, elem, access))
    }

    /// Adds a pointer that leads to its own memory.
    fn ptr(&mut self, name: &str, elem: Scalar, access: Access) -> Val {
        let mut p = Param::ptr(name, elem, access);

        if let ParamKind::Ptr { noalias, align, .. } = &mut p.kind {
            (*noalias, *align) = (true, 64);
        }

        self.b.param(p)
    }

    /// Adds an extent.
    fn extent(&mut self, name: &str) -> Val {
        self.b.param(Param::ranged(name, Scalar::I32, 0, 1 << 24))
    }

    fn int(&mut self, v: i64) -> Val {
        self.b.int(Ty::I32, v)
    }

    fn tile(&mut self, elem: Scalar, dims: &[u32]) -> Ty {
        self.b.tile(elem, dims)
    }

    /// Returns the first index of the part that belongs to a grid point.
    fn start(&mut self, dim: u8, size: u32) -> Val {
        let i = self.b.group_id(dim);
        let size = self.int(i64::from(size));

        self.b.elem(Op::Mul, &[i, size], Flags::NSW)
    }

    /// Returns the consecutive indices from a scalar on.
    fn from(&mut self, start: Val, dims: &[u32]) -> Val {
        let t = self.tile(Scalar::I32, dims);
        let start = self.b.splat(start, t);
        let lane = self.b.iota(t);

        self.b.elem(Op::Add, &[start, lane], Flags::NSW)
    }

    /// Returns the indices of a block in a matrix with the given distance of rows.
    fn block(&mut self, at: [Val; 2], pitch: Val, dims: [u32; 2]) -> Val {
        let t = self.tile(Scalar::I32, &dims);
        let [row, col] = [[dims[0], 1], [1, dims[1]]].map(|d| self.tile(Scalar::I32, &d));
        let (rows, cols) = (self.b.iota(row), self.b.iota(col));

        let (i, j) = (self.b.splat(at[0], row), self.b.splat(at[1], col));
        let i = self.b.elem(Op::Add, &[i, rows], Flags::NSW);
        let j = self.b.elem(Op::Add, &[j, cols], Flags::NSW);

        let pitch = self.b.splat(pitch, row);
        let i = self.b.elem(Op::Mul, &[i, pitch], Flags::NSW);
        let (i, j) = (self.b.broadcast(i, t), self.b.broadcast(j, t));

        self.b.elem(Op::Add, &[i, j], Flags::NSW)
    }

    fn load(&mut self, elem: Scalar, ptr: Val, at: Val) -> Val {
        let ty = self.b.ty(at).with(elem);

        self.b.load(ty, ptr, at)
    }

    fn fast(&mut self, op: Op, args: &[Val]) -> Val {
        self.b.elem(op, args, Flags::FAST)
    }

    /// Combines rows into one column, and repeats it.
    fn rows(&mut self, op: Op, v: Val) -> Val {
        let ty = self.b.ty(v);
        let rows = self.b.func().shape(ty).dims()[0];
        let col = self.tile(ty.elem(), &[rows, 1]);

        let sum = self.b.reduce(op, v, 2);
        self.b.func_mut().inst_mut(sum).flags = Flags::FAST;
        let sum = self.b.push(Inst::new(Op::Reshape, col, &[sum]));

        self.b.broadcast(sum, ty)
    }

    fn done(self) -> Func {
        self.b.finish()
    }
}

/// All kernels.
pub fn kernels() -> Vec<Kernel> {
    vec![
        ("add", add()),
        ("axpy", axpy()),
        ("dot", dot()),
        ("softmax", softmax()),
        ("norm", norm(4, 64)),
        ("matmul", matmul(4, 8)),
        ("gemm", gemm()),
        ("transpose", transpose()),
        ("stencil", stencil()),
        ("histogram", histogram()),
        ("binary", binary()),
        ("nibbles", nibbles()),
        ("bounds", bounds()),
        ("prefix", prefix()),
        ("nested", nested()),
    ]
}

/// `z = x + y`.
fn add() -> Func {
    let mut d = Draft::new("add");
    let x = d.ptr("x", S::F32, Read);
    let y = d.ptr("y", S::F32, Read);
    let z = d.ptr("z", S::F32, Write);

    let start = d.start(0, 256);
    let at = d.from(start, &[256]);
    let (u, v) = (d.load(S::F32, x, at), d.load(S::F32, y, at));
    let w = d.fast(Op::FAdd, &[u, v]);
    d.b.store(z, at, w);

    d.done()
}

/// `y = a * x + y`, where the arrays may overlap.
fn axpy() -> Func {
    let mut d = Draft::new("axpy");
    let x = d.shared("x", S::F32, Read);
    let y = d.shared("y", S::F32, ReadWrite);
    let a = d.b.param(Param::scalar("a", S::F32));

    let start = d.start(0, 256);
    let at = d.from(start, &[256]);
    let (u, v) = (d.load(S::F32, x, at), d.load(S::F32, y, at));
    let ty = d.b.ty(u);
    let a = d.b.splat(a, ty);
    let w = d.fast(Op::Fma, &[a, u, v]);
    d.b.store(y, at, w);

    d.done()
}

/// The sum of products, for blocks of elements whose number is a parameter.
fn dot() -> Func {
    let mut d = Draft::new("dot");
    let x = d.ptr("x", S::F32, Read);
    let y = d.ptr("y", S::F32, Read);
    let out = d.ptr("out", S::F32, Write);
    let n = d.extent("n");

    let i = d.b.group_id(0);
    let base = d.b.elem(Op::Mul, &[i, n], Flags::NSW);
    let bounds = [d.int(0), n, d.int(256)];
    let none = d.b.real(Ty::F32, 0.0);

    let sum = {
        let (open, k, sum) = d.b.open(bounds, &[none]);
        let start = d.b.elem(Op::Add, &[base, k], Flags::NSW);
        let at = d.from(start, &[256]);

        let (u, v) = (d.load(S::F32, x, at), d.load(S::F32, y, at));
        let w = d.fast(Op::FMul, &[u, v]);
        let part = d.b.reduce(Op::FAdd, w, 1);
        d.b.func_mut().inst_mut(part).flags = Flags::FAST;
        let next = d.fast(Op::FAdd, &[sum[0], part]);

        d.b.close(open, &[next])[0]
    };

    d.b.store(out, i, sum);

    d.done()
}

/// Softmax over the rows of a matrix.
fn softmax() -> Func {
    let mut d = Draft::new("softmax");
    let x = d.ptr("x", S::F32, Read);
    let y = d.ptr("y", S::F32, Write);

    let start = d.start(0, 256);
    let at = d.from(start, &[4, 64]);
    let v = d.load(S::F32, x, at);

    let max = d.rows(Op::FMax, v);
    let v = d.fast(Op::FSub, &[v, max]);
    let e = d.fast(Op::Exp, &[v]);
    let sum = d.rows(Op::FAdd, e);
    let out = d.fast(Op::FDiv, &[e, sum]);
    d.b.store(y, at, out);

    d.done()
}

/// Normalizes rows to a mean of 0 and a variance of 1, then scales them.
pub fn norm(rows: u32, cols: u32) -> Func {
    let mut d = Draft::new("norm");
    let x = d.ptr("x", S::F32, Read);
    let scale = d.ptr("scale", S::F32, Read);
    let shift = d.ptr("shift", S::F32, Read);
    let y = d.ptr("y", S::F32, Write);

    let start = d.start(0, rows * cols);
    let at = d.from(start, &[rows, cols]);
    let v = d.load(S::F32, x, at);
    let ty = d.b.ty(v);

    let part = d.b.real(ty, 1.0 / f64::from(cols));
    let sum = d.rows(Op::FAdd, v);
    let mean = d.fast(Op::FMul, &[sum, part]);
    let v = d.fast(Op::FSub, &[v, mean]);

    let square = d.fast(Op::FMul, &[v, v]);
    let sum = d.rows(Op::FAdd, square);
    let eps = d.b.real(ty, 1e-5);
    let var = d.fast(Op::Fma, &[sum, part, eps]);
    let dev = d.fast(Op::Sqrt, &[var]);
    let v = d.fast(Op::FDiv, &[v, dev]);

    // The columns have their own scales.
    let row = d.tile(S::I32, &[1, cols]);
    let col = d.b.iota(row);
    let (g, b) = (d.load(S::F32, scale, col), d.load(S::F32, shift, col));
    let (g, b) = (d.b.broadcast(g, ty), d.b.broadcast(b, ty));
    let out = d.fast(Op::Fma, &[v, g, b]);
    d.b.store(y, at, out);

    d.done()
}

/// A block of a product of matrices, which stays in registers.
pub fn matmul(rows: u32, cols: u32) -> Func {
    let mut d = Draft::new("matmul");
    let a = d.ptr("a", S::F32, Read);
    let b = d.ptr("b", S::F32, Read);
    let c = d.ptr("c", S::F32, Write);
    let n = d.extent("n");

    let (i, j) = (d.start(1, rows), d.start(0, cols));
    let t = d.tile(S::F32, &[rows, cols]);
    let bounds = [d.int(0), n, d.int(1)];
    let none = d.b.real(t, 0.0);

    let (open, k, sum) = d.b.open(bounds, &[none]);
    let left = d.block([i, k], n, [rows, 1]);
    let left = d.load(S::F32, a, left);
    let right = d.block([k, j], n, [1, cols]);
    let right = d.load(S::F32, b, right);
    let (left, right) = (d.b.broadcast(left, t), d.b.broadcast(right, t));
    let next = d.fast(Op::Fma, &[left, right, sum[0]]);
    let out = d.b.close(open, &[next])[0];

    let at = d.block([i, j], n, [rows, cols]);
    d.b.store(c, at, out);

    d.done()
}

/// A product of small matrices, written as a sum over a tile of all products.
fn gemm() -> Func {
    let mut d = Draft::new("gemm");
    let a = d.ptr("a", S::F32, Read);
    let b = d.ptr("b", S::F32, Read);
    let c = d.ptr("c", S::F32, Write);

    let start = d.start(0, 64);
    let at = d.from(start, &[8, 8]);
    let (x, y) = (d.load(S::F32, a, at), d.load(S::F32, b, at));

    let all = d.tile(S::F32, &[8, 8, 8]);
    let (row, col) = (d.tile(S::F32, &[8, 1, 8]), d.tile(S::F32, &[1, 8, 8]));
    let turned = d.tile(S::F32, &[8, 8]);

    let x = d.b.push(Inst::new(Op::Reshape, row, &[x]));
    let y =
        d.b.push(Inst::new(Op::Permute, turned, &[y]).with_imm(0x01));
    let y = d.b.push(Inst::new(Op::Reshape, col, &[y]));
    let (x, y) = (d.b.broadcast(x, all), d.b.broadcast(y, all));

    let xy = d.fast(Op::FMul, &[x, y]);
    let sum = d.b.reduce(Op::FAdd, xy, 4);
    d.b.func_mut().inst_mut(sum).flags = Flags::FAST;
    d.b.store(c, at, sum);

    d.done()
}

/// Exchanges rows and columns of a block.
fn transpose() -> Func {
    let mut d = Draft::new("transpose");
    let x = d.ptr("x", S::F32, Read);
    let y = d.ptr("y", S::F32, Write);
    let (n, m) = (d.extent("n"), d.extent("m"));

    let (i, j) = (d.start(1, 16), d.start(0, 16));
    let from = d.block([i, j], n, [16, 16]);
    let v = d.load(S::F32, x, from);
    let ty = d.b.ty(v);
    let v = d.b.push(Inst::new(Op::Permute, ty, &[v]).with_imm(0x01));
    let to = d.block([j, i], m, [16, 16]);
    d.b.store(y, to, v);

    d.done()
}

/// A weighted sum of each element and its neighbors, with zero outside.
fn stencil() -> Func {
    let mut d = Draft::new("stencil");
    let x = d.ptr("x", S::F32, Read);
    let y = d.ptr("y", S::F32, Write);
    let n = d.extent("n");

    let start = d.start(0, 256);
    let at = d.from(start, &[256]);
    let index = d.b.ty(at);
    let ty = index.with(S::F32);
    let end = d.b.splat(n, index);

    let mut out = d.b.real(ty, 0.0);

    for (by, weight) in [(-1, 0.25), (0, 0.5), (1, 0.25)] {
        let by = d.b.int(index, by);
        let at = d.b.elem(Op::Add, &[at, by], Flags::NSW);
        let mask = d.b.binary(Op::Ult, at, end);
        let v = d.b.load_mask(ty, x, at, mask);
        let weight = d.b.real(ty, weight);

        out = d.fast(Op::Fma, &[v, weight, out]);
    }

    let mask = d.b.binary(Op::Ult, at, end);
    d.b.store_mask(y, at, out, mask);

    d.done()
}

/// Counts how often each byte occurs.
fn histogram() -> Func {
    let mut d = Draft::new("histogram");
    let x = d.ptr("x", S::I8, Read);
    let bins = d.ptr("bins", S::I32, ReadWrite);

    let start = d.start(0, 64);
    let at = d.from(start, &[64]);
    let v = d.load(S::I8, x, at);
    let v = d.b.resize(v, false, S::I32);
    let ty = d.b.ty(v);
    let one = d.b.int(ty, 1);
    let inst = Inst::new(Op::Atomic, ty, &[bins, v, one]).with_sub(Op::Add as u8);
    d.b.push(inst);

    d.done()
}

/// Products of rows and a vector of signs, each in one bit.
fn binary() -> Func {
    let mut d = Draft::new("binary");
    let w = d.ptr("w", S::BOOL, Read);
    let x = d.ptr("x", S::BOOL, Read);
    let y = d.ptr("y", S::I32, Write);

    let i = d.b.group_id(0);
    let start = d.start(0, 1024);
    let bounds = [0, 1024, 256].map(|k| d.int(k));
    let zero = d.int(0);

    let (open, k, sum) = d.b.open(bounds, &[zero]);
    let row = d.b.elem(Op::Add, &[start, k], Flags::NSW);
    let (row, col) = (d.from(row, &[256]), d.from(k, &[256]));
    let (u, v) = (d.load(S::BOOL, w, row), d.load(S::BOOL, x, col));
    let same = d.b.binary(Op::Eq, u, v);
    let ones = d.b.resize(same, false, S::I32);
    let part = d.b.reduce(Op::Add, ones, 1);
    let next = d.b.binary(Op::Add, sum[0], part);
    let sum = d.b.close(open, &[next])[0];

    // Equal signs count 1, others -1.
    let (two, all) = (d.int(2), d.int(1024));
    let sum = d.b.binary(Op::Mul, sum, two);
    let sum = d.b.binary(Op::Sub, sum, all);
    d.b.store(y, i, sum);

    d.done()
}

/// Sums of numbers of four bits.
fn nibbles() -> Func {
    let mut d = Draft::new("nibbles");
    let i4 = S::int(4);
    let x = d.ptr("x", i4, Read);
    let y = d.ptr("y", i4, Read);
    let z = d.ptr("z", i4, Write);

    let start = d.start(0, 256);
    let at = d.from(start, &[256]);
    let (u, v) = (d.load(i4, x, at), d.load(i4, y, at));
    let w = d.b.binary(Op::Add, u, v);
    d.b.store(z, at, w);

    d.done()
}

/// `y = max(x, 0) * a`, with checks of all indices.
fn bounds() -> Func {
    let mut d = Draft::new("bounds");
    let x = d.ptr("x", S::F32, Read);
    let y = d.ptr("y", S::F32, Write);
    let a = d.b.param(Param::scalar("a", S::F32));
    let n = d.extent("n");

    let start = d.start(0, 128);
    let at = d.from(start, &[128]);
    let index = d.b.ty(at);
    let ty = index.with(S::F32);

    let end = d.b.splat(n, index);
    let mask = d.b.binary(Op::Ult, at, end);
    let v = d.b.load_mask(ty, x, at, mask);
    let zero = d.b.real(ty, 0.0);
    let v = d.fast(Op::FMax, &[v, zero]);
    let a = d.b.splat(a, ty);
    let v = d.fast(Op::FMul, &[v, a]);
    d.b.store_mask(y, at, v, mask);

    d.done()
}

/// The sums of all elements up to each, within a block.
fn prefix() -> Func {
    let mut d = Draft::new("prefix");
    let x = d.ptr("x", S::I32, Read);
    let y = d.ptr("y", S::I32, Write);

    let start = d.start(0, 128);
    let at = d.from(start, &[128]);
    let v = d.load(S::I32, x, at);
    let ty = d.b.ty(v);
    let sum =
        d.b.push(Inst::new(Op::Scan, ty, &[v]).with_sub(Op::Add as u8));
    d.b.store(y, at, sum);

    d.done()
}

/// Loops over numbers that read what does not change, choose by a parameter, and keep
/// their sum in memory.
fn nested() -> Func {
    let mut d = Draft::new("nested");
    let x = d.ptr("x", S::F32, Read);
    let gain = d.ptr("gain", S::F32, Read);
    let y = d.ptr("y", S::F32, ReadWrite);
    let mode = d.b.param(Param::scalar("mode", S::BOOL));
    let (n, m) = (d.extent("n"), d.extent("m"));

    let g = d.b.group_id(0);
    let (zero, one) = (d.int(0), d.int(1));
    let (rows, i, _) = d.b.open([zero, n, one], &[]);
    let (cols, j, _) = d.b.open([zero, m, one], &[]);

    let row = d.b.elem(Op::Mul, &[i, m], Flags::NSW);
    let at = d.b.elem(Op::Add, &[row, j], Flags::NSW);
    let v = d.b.load(Ty::F32, x, at);
    let by = d.b.load(Ty::F32, gain, i);

    let v = d.b.branch(
        mode,
        |b| {
            let root = b.elem(Op::Sqrt, &[v], Flags::FAST);
            vec![b.elem(Op::FDiv, &[root, by], Flags::FAST)]
        },
        |b| vec![b.elem(Op::FMul, &[v, by], Flags::FAST)],
    )[0];

    let slot = d.b.elem(Op::Mul, &[g, n], Flags::NSW);
    let slot = d.b.elem(Op::Add, &[slot, i], Flags::NSW);
    let old = d.b.load(Ty::F32, y, slot);
    let new = d.fast(Op::FAdd, &[old, v]);
    d.b.store(y, slot, new);

    d.b.close(cols, &[]);
    d.b.close(rows, &[]);

    d.done()
}
