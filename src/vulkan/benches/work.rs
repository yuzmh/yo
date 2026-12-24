//! How fast kernels run, at both levels of optimization.
//!
//! Each line has the median time of one launch on large inputs, and the bytes that it
//! reads and writes or the operations that it computes in that time.

use std::time::Instant;

use yo_device::{Device, Mem};
use yo_opt::{Level, optimize};
use yo_vulkan::Vulkan;
use yo_yl::{Access, Builder, Flags, Func, Op, Param, ParamKind, Scalar, Ty, Val};

const F32: Scalar = Scalar::F32;
const EXACT: Flags = Flags(Flags::NSW.0 | Flags::NUW.0);

/// Bytes of each large buffer.
const BYTES: usize = 64 << 20;

/// Elements that one group handles.
const TILE: u32 = 1024;

/// A kernel under construction, with the indices that each group owns.
struct Kernel {
    b: Builder,
    ptrs: Vec<Val>,
    t: Ty,
    at: Val,
}

impl Kernel {
    /// Starts a kernel. The last buffer is written, the others are read.
    fn new(name: &str, elems: &[Scalar], tile: u32) -> Self {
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

    fn load(&mut self, k: usize, elem: Scalar) -> Val {
        self.b.load(self.t.with(elem), self.ptrs[k], self.at)
    }

    fn fast(&mut self, op: Op, args: &[Val]) -> Val {
        self.b.elem(op, args, Flags::FAST)
    }

    /// Stores the elements of a tile, or one number for the group.
    fn finish(mut self, v: Val) -> Func {
        let to = *self.ptrs.last().expect("there is an output");
        let at = if self.b.ty(v).is_scalar() {
            self.b.group_id(0)
        } else {
            self.at
        };

        self.b.store(to, at, v);

        self.b.finish()
    }

    fn sum(&mut self, op: Op, v: Val) -> Val {
        let sum = self.b.reduce(op, v, 1);
        if op.has(yo_yl::Class::FLOAT) {
            self.b.func_mut().inst_mut(sum).flags = Flags::FAST;
        }

        sum
    }
}

struct Bench<'a> {
    device: &'a Vulkan,
    mem: [Mem; 3],
}

impl Bench<'_> {
    /// Runs a kernel at both levels. `size` counts what a launch does, in units of
    /// `unit`.
    fn run(&self, name: &str, f: &Func, grid: [u32; 3], size: f64, unit: &str) {
        for level in [Level::None, Level::Full] {
            let (g, _) = match optimize(f, self.device.caps(), level) {
                Ok(out) => out,

                Err(e) => {
                    println!("{name:<20} {level:?}  {e}");
                    continue;
                }
            };

            let code = self.device.compile(&g).unwrap();
            let args: Vec<u64> = (self.mem.iter().rev().take(f.params.len()).rev())
                .map(|m| m.addr)
                .collect();

            // Several launches in one go hide the time to submit them, but leave the
            // desktop a turn in between.
            let batch = |n: u32| {
                let start = Instant::now();
                for _ in 0..n {
                    self.device.launch(&*code, grid, &args).unwrap();
                }

                self.device.sync().unwrap();
                start.elapsed().as_secs_f64() / f64::from(n)
            };

            let first = batch(1).min(batch(1));
            let n = ((0.02 / first) as u32).clamp(1, 60);

            let mut times: Vec<f64> = (0..31).map(|_| batch(n)).collect();
            times.sort_by(f64::total_cmp);
            let time = times[15];

            println!(
                "{name:<20} {level:?}  {:>9.1} us {:>9.1} G{unit}/s",
                time * 1e6,
                size / time / 1e9
            );
        }
    }
}

/// Multiplies blocks of 16 x 16 elements of square matrices.
fn matmul(n: u32) -> Func {
    let mut k = Kernel::new("matmul", &[F32, F32, F32], 256);
    let b = &mut k.b;
    let t = b.tile(Scalar::I32, &[16, 16]);
    let real = t.with(F32);
    let lane = b.iota(t);
    let [sixteen, side] = [16, n].map(|v| b.int(t, i64::from(v)));
    let mut place = |op: Op, dim: u8| {
        let i = b.group_id(dim);
        let size = b.int(Ty::I32, 16);
        let base = b.elem(Op::Mul, &[i, size], EXACT);
        let base = b.splat(base, t);
        let inner = b.binary(op, lane, sixteen);
        b.elem(Op::Add, &[base, inner], EXACT)
    };
    let (row, col) = (place(Op::UDiv, 1), place(Op::URem, 0));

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

fn main() {
    let device = match Vulkan::open(0) {
        Ok(device) => device,
        Err(e) => return println!("skipped, as there is no device: {e}"),
    };

    println!("{}", device.caps().name);

    // Small numbers, as speed must not depend on infinities.
    let data: Vec<u8> = (0..BYTES / 4)
        .flat_map(|k| ((k % 1000) as f32 * 1e-3).to_le_bytes())
        .collect();
    let mem = [(); 3].map(|()| {
        let mem = device.alloc(BYTES).unwrap();
        device.write(mem, 0, &data).unwrap();
        mem
    });
    let bench = Bench {
        device: &device,
        mem,
    };
    let n = (BYTES / 4) as u32;
    let grid = [n / TILE, 1, 1];
    let bytes = |buffers: usize| (buffers * BYTES) as f64;

    // One point of the grid for each element, without tiles.
    let mut b = Builder::new("single");
    let ptrs =
        [Access::Read, Access::Read, Access::Write].map(|a| b.param(Param::ptr("p", F32, a)));
    let i = b.group_id(0);
    let [v, w] = [0, 1].map(|k| b.load(Ty::F32, ptrs[k], i));
    let v = b.binary(Op::FAdd, v, w);
    b.store(ptrs[2], i, v);
    bench.run("add, single", &b.finish(), [n, 1, 1], bytes(3), "B");

    let mut k = Kernel::new("add", &[F32, F32, F32], TILE);
    let (v, w) = (k.load(0, F32), k.load(1, F32));
    let v = k.fast(Op::FAdd, &[v, w]);
    bench.run("add", &k.finish(v), grid, bytes(3), "B");

    let mut k = Kernel::new("divide", &[F32, F32, F32], TILE);
    let (v, w) = (k.load(0, F32), k.load(1, F32));
    let v = k.b.binary(Op::FDiv, v, w);
    bench.run("divide, exact", &k.finish(v), grid, bytes(3), "B");

    let mut k = Kernel::new("sum", &[F32, F32], TILE);
    let v = k.load(0, F32);
    let v = k.sum(Op::FAdd, v);
    bench.run("sum", &k.finish(v), grid, bytes(1), "B");

    let mut k = Kernel::new("dot", &[F32, F32, F32], TILE);
    let (v, w) = (k.load(0, F32), k.load(1, F32));
    let v = k.fast(Op::FMul, &[v, w]);
    let v = k.sum(Op::FAdd, v);
    bench.run("dot", &k.finish(v), grid, bytes(2), "B");

    for flags in [Flags::NONE, Flags::FAST] {
        let mut k = Kernel::new("softmax", &[F32, F32], TILE);
        let v = k.load(0, F32);
        let most = k.sum(Op::FMax, v);
        let most = k.b.splat(most, k.t);
        let v = k.b.elem(Op::FSub, &[v, most], flags);
        let v = k.b.elem(Op::Exp, &[v], flags);
        let sum = k.sum(Op::FAdd, v);
        let sum = k.b.splat(sum, k.t);
        let v = k.b.elem(Op::FDiv, &[v, sum], flags);

        let name = if flags == Flags::NONE {
            "softmax, exact"
        } else {
            "softmax, fast"
        };

        bench.run(name, &k.finish(v), grid, bytes(2), "B");
    }

    // The same bytes hold more elements, so a group handles more of them.
    for (bits, op) in [(1, Op::Xor), (4, Op::Add)] {
        let elem = Scalar::int(bits);
        let tile = 8192 / bits;
        let mut k = Kernel::new("narrow", &[elem, elem, elem], tile);
        let (v, w) = (k.load(0, elem), k.load(1, elem));
        let v = k.b.binary(op, v, w);
        let grid = [(BYTES * 8 / 8192) as u32, 1, 1];
        // Without the pass that packs elements, every one is an atomic.
        let name = format!("{op:?} of {bits} bits");
        bench.run(&name, &k.finish(v), grid, bytes(3), "B");
    }

    let one = Scalar::BOOL;
    let mut k = Kernel::new("count", &[one, Scalar::I32], 8192);
    let v = k.load(0, one);
    let v = k.b.cast(Op::Zext, v, Scalar::I32);
    let v = k.sum(Op::Add, v);
    let grid = [(BYTES * 8 / 8192) as u32, 1, 1];
    bench.run("count ones", &k.finish(v), grid, bytes(1), "B");

    let side = 1024;
    let ops = 2.0 * f64::from(side).powi(3);
    let blocks = side / 16;
    bench.run("matmul", &matmul(side), [blocks, blocks, 1], ops, "FLOP");
}
