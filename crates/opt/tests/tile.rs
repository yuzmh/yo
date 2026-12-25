//! Tiles split over lanes and threads, against the interpretation of whole tiles.

#[allow(dead_code, reason = "only the numbers are used here")]
mod rand;

use std::collections::HashMap;

use rand::Rng;
use yo_device::{Caps, Kind, Result};
use yo_opt::{Level, distribute, optimize, simp, version};
use yo_yl::{
    Access, Arg, Blk, Builder, Class, Flags, Func, Inst, Machine, Op, Param, ParamKind, Scalar,
    Space, Ty, Val, eval, verify,
};

fn cpu(bits: u32) -> Caps {
    Caps {
        name: "test".into(),
        kind: Kind::Cpu,
        vector_bits: bits,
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

fn gpu(subgroup: u32, threads: u32) -> Caps {
    Caps {
        kind: Kind::Gpu,
        max_threads: threads,
        subgroups: (subgroup, subgroup),
        shared_bytes: 1 << 16,
        ..cpu(32)
    }
}

/// Returns devices whose groups are smaller than a tile, as large, or larger. The group of
/// 32 threads is one subgroup, and the others have several or none.
fn groups() -> [Caps; 6] {
    [(1, 8), (4, 256), (32, 1), (32, 32), (32, 64), (32, 256)]
        .map(|(subgroup, threads)| gpu(subgroup, threads))
}

fn permute(b: &mut Builder, v: Val, order: &[u32]) -> Val {
    let ty = b.ty(v);
    let dims = b.func().shape(ty).dims().to_vec();
    let to: Vec<u32> = order.iter().map(|&k| dims[k as usize]).collect();
    let to = b.tile(ty.elem(), &to);

    let axes = order.iter().enumerate();
    let imm = axes.fold(0, |c, (k, a)| c | a << (4 * k));

    b.push(Inst::new(Op::Permute, to, &[v]).with_imm(imm))
}

/// A kernel on tiles of two dimensions, with everything that moves elements.
fn random(seed: u64) -> (Func, u32) {
    let mut rng = Rng(seed * 0x9E37_79B9_7F4A + 11);
    let mut b = Builder::new("tiles");

    let rows = rng.pick(&[1, 2, 3, 4, 8]);
    let cols = rng.pick(&[1, 2, 5, 8, 11, 16, 40, 64]);
    let n = rows * cols;

    let mut x = Param::ptr("x", Scalar::I32, Access::Read);
    let mut y = Param::ptr("y", Scalar::I32, Access::ReadWrite);
    let unique = rng.below(2) == 0;

    for p in [&mut x, &mut y] {
        if let ParamKind::Ptr { noalias, .. } = &mut p.kind {
            *noalias = unique;
        }
    }

    let (x, y) = (b.param(x), b.param(y));
    let t = b.tile(Scalar::I32, &[rows, cols]);

    // Each point has its own elements.
    let i = b.group_id(0);
    let size = b.int(Ty::I32, i64::from(n));
    let start = b.binary(Op::Mul, i, size);
    let base = b.splat(start, t);
    let lane = b.iota(t);
    let at = b.binary(Op::Add, base, lane);

    // The row backwards, and an order in which several elements may share a place.
    let last = b.int(t, i64::from(n) - 1);
    let back = b.binary(Op::Sub, last, lane);
    let back = b.binary(Op::Add, base, back);

    let first = b.load(t, x, at);
    let mut vals = vec![lane, first];

    for _ in 0..2 + rng.below(9) {
        let v = rng.pick(&vals);
        let w = rng.pick(&vals);

        let new = match rng.below(17) {
            0 => {
                let s = b.reduce(rng.pick(&[Op::Add, Op::Xor, Op::SMax]), v, 3);
                b.splat(s, t)
            }

            1 => {
                let r = b.reduce(rng.pick(&[Op::Add, Op::UMin]), v, 1);
                b.broadcast(r, t)
            }

            2 => {
                let col = b.tile(Scalar::I32, &[rows, 1]);
                let r = b.reduce(Op::Add, v, 2);
                let r = b.push(Inst::new(Op::Reshape, col, &[r]));
                b.broadcast(r, t)
            }

            3 => {
                let p = permute(&mut b, v, &[1, 0]);
                b.push(Inst::new(Op::Reshape, t, &[p]))
            }

            4 => b.push(Inst::new(Op::Scan, t, &[v]).with_sub(Op::Add as u8)),

            5 => {
                b.store(y, at, v);
                b.load(t, y, at)
            }

            6 => b.load(t, rng.pick(&[x, y]), back),

            7 => {
                let c = b.binary(Op::Slt, v, w);
                let z = b.load_mask(t, x, at, c);
                b.select(c, z, v)
            }

            8 => {
                let [lo, hi, step] = [0, 3, 1].map(|k| b.int(Ty::I32, k));

                b.for_loop([lo, hi, step], &[v], Flags::NONE, |b, k, c| {
                    let k = b.splat(k, t);
                    let s = b.binary(Op::Mul, c[0], w);

                    vec![b.binary(Op::Add, s, k)]
                })[0]
            }

            9 => {
                let s = b.reduce(Op::Add, v, 3);
                let zero = b.int(Ty::I32, 0);
                let c = b.binary(Op::Slt, s, zero);

                b.branch(c, |_| vec![w], |b| vec![b.binary(Op::Xor, v, w)])[0]
            }

            10 => {
                // Memory in a loop, whose accesses may meet those of other iterations.
                let bounds = [0, rng.pick(&[1, 2, 3]), 1].map(|k| b.int(Ty::I32, k));
                let from = rng.pick(&[x, y]);
                let [read, write] = [0; 2].map(|_| rng.pick(&[at, back]));
                let writes = rng.below(3) > 0;

                b.for_loop(bounds, &[v], Flags::NONE, |b, k, c| {
                    let u = b.load(t, from, read);
                    let k = b.splat(k, t);
                    let s = b.binary(Op::Add, u, k);
                    let s = b.binary(Op::Xor, s, w);

                    if writes {
                        b.store(y, write, s);
                    }

                    vec![b.binary(Op::Add, c[0], s)]
                })[0]
            }

            11 => {
                // Several elements add to the same place, once or in each iteration.
                let half = b.int(t, i64::from(n.div_ceil(2)));
                let to = b.binary(Op::URem, lane, half);
                let to = b.binary(Op::Add, base, to);
                let bounds = [0, rng.pick(&[1, 2, 3]), 1].map(|k| b.int(Ty::I32, k));

                b.for_loop(bounds, &[], Flags::NONE, |b, _, _| {
                    let add = Inst::new(Op::Atomic, t, &[y, to, v]);
                    b.push(add.with_sub(Op::Add as u8));

                    vec![]
                });

                w
            }

            12 => {
                // One element of each row or column, from memory.
                let dims = rng.pick(&[[rows, 1], [1, cols]]);
                let side = b.tile(Scalar::I32, &dims);
                let base = b.splat(start, side);
                let lane = b.iota(side);
                let at = b.binary(Op::Add, base, lane);
                let u = b.load(side, rng.pick(&[x, y]), at);
                let u = b.broadcast(u, t);

                b.binary(Op::Add, u, v)
            }

            13 => {
                // A sum over a third dimension, which is the outer or the inner one.
                let inner = rng.below(2) == 0;
                let (dims, one) = if inner {
                    ([rows, cols, 3], [rows, cols, 1])
                } else {
                    ([3, rows, cols], [1, rows, cols])
                };
                let (all, one) = (b.tile(Scalar::I32, &dims), b.tile(Scalar::I32, &one));

                let u = b.push(Inst::new(Op::Reshape, one, &[v]));
                let u = b.broadcast(u, all);
                let k = b.iota(all);
                let p = b.binary(Op::Mul, u, k);

                b.reduce(Op::Add, p, if inner { 4 } else { 1 })
            }

            14 => {
                // Elements along memory, whose iterations a thread may join. Some of them
                // are left over, and some elements serve a whole row or column.
                let bounds = [0, rng.pick(&[8, 11, 12]), 1].map(|k| b.int(Ty::I32, k));
                let dims = rng.pick(&[[rows, cols], [rows, 1], [1, cols]]);
                let side = b.tile(Scalar::I32, &dims);
                let base = b.splat(start, side);
                let lane = b.iota(side);

                b.for_loop(bounds, &[v], Flags::NONE, |b, k, c| {
                    let k = b.splat(k, side);
                    let at = b.binary(Op::Add, base, lane);
                    let at = b.binary(Op::Add, at, k);
                    let u = b.load(side, x, at);
                    let u = b.broadcast(u, t);
                    let p = b.binary(Op::Mul, u, w);

                    vec![b.binary(Op::Add, c[0], p)]
                })[0]
            }

            k => b.binary([Op::Add, Op::Mul][k - 15], v, w),
        };
        vals.push(new);
    }

    let out = *vals.last().unwrap();
    b.store(y, at, out);

    (b.finish(), n)
}

/// Returns what the memory behind `x` and `y` holds at first: the elements of three
/// points, and some that loops reach behind them.
fn buffers(n: u32) -> Vec<Vec<u8>> {
    let bytes = ((n * 3 + 16) * 4) as usize;
    let mut rng = Rng(5);

    let x = (0..bytes).map(|_| rng.below(256) as u8).collect();
    let y = vec![7; bytes];

    vec![x, y]
}

/// Runs a kernel for three points, and returns the memory behind `y`.
fn run(f: &Func, n: u32) -> Vec<u8> {
    let mut m = Machine::new(buffers(n));

    m.run(f, [3, 1, 1], &[Arg::Mem(0, 0), Arg::Mem(1, 0)])
        .unwrap_or_else(|e| panic!("{e}\n{f}"));

    m.mem.remove(1)
}

/// Runs the threads of a group in step, for kernels on numbers of 32 bits.
///
/// It fails if two threads touch an element without a barrier between them, and one of
/// them writes. All threads have to take the same way through loops and conditions,
/// except that a condition may leave some out.
struct Group<'f> {
    f: &'f Func,

    /// The value of each thread.
    vals: Vec<Vec<u64>>,

    /// The elements behind each pointer.
    mem: HashMap<Val, Vec<Cell>>,

    /// The number of the grid point.
    point: u64,

    /// Whether something reads each value.
    used: Vec<bool>,
}

/// An element in memory, and who touched it since the last barrier.
#[derive(Clone, Default)]
struct Cell {
    bits: u64,
    readers: Vec<usize>,
    writers: Vec<usize>,

    /// The operation, if there were only atomic ones without a use of the old element.
    /// They need no order.
    blend: Option<Op>,
}

impl Cell {
    /// Forgets who touched it.
    fn settle(&mut self) {
        self.readers.clear();
        self.writers.clear();
        self.blend = None;
    }
}

impl Group<'_> {
    /// Runs the threads in `on` through a block, and returns what it gives.
    fn block(&mut self, b: Blk, on: &[usize]) -> Vec<Vec<u64>> {
        let f = self.f;

        for &v in &f.block(b).insts {
            let inst = f.inst(v);

            if inst.op == Op::Yield {
                return self.all(f.args(v));
            }

            if inst.op.has(Class::FLOW) {
                let out = self.flow(v, on);

                for (r, new) in f.results(v).zip(out) {
                    for &t in on {
                        self.vals[r.idx()][t] = new[t];
                    }
                }
            } else {
                self.inst(v, inst, on);
            }
        }

        Vec::new()
    }

    /// Returns the values in all threads.
    fn all(&self, vals: &[Val]) -> Vec<Vec<u64>> {
        vals.iter().map(|a| self.vals[a.idx()].clone()).collect()
    }

    /// Returns a number that is the same in all threads.
    fn same(&self, vals: &[u64], on: &[usize]) -> i32 {
        assert_eq!(on.len(), vals.len(), "only some threads run a loop");
        assert!(vals.iter().all(|v| *v == vals[0]), "threads part");

        vals[0] as i32
    }

    /// Runs a loop or condition, and returns its results.
    fn flow(&mut self, v: Val, on: &[usize]) -> Vec<Vec<u64>> {
        let f = self.f;
        let inst = f.inst(v);
        let args = self.all(f.args(v));

        match inst.op {
            Op::Loop => {
                let [lo, hi, step] = [0, 1, 2].map(|k| self.same(&args[k], on));
                let mut carried = args[3..].to_vec();

                for i in (lo..hi).step_by(step as usize) {
                    let counter = vec![i as u64; on.len()];
                    let new = std::iter::once(counter).chain(carried);

                    for (p, new) in f.block(inst.body()).params().zip(new) {
                        self.vals[p.idx()] = new;
                    }

                    carried = self.block(inst.body(), on);
                }

                carried
            }

            Op::Repeat => {
                let mut carried = args;

                loop {
                    for (p, new) in f.block(inst.body()).params().zip(carried) {
                        self.vals[p.idx()] = new;
                    }

                    carried = self.block(inst.body(), on);
                    let more = carried.remove(0);

                    if self.same(&more, on) == 0 {
                        return carried;
                    }
                }
            }

            _ => {
                let (yes, no): (Vec<usize>, Vec<usize>) =
                    on.iter().partition(|&&t| args[0][t] == 1);
                let [then, other] = inst.arms();

                // An arm that no thread takes must not run, as it may divide by zero.
                let mut run = |arm, on: &[usize]| match on {
                    [] => Vec::new(),
                    _ => self.block(arm, on),
                };
                let mut out = run(then, &yes);
                let others = run(other, &no);

                if out.is_empty() {
                    return others;
                }

                for (out, other) in out.iter_mut().zip(&others) {
                    for &t in &no {
                        out[t] = other[t];
                    }
                }

                out
            }
        }
    }

    /// Runs an instruction that is no loop or condition in the threads of `on`.
    fn inst(&mut self, v: Val, inst: &Inst, on: &[usize]) {
        let f = self.f;
        let args = f.args(v);

        match inst.op {
            Op::Barrier => {
                assert_eq!(on.len(), f.threads as usize, "some threads never arrive");

                self.mem.values_mut().flatten().for_each(Cell::settle);
            }

            Op::Alloc => {
                let garbage = Cell {
                    bits: 0xBAD_F00D,
                    ..Cell::default()
                };
                self.mem.insert(v, vec![garbage; inst.imm() as usize]);
            }

            Op::SubReduce | Op::SubScan => {
                assert_eq!(f.subgroup, f.threads, "the group is one subgroup");
                assert_eq!(on.len(), f.threads as usize, "the subgroup is not full");

                let elem = inst.ty.elem();
                let mut sum = inst.monoid().identity(elem);

                for t in 0..on.len() {
                    let own = self.vals[args[0].idx()][t];
                    sum = eval(inst.monoid(), elem, elem, &[sum, own]).unwrap();
                    self.vals[v.idx()][t] = sum;
                }

                if inst.op == Op::SubReduce {
                    self.vals[v.idx()].fill(sum);
                }
            }

            _ => {
                for &t in on {
                    self.vals[v.idx()][t] = self.one(v, inst, t);
                }
            }
        }
    }

    /// Runs an instruction in one thread.
    fn one(&mut self, v: Val, inst: &Inst, t: usize) -> u64 {
        let f = self.f;
        let args = f.args(v);
        let vals: Vec<u64> = args.iter().map(|a| self.vals[a.idx()][t]).collect();

        match inst.op {
            Op::LocalId => return t as u64,
            Op::GroupId => return self.point,
            Op::LoadMask if vals[2] == 0 => return 0,
            Op::StoreMask if vals[3] == 0 => return 0,
            _ => {}
        }

        if inst.op.has(Class::ELEM) {
            let from = f.ty(args[args.len() - 1]).elem();
            // A division by zero has no result, and a choice may drop it.
            return eval(inst.op, from, inst.ty.elem(), &vals).unwrap_or(0xBAD_F00D);
        }

        let cell = &mut self.mem.get_mut(&args[0]).unwrap()[vals[1] as usize];
        let old = cell.bits;
        let other = |k: &usize| *k != t;

        let blend = (inst.op == Op::Atomic && !self.used[v.idx()]).then(|| inst.monoid());
        let fresh = cell.readers.is_empty() && cell.writers.is_empty();
        let blends = blend.is_some() && (fresh || cell.blend == blend);
        cell.blend = blend.filter(|_| blends);

        assert!(
            blends || !cell.writers.iter().any(other),
            "%{} races with a write",
            v.0
        );

        if inst.op.has(Class::WRITE) {
            assert!(
                !cell.readers.iter().any(other),
                "%{} races with a read",
                v.0
            );
            cell.writers.push(t);
            cell.bits = match inst.op {
                Op::Atomic => {
                    eval(inst.monoid(), Scalar::I32, Scalar::I32, &[old, vals[2]]).unwrap()
                }
                _ => vals[2],
            };
        } else if !cell.readers.contains(&t) {
            cell.readers.push(t);
        }

        old
    }
}

/// Does what [`run`] does, with all threads of a group.
fn run_group(f: &Func, n: u32) -> Vec<u8> {
    let threads = f.threads as usize;
    let constant = |v| vec![f.bits(Val(v)).unwrap_or(0); threads];
    let mut used = vec![false; f.len()];
    f.walk(Blk::ENTRY, &mut |v| {
        f.args(v).iter().for_each(|a| used[a.idx()] = true);
    });

    let mut group = Group {
        f,
        used,
        vals: (0..f.len() as u32).map(constant).collect(),
        mem: HashMap::new(),
        point: 0,
    };

    for (k, bytes) in buffers(n).iter().enumerate() {
        let cell = |b: &[u8; 4]| Cell {
            bits: u32::from_le_bytes(*b).into(),
            ..Cell::default()
        };
        let cells = bytes.as_chunks().0.iter().map(cell).collect();
        group.mem.insert(Val(k as u32), cells);
    }

    let all: Vec<usize> = (0..threads).collect();

    for point in 0..3 {
        // Points do not wait for each other, and are apart in these kernels.
        group.mem.values_mut().flatten().for_each(Cell::settle);

        group.point = point;
        group.block(Blk::ENTRY, &all);
    }

    group.mem[&Val(1)]
        .iter()
        .flat_map(|c| (c.bits as u32).to_le_bytes())
        .collect()
}

/// Calls `check` for each seed, on several cores. `YO_FUZZ` is the number of seeds.
fn fuzz(check: fn(u64)) {
    let count = std::env::var("YO_FUZZ").map_or(1500, |n| n.parse().unwrap());
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2)) as u64;

    std::thread::scope(|s| {
        for part in 0..cores {
            s.spawn(move || {
                for seed in (part..count).step_by(cores as usize) {
                    check(seed);
                }
            });
        }
    });
}

#[test]
fn split_tiles_compute_the_same() {
    fuzz(|seed| {
        let (f, n) = random(seed);
        verify(&f).unwrap_or_else(|e| panic!("{e}\n{f}"));

        let want = run(&f, n);
        let (s, _) = simp(&f);
        assert_eq!(run(&s, n), want, "seed {seed}\n{f}\n{s}");

        for bits in [128, 256] {
            for from in [&f, &s] {
                let g = match distribute(from, &cpu(bits)) {
                    Ok(g) => g,
                    Err(e) if e.0.contains("carries") => continue,
                    Err(e) => panic!("seed {seed}: {e}\n{from}"),
                };

                verify(&g).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{from}\n{g}"));
                assert_eq!(run(&g, n), want, "seed {seed}\n{from}\n{g}");

                let (h, _) = std::panic::catch_unwind(|| simp(&g))
                    .unwrap_or_else(|_| panic!("seed {seed}\n{from}\n{g}"));

                verify(&h).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{g}\n{h}"));
                assert_eq!(run(&h, n), want, "seed {seed}\n{g}\n{h}");
            }
        }
    });
}

#[test]
fn threads_compute_the_same_without_races() {
    fuzz(|seed| {
        let (f, n) = random(seed);
        let want = run(&f, n);
        let (s, _) = simp(&f);

        let check = |from: &Func, to: Result<Func>| {
            let g = match to {
                Ok(g) => g,
                Err(e) if e.0.contains("carries") || e.0.contains("too large") => return,
                Err(e) => panic!("seed {seed}: {e}\n{from}"),
            };

            verify(&g).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{from}\n{g}"));

            let got = std::panic::catch_unwind(|| run_group(&g, n))
                .unwrap_or_else(|_| panic!("seed {seed}\n{from}\n{g}"));
            assert_eq!(got, want, "seed {seed}\n{from}\n{g}");
        };

        for caps in groups() {
            check(&f, distribute(&f, &caps));
            check(&s, distribute(&s, &caps));

            for level in [Level::None, Level::Balanced] {
                check(&f, optimize(&f, &caps, level).map(|(g, _)| g));
            }
        }
    });
}

/// The kernels above have to contain what the pass treats in a special way.
#[test]
fn random_tiles_reach_the_special_cases() {
    // Scans and sums by the subgroup, and loops that write memory of the kernel with and
    // without a barrier in them.
    let mut found = [0; 4];

    for seed in 0..400 {
        let Ok(g) = distribute(&random(seed).0, &gpu(4, 256)) else {
            continue;
        };
        let mut here = [false; 4];

        g.walk(Blk::ENTRY, &mut |v| {
            let inst = g.inst(v);

            match inst.op {
                Op::SubScan => here[0] = true,
                Op::SubReduce => here[1] = true,

                Op::Loop => {
                    let (mut writes, mut waits) = (false, false);

                    g.walk(inst.body(), &mut |v| {
                        let global = g.args(v).first().is_some_and(|p| p.idx() < 2);
                        writes |= g.inst(v).op == Op::Store && global;
                        waits |= g.inst(v).op == Op::Barrier;
                    });

                    here[2] |= writes && waits;
                    here[3] |= writes && !waits;
                }

                _ => {}
            }
        });

        for (n, here) in found.iter_mut().zip(here) {
            *n += u32::from(here);
        }
    }

    assert!(found.iter().all(|&n| n > 20), "{found:?}");
}

/// The same for tiles that threads do not divide evenly, threads that have neighbors, and
/// loops whose iterations are joined.
#[test]
fn random_threads_reach_the_special_cases() {
    let mut found = [0; 3];

    for seed in 0..400 {
        let (f, n) = random(seed);
        let Ok((g, _)) = optimize(&f, &gpu(32, 256), Level::Balanced) else {
            continue;
        };

        let mut joined = false;
        g.walk(Blk::ENTRY, &mut |v| {
            joined |= g.inst(v).op == Op::Loop && g.bits(g.args(v)[2]) == Some(4);
        });

        let is_partial = !n.is_multiple_of(g.threads);
        let is_near = n.is_power_of_two() && n > g.threads;

        for (n, here) in found.iter_mut().zip([is_partial, is_near, joined]) {
            *n += u32::from(here);
        }
    }

    assert!(found.iter().all(|&n| n > 10), "{found:?}");
}

#[test]
fn one_thread_writes_for_the_group() {
    let mut b = Builder::new("count");
    b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::ReadWrite));

    let t = b.tile(Scalar::I32, &[8]);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, 8);
    let start = b.binary(Op::Mul, i, size);
    let base = b.splat(start, t);
    let lane = b.iota(t);
    let at = b.binary(Op::Add, base, lane);

    // The memory that passes the old number on is used in each iteration.
    let bounds = [0, 3, 1].map(|k| b.int(Ty::I32, k));

    b.for_loop(bounds, &[], Flags::NONE, |b, k, _| {
        let add = Inst::new(Op::Atomic, Ty::I32, &[y, start, k]);
        let old = b.push(add.with_sub(Op::Add as u8));
        let old = b.splat(old, t);
        let new = b.binary(Op::Add, old, lane);
        b.store(y, at, new);

        vec![]
    });

    // Nobody needs this sum, but it needs a full subgroup.
    b.reduce(Op::Add, at, 1);

    let f = b.finish();
    let want = run(&f, 8);

    for caps in [gpu(4, 256), gpu(32, 256)] {
        let g = distribute(&f, &caps).unwrap();
        assert_eq!(run_group(&g, 8), want, "{g}");
    }
}

#[test]
fn memory_of_the_kernel_belongs_to_the_group() {
    let mut b = Builder::new("scratch");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::ReadWrite));

    let t = b.tile(Scalar::I32, &[8]);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, 8);
    let start = b.binary(Op::Mul, i, size);
    let base = b.splat(start, t);
    let lane = b.iota(t);
    let at = b.binary(Op::Add, base, lane);

    // One thread writes the first element, and all write the others.
    let scratch = b.alloc(Space::Private, Scalar::I32, 16);
    let (zero, eight) = (b.int(Ty::I32, 0), b.int(t, 8));
    b.store(scratch, zero, start);

    let elems = b.load(t, x, at);
    let upper = b.binary(Op::Add, lane, eight);
    b.store(scratch, upper, elems);

    // Every thread reads what others wrote.
    let last = b.int(t, 15);
    let back = b.binary(Op::Sub, last, lane);
    let turned = b.load(t, scratch, back);
    let first = b.load(Ty::I32, scratch, zero);
    let first = b.splat(first, t);
    let out = b.binary(Op::Add, turned, first);
    b.store(y, at, out);

    let f = b.finish();
    let want = run(&f, 8);

    for caps in [gpu(4, 256), gpu(32, 256)] {
        let g = distribute(&f, &caps).unwrap();
        assert_eq!(run_group(&g, 8), want, "{g}");
    }

    let small = Caps {
        shared_bytes: 32,
        ..gpu(4, 256)
    };
    let error = distribute(&f, &small).unwrap_err();
    assert!(error.0.contains("64 bytes of shared memory"), "{error}");
}

#[test]
fn threads_wait_before_they_write_again() {
    let mut b = Builder::new("again");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::ReadWrite));

    let t = b.tile(Scalar::I32, &[4, 8]);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, 32);
    let base = b.binary(Op::Mul, i, size);
    let base = b.splat(base, t);
    let lane = b.iota(t);
    let at = b.binary(Op::Add, base, lane);
    let first = b.load(t, x, at);

    // Each iteration writes the carried tile where the last one read it.
    let bounds = [0, 3, 1].map(|k| b.int(Ty::I32, k));

    let out = b.for_loop(bounds, &[first], Flags::NONE, |b, _, carried| {
        let turned = permute(b, carried[0], &[1, 0]);
        let turned = b.push(Inst::new(Op::Reshape, t, &[turned]));

        vec![b.binary(Op::Add, turned, lane)]
    })[0];

    // The second store wins, though other threads made the first.
    let last = b.int(t, 31);
    let back = b.binary(Op::Sub, last, lane);
    let back = b.binary(Op::Add, base, back);
    b.store(y, at, out);
    b.store(y, back, out);

    let f = b.finish();
    let want = run(&f, 32);

    for caps in [gpu(4, 256), gpu(32, 256), gpu(1, 8)] {
        let g = distribute(&f, &caps).unwrap();
        assert_eq!(run_group(&g, 32), want, "{g}");
    }
}

#[test]
fn a_sum_of_arrays_is_one_loop_without_memory() {
    let mut b = Builder::new("add");
    let mut ptr = |name, access| {
        let mut p = Param::ptr(name, Scalar::F32, access);
        p.kind = ParamKind::Ptr {
            access,
            noalias: true,
            align: 64,
        };

        b.param(p)
    };
    let (x, y, z) = (
        ptr("x", Access::Read),
        ptr("y", Access::Read),
        ptr("z", Access::Write),
    );

    let t = b.tile(Scalar::I32, &[256]);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, 256);
    let base = b.elem(Op::Mul, &[i, size], Flags::NSW);
    let base = b.splat(base, t);
    let lane = b.iota(t);
    let at = b.elem(Op::Add, &[base, lane], Flags::NSW);

    let u = b.load(t.with(Scalar::F32), x, at);
    let v = b.load(t.with(Scalar::F32), y, at);
    let w = b.binary(Op::FAdd, u, v);
    b.store(z, at, w);

    let g = distribute(&b.finish(), &cpu(256)).unwrap();
    let (g, _) = simp(&g);

    let text = g.to_string();
    assert!(!text.contains("alloc") && text.contains("<8 x f32>"), "{g}");

    let ops = g.block(Blk::ENTRY).insts.iter().map(|&v| g.inst(v).op);
    assert_eq!(ops.filter(|&op| op == Op::Loop).count(), 1, "{g}");
}

#[test]
fn an_index_that_wraps_stays_checked() {
    let mut b = Builder::new("far");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::ReadWrite));

    // The last element is the first one again, and those between are far outside.
    let t = b.tile(Scalar::I32, &[9]);
    let lane = b.iota(t);
    let step = b.int(t, 1 << 29);
    let far = b.binary(Op::Mul, lane, step);
    let extent = b.int(t, 9);
    let mask = b.binary(Op::Ult, far, extent);

    let elems = b.load_mask(t, x, far, mask);
    b.store(y, lane, elems);

    let f = b.finish();
    let g = version(&f).unwrap_or_else(|| f.clone());

    assert_eq!(run(&g, 9), run(&f, 9), "{g}");
}

/// One running sum would make each addition wait for the one before.
#[test]
fn reductions_have_several_running_sums() {
    // All elements in a loop, the rows of a tile, and few vectors in straight code.
    for (dims, axes) in [(&[256][..], 1), (&[4, 64], 2), (&[32], 1)] {
        let mut b = Builder::new("sums");
        let x = b.param(Param::ptr("x", Scalar::F32, Access::Read));
        let y = b.param(Param::ptr("y", Scalar::F32, Access::Write));

        let t = b.tile(Scalar::I32, dims);
        let at = b.iota(t);
        let v = b.load(t.with(Scalar::F32), x, at);
        let sum = b.reduce(Op::FAdd, v, axes);

        let ty = b.ty(sum);
        let to = if ty.is_scalar() {
            b.int(Ty::I32, 0)
        } else {
            b.iota(ty.with(Scalar::I32))
        };
        b.store(y, to, sum);

        let f = distribute(&b.finish(), &cpu(256)).unwrap();
        verify(&f).unwrap();

        // How many sums of vectors a loop carries, and how many additions wait for each other.
        let mut depth: HashMap<Val, u32> = HashMap::new();
        let mut carried = 0;

        f.walk(Blk::ENTRY, &mut |v| {
            let inst = f.inst(v);

            if inst.op == Op::Loop {
                let sums = f.args(v)[3..].iter().filter(|&&a| !f.ty(a).is_scalar());
                carried = carried.max(sums.count());
            }
            if inst.op == Op::FAdd && !inst.ty.is_scalar() {
                let before = f.args(v).iter().filter_map(|a| depth.get(a)).max();
                depth.insert(v, before.map_or(1, |n| n + 1));
            }
        });

        let most = depth.values().max().copied();
        assert!(
            carried == 4 || carried == 0 && most == Some(2),
            "{dims:?}\n{f}"
        );
    }
}

/// Each iteration adds the sum of a tile, which subgroups need to combine only once,
/// whether the loop remains or not.
#[test]
fn sums_of_subgroups_wait_for_the_end_of_a_loop() {
    for steps in [2, 100] {
        check_total(steps);
    }
}

fn check_total(steps: i64) {
    let mut b = Builder::new("total");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::Write));

    let t = b.tile(Scalar::I32, &[64]);
    let i = b.group_id(0);
    let lane = b.iota(t);

    let bounds = [0, 64 * steps, 64].map(|k| b.int(Ty::I32, k));
    let first = b.int(Ty::I32, 7);

    let sums = b.for_loop(bounds, &[first], Flags::NONE, |b, k, sums| {
        let base = b.splat(k, t);
        let at = b.binary(Op::Add, base, lane);
        let v = b.load(t, x, at);
        let sum = b.reduce(Op::Add, v, 1);

        vec![b.binary(Op::Add, sums[0], sum)]
    });
    b.store(y, i, sums[0]);

    let f = b.finish();
    let (g, _) = optimize(&f, &gpu(32, 256), Level::Balanced).unwrap();

    let (mut inside, mut outside) = (0, 0);
    g.walk(Blk::ENTRY, &mut |v| {
        outside += u32::from(g.inst(v).op == Op::SubReduce);

        if g.inst(v).op == Op::Loop {
            g.walk(g.inst(v).body(), &mut |v| {
                inside += u32::from(g.inst(v).op == Op::SubReduce);
            });
        }
    });

    let size = 64 * steps as u32;
    assert_eq!((inside, outside), (0, 1), "{g}");
    assert_eq!(run_group(&g, size), run(&f, size), "{g}");
}
