//! Tiles split over lanes, against the interpretation of whole tiles.

use yo_device::{Caps, Kind};
use yo_opt::{distribute, simplify};
use yo_yl::{
    Access, Arg, Blk, Builder, Flags, Func, Inst, Machine, Op, Param, ParamKind, Scalar, Ty, Val,
    verify,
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

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

fn permute(b: &mut Builder, v: Val, order: &[u32]) -> Val {
    let ty = b.ty(v);
    let dims = b.func().shape(ty).dims().to_vec();
    let to: Vec<u32> = order.iter().map(|&k| dims[k as usize]).collect();
    let imm = order
        .iter()
        .enumerate()
        .fold(0, |c, (k, a)| c | a << (4 * k));
    let to = b.tile(ty.elem(), &to);
    b.push(Inst::new(Op::Permute, to, &[v]).with_imm(imm))
}

/// A kernel on tiles of two dimensions, with everything that moves elements.
fn random(seed: u64) -> (Func, u32) {
    let mut rng = Rng(seed * 0x9E37_79B9_7F4A + 11);
    let rows = rng.pick(&[1, 2, 3, 4, 8]);
    let cols = rng.pick(&[1, 2, 5, 8, 11, 16, 40, 64]);
    let n = rows * cols;
    let mut b = Builder::new("tiles");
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
    let i = b.group_id(0);
    let size = b.int(Ty::I32, i64::from(n));
    let base = b.binary(Op::Mul, i, size);
    let base = b.splat(base, t);
    let lane = b.iota(t);
    let at = b.binary(Op::Add, base, lane);
    let first = b.load(t, x, at);
    let mut vals = vec![lane, first];

    for _ in 0..2 + rng.below(9) {
        let v = rng.pick(&vals);
        let w = rng.pick(&vals);
        let new = match rng.below(12) {
            0 => {
                let s = b.reduce(rng.pick(&[Op::Add, Op::Xor, Op::SMax]), v, 3);
                b.splat(s, t)
            }
            1 => {
                let r = b.reduce(rng.pick(&[Op::Add, Op::UMin]), v, 1);
                b.broadcast(r, t)
            }
            2 => {
                let r = b.reduce(Op::Add, v, 2);
                let col = b.tile(Scalar::I32, &[rows, 1]);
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
            6 => {
                // Reads the row backwards.
                let last = b.int(t, i64::from(n) - 1);
                let back = b.binary(Op::Sub, last, lane);
                let back = b.binary(Op::Add, base, back);
                b.load(t, rng.pick(&[x, y]), back)
            }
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
            k => b.binary([Op::Add, Op::Mul][k - 10], v, w),
        };
        vals.push(new);
    }
    let out = *vals.last().unwrap();
    b.store(y, at, out);

    (b.finish(), n)
}

fn run(f: &Func, n: u32) -> Vec<u8> {
    let bytes = (n * 3 * 4) as usize;
    let mut rng = Rng(5);
    let x: Vec<u8> = (0..bytes).map(|_| rng.below(256) as u8).collect();
    let y = vec![7; bytes];
    let mut m = Machine::new(vec![x, y]);
    m.run(f, [3, 1, 1], &[Arg::Mem(0, 0), Arg::Mem(1, 0)])
        .unwrap_or_else(|e| panic!("{e}\n{f}"));
    m.mem.remove(1)
}

#[test]
fn split_tiles_compute_the_same() {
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

fn check(seed: u64) {
    let (f, n) = random(seed);
    verify(&f).unwrap_or_else(|e| panic!("{e}\n{f}"));
    let want = run(&f, n);
    let (s, _) = simplify(&f);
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
            let (h, _) = std::panic::catch_unwind(|| simplify(&g))
                .unwrap_or_else(|_| panic!("seed {seed}\n{from}\n{g}"));
            verify(&h).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{g}\n{h}"));
            assert_eq!(run(&h, n), want, "seed {seed}\n{g}\n{h}");
        }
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
    let (g, _) = simplify(&g);
    let text = g.to_string();
    assert!(!text.contains("alloc") && text.contains("<8 x f32>"), "{g}");
    let loops = g.block(Blk::ENTRY).insts.iter();
    assert_eq!(
        loops.filter(|&&v| g.inst(v).op == Op::Loop).count(),
        1,
        "{g}"
    );
    println!("{g}");
}
