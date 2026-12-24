//! Accesses to memory: which ones stay, and that the others changed nothing.

use yo_opt::simp;
use yo_yl::{
    Access, Arg, Blk, Builder, Flags, Func, Inst, Machine, Op, Param, ParamKind, Scalar, Space, Ty,
    Val, verify,
};

/// The kernels are the same in every run.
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

/// The elements of each buffer that a grid point owns.
const OWN: i64 = 16;

/// The grid points of a run.
const POINTS: u32 = 3;

/// A kernel that is being written, with the values in scope.
struct Draft {
    b: Builder,
    rng: Rng,
    ptrs: Vec<Val>,

    /// Indices, each below `OWN - 4`.
    places: Vec<Val>,
    vals: Vec<Val>,
    bools: Vec<Val>,

    /// The ends of loops, which may be zero.
    ends: Vec<Val>,
}

impl Draft {
    /// Returns the first element of an access of up to four.
    fn place(&mut self, ptr: Val) -> Val {
        let at = self.rng.pick(&self.places);

        // Often the same place again.
        let more = self.rng.pick(&[0, 0, 0, 0, 1, 2, 4]);
        let more = self.b.int(Ty::I32, more);
        let at = self.b.elem(Op::Add, &[at, more], Flags::NSW);

        // Grid points must not race.
        if self.b.func().inst(ptr).op == Op::Alloc {
            return at;
        }

        let id = self.b.group_id(0);
        let own = self.b.int(Ty::I32, OWN);
        let base = self.b.elem(Op::Mul, &[id, own], Flags::NSW);

        self.b.elem(Op::Add, &[base, at], Flags::NSW)
    }

    /// Appends one to `n` steps, and returns a value.
    fn steps(&mut self, n: usize, depth: u32) -> Val {
        for _ in 0..=self.rng.below(n) {
            self.step(depth);
        }

        *self.vals.last().unwrap()
    }

    /// Appends what `grow` writes, and forgets the names from inside.
    fn scope<T>(&mut self, grow: impl FnOnce(&mut Self) -> T) -> T {
        let old = (self.places.len(), self.vals.len(), self.bools.len());
        let out = grow(self);

        self.places.truncate(old.0);
        self.vals.truncate(old.1);
        self.bools.truncate(old.2);

        out
    }

    fn step(&mut self, depth: u32) {
        let wide = Ty::vector(Scalar::I32, 4);

        match self.rng.below(if depth < 3 { 16 } else { 11 }) {
            0..=2 => {
                let ptr = self.rng.pick(&self.ptrs);
                let at = self.place(ptr);
                self.vals.push(self.b.load(Ty::I32, ptr, at));
            }

            3..=5 => {
                let ptr = self.rng.pick(&self.ptrs);
                let at = self.place(ptr);
                let v = self.rng.pick(&self.vals);
                self.b.store(ptr, at, v);

                // Something else may read it before it is written again.
                if self.rng.below(4) == 0 {
                    let other = self.rng.pick(&self.ptrs);
                    let place = self.place(other);
                    let new = self.b.load(Ty::I32, other, place);
                    self.vals.push(new);
                    self.b.store(ptr, at, new);
                }
            }

            6 => {
                let ptr = self.rng.pick(&self.ptrs);
                let at = self.place(ptr);
                let v = self.b.load(wide, ptr, at);
                let part = Inst::new(Op::Extract, Ty::I32, &[v]).with_imm(self.rng.below(4) as u32);
                self.vals.push(self.b.push(part));
            }

            7 => {
                let ptr = self.rng.pick(&self.ptrs);
                let at = self.place(ptr);
                let (v, mask) = (self.rng.pick(&self.vals), self.rng.pick(&self.bools));

                if self.rng.below(2) == 0 {
                    self.b.store_mask(ptr, at, v, mask);
                } else {
                    let (v, one) = (
                        self.b.splat(v, wide),
                        self.b.splat(mask, wide.with(Scalar::BOOL)),
                    );
                    self.b.store_mask(ptr, at, v, one);
                }
            }

            8 => {
                let ptr = self.rng.pick(&self.ptrs);
                let at = self.place(ptr);
                let mask = self.rng.pick(&self.bools);
                self.vals.push(self.b.load_mask(Ty::I32, ptr, at, mask));
            }

            9 => {
                let (x, y) = (self.rng.pick(&self.vals), self.rng.pick(&self.vals));
                self.vals.push(self.b.binary(Op::Add, x, y));
                self.bools.push(self.b.binary(Op::Slt, x, y));
            }

            10 => {
                // A promise that always holds.
                let x = self.rng.pick(&self.places);
                let end = self.b.int(Ty::I32, OWN);
                let less = self.b.binary(Op::Slt, x, end);
                self.b.push(Inst::new(Op::Assume, Ty::VOID, &[less]));
            }

            11..=13 => {
                let end = self.rng.pick(&self.ends);
                let (zero, one) = (self.b.int(Ty::I32, 0), self.b.int(Ty::I32, 1));
                let first = self.rng.pick(&self.vals);

                let (open, i, state) = self.b.open([zero, end, one], &[first]);
                let next = self.scope(|d| {
                    d.places.push(i);
                    d.vals.extend([i, state[0]]);
                    d.steps(6, depth + 1)
                });
                let out = self.b.close(open, &[next]);
                self.vals.extend(out);
            }

            14 => {
                let first = self.b.int(Ty::I32, 0);
                let init = self.rng.pick(&self.vals);
                let one = self.b.int(Ty::I32, 1);
                let end = self.rng.pick(&self.ends);

                // The builder is lent to the body.
                let mut b = std::mem::replace(&mut self.b, Builder::new("none"));
                let out = b.repeat(&[first, init], |b, p| {
                    std::mem::swap(&mut self.b, b);

                    let v = self.scope(|d| {
                        d.places
                            .push(d.b.func().block(d.b.block()).params().next().unwrap());
                        d.vals.extend([p[0], p[1]]);
                        d.steps(5, depth + 1)
                    });
                    let next = self.b.binary(Op::Add, p[0], one);
                    let more = self.b.binary(Op::Slt, next, end);
                    std::mem::swap(&mut self.b, b);

                    (more, vec![next, v])
                });
                self.b = b;
                self.vals.push(out[1]);
            }

            _ => {
                let cond = self.rng.pick(&self.bools);
                let here = self.b.block();
                let types = [Ty::I32];

                let arms = [0, 1].map(|_| {
                    let arm = self.b.func_mut().add_block(&[]);
                    self.b.enter(arm);
                    let v = self.scope(|d| d.steps(4, depth + 1));
                    self.b.push(Inst::new(Op::Yield, Ty::VOID, &[v]));

                    arm
                });
                self.b.enter(here);

                let v = (self.b.func_mut()).push_flow(here, Op::If, &[cond], &arms, &types);
                let out = self.b.func().results(v).next().unwrap();
                self.vals.push(out);
            }
        }
    }
}

/// A kernel that reads and writes the same places again and again.
fn random(seed: u64) -> Func {
    let mut b = Builder::new("random");
    let mut rng = Rng(seed * 0x9E37_79B9 + 1);

    let mut ptrs: Vec<Val> = (0..3)
        .map(|k| {
            // The first two may be the same memory.
            let mut p = Param::ptr("p", Scalar::I32, Access::ReadWrite);
            p.kind = ParamKind::Ptr {
                access: Access::ReadWrite,
                noalias: k == 2,
                align: 4,
            };

            b.param(p)
        })
        .collect();

    let ends = ["m", "n"].map(|n| b.param(Param::ranged(n, Scalar::I32, 0, 5)));
    let x = b.param(Param::scalar("x", Scalar::I32));
    let flag = b.param(Param::scalar("flag", Scalar::BOOL));

    let zero = b.int(Ty::I32, 0);

    // Memory of the grid point itself.
    let size = OWN;
    let own = b.alloc(Space::Private, Scalar::I32, size as u32);

    for k in (0..size).step_by(4) {
        let at = b.int(Ty::I32, k);
        let v = b.splat(x, Ty::vector(Scalar::I32, 4));
        b.store(own, at, v);
    }

    ptrs.push(own);

    // A pointer that is only known when the kernel runs.
    if rng.below(4) == 0 {
        ptrs.push(b.select(flag, ptrs[0], ptrs[1]));
    }

    let mut d = Draft {
        b,
        rng,
        ptrs,
        places: vec![zero, ends[0], ends[1]],
        vals: vec![x, zero],
        bools: vec![flag],
        ends: ends.to_vec(),
    };

    let v = d.steps(14, 0);
    let ptr = d.ptrs[2];
    let at = d.place(ptr);
    d.b.store(ptr, at, v);

    d.b.finish()
}

/// Runs a kernel, and returns the memory.
fn run(f: &Func, seed: u64) -> Result<Vec<Vec<u8>>, yo_yl::Trap> {
    let mut rng = Rng(seed * 77 + 5);
    let size = OWN as usize * 4 * POINTS as usize;
    let mem = (0..3).map(|_| (0..size).map(|_| rng.below(256) as u8).collect());
    let mut m = Machine::new(mem.collect());

    let args = [
        Arg::Mem(0, 0),
        Arg::Mem(rng.below(2), 0),
        Arg::Mem(2, 0),
        Arg::Bits(rng.below(6) as u64),
        Arg::Bits(rng.below(6) as u64),
        Arg::Bits(rng.below(9) as u64),
        Arg::Bits(rng.below(2) as u64),
    ];

    m.run(f, [POINTS, 1, 1], &args)?;

    Ok(m.mem)
}

/// Returns how many instructions with this operation a kernel has inside of loops, and
/// outside.
fn count(f: &Func, op: Op) -> [usize; 2] {
    let mut all = 0;
    let mut inner = 0;

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        all += usize::from(inst.op == op);

        // Loops inside of loops count once more, which only tests with one loop read.
        if matches!(inst.op, Op::Loop | Op::Repeat) {
            f.walk(inst.body(), &mut |v| {
                inner += usize::from(f.inst(v).op == op)
            });
        }
    });

    [inner, all.saturating_sub(inner)]
}

#[test]
fn random_accesses_keep_their_meaning() {
    let cases = std::env::var("YO_FUZZ").map_or(4000, |n| n.parse().unwrap());
    let (mut fewer, mut kept, mut sunk, mut loads) = (0, 0, 0, 0);

    for seed in 0..cases {
        let f = random(seed);
        verify(&f).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}"));

        let (g, _) = simp(&f);
        verify(&g).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}\n{g}"));

        for input in 0..6 {
            let seed = seed * 31 + input;
            let a = run(&f, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}"));
            let b = run(&g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}\n{g}"));

            assert_eq!(a, b, "seed {seed}\n{f}\n{g}");
        }

        let sum = |f: &Func, op: Op| count(f, op).iter().sum::<usize>();
        fewer += u64::from(sum(&g, Op::Store) < sum(&f, Op::Store));
        loads += u64::from(sum(&g, Op::Load) < sum(&f, Op::Load));
        kept += u64::from(sum(&g, Op::LoadMask) > sum(&f, Op::LoadMask));
        sunk += u64::from(sum(&g, Op::StoreMask) > sum(&f, Op::StoreMask));
    }

    // Each of the cases has to arise often.
    println!("{fewer} lost stores, {loads} loads, {kept} read before loops, {sunk} wrote after");
    assert!(fewer * 4 > cases && loads * 4 > cases, "{fewer} {loads}");
    assert!(kept * 20 > cases && sunk * 20 > cases, "{kept} {sunk}");
}

/// Returns a kernel of three pointers to different memory, a count and what `grow` writes.
fn kernel(grow: impl FnOnce(&mut Builder, [Val; 3], Val)) -> Func {
    let mut b = Builder::new("f");

    let ptrs = [0; 3].map(|_| {
        let mut p = Param::ptr("p", Scalar::I32, Access::ReadWrite);
        p.kind = ParamKind::Ptr {
            access: Access::ReadWrite,
            noalias: true,
            align: 4,
        };

        b.param(p)
    });
    let n = b.param(Param::scalar("n", Scalar::I32));
    grow(&mut b, ptrs, n);

    let f = b.finish();
    verify(&f).unwrap();

    let (g, _) = simp(&f);
    verify(&g).unwrap();

    g
}

#[test]
fn loops_keep_sums_in_registers() {
    let f = kernel(|b, [x, by, y], n| {
        let [zero, one] = [0, 1].map(|v| b.int(Ty::I32, v));

        b.for_loop([zero, n, one], &[], Flags::NONE, |b, i, _| {
            // A promise is no write.
            let less = b.binary(Op::Slt, i, n);
            b.push(Inst::new(Op::Assume, Ty::VOID, &[less]));

            let (v, k, old) = (
                b.load(Ty::I32, x, i),
                b.load(Ty::I32, by, zero),
                b.load(Ty::I32, y, one),
            );
            let v = b.binary(Op::Mul, v, k);
            let new = b.binary(Op::Add, old, v);
            b.store(y, one, new);

            vec![]
        });
    });

    // Only what changes stays. The loop may not run, so the others have a mask.
    assert_eq!(count(&f, Op::Load), [1, 0], "{f}");
    assert_eq!(count(&f, Op::LoadMask), [0, 2], "{f}");
    assert_eq!(count(&f, Op::Store), [0, 0], "{f}");
    assert_eq!(count(&f, Op::StoreMask), [0, 1], "{f}");
    assert_eq!(count(&f, Op::Assume), [0, 0], "{f}");
}

#[test]
fn memory_that_nothing_reads_goes() {
    let f = kernel(|b, [x, _, y], n| {
        let own = b.alloc(Space::Private, Scalar::I32, 8);
        let at = [0, 1, 2].map(|v| b.int(Ty::I32, v));

        // Two elements that a load tells apart, one of which nothing reads.
        b.store(own, at[0], n);
        b.store(own, at[1], at[2]);
        let v = b.load(Ty::I32, own, at[0]);

        // The first store is written again.
        b.store(y, at[0], v);
        let w = b.load(Ty::I32, x, at[0]);
        b.store(y, at[0], w);
        b.store(y, at[1], v);
    });

    assert_eq!(count(&f, Op::Alloc), [0, 0], "{f}");
    assert_eq!(count(&f, Op::Store), [0, 2], "{f}");
    assert_eq!(count(&f, Op::Load), [0, 1], "{f}");
}

#[test]
fn barriers_only_show_what_changes() {
    let f = kernel(|b, [x, _, y], n| {
        let zero = b.int(Ty::I32, 0);
        let own = b.alloc(Space::Shared, Scalar::I32, 8);
        b.store(own, zero, n);

        for _ in 0..2 {
            b.push(Inst::new(Op::Barrier, Ty::VOID, &[]));

            // Nothing writes `x`, and `own` only before the first barrier.
            let (v, w) = (b.load(Ty::I32, x, zero), b.load(Ty::I32, own, zero));
            let old = b.load(Ty::I32, y, zero);
            let v = b.binary(Op::Add, v, w);
            let v = b.binary(Op::Add, v, old);
            b.store(y, zero, v);
        }
    });

    assert_eq!(count(&f, Op::Load), [0, 4], "{f}");
}
