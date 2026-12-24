//! Random kernels on tiles, against the interpretation of the original.

use yo_cpu::Cpu;
use yo_device::Device;
use yo_opt::{Level, optimize};
use yo_yl::{
    Access, Arg, Builder, Class, Flags, Func, Inst, Machine, Op, Param, ParamKind, Scalar, Ty, Val,
    verify,
};

/// Points of the grid, which is enough to run on several threads.
const POINTS: u32 = 7;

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

/// A kernel under construction, whose tiles have two dimensions.
struct Random {
    b: Builder,
    rng: Rng,
    elem: Scalar,
    dims: [u32; 2],
    /// The type of the tiles.
    ty: Ty,
    x: Val,
    y: Val,
    /// The index of each element in the buffers, and within the tile.
    at: Val,
    lane: Val,
    /// The number of elements that a buffer has.
    extent: Val,
    vals: Vec<Val>,
}

fn types() -> [Scalar; 12] {
    [
        Scalar::BOOL,
        Scalar::int(2),
        Scalar::int(4),
        Scalar::I8,
        Scalar::I16,
        Scalar::I32,
        Scalar::I32,
        Scalar::I64,
        Scalar::F16,
        Scalar::BF16,
        Scalar::F32,
        Scalar::F64,
    ]
}

impl Random {
    fn new(seed: u64) -> Self {
        let mut rng = Rng(seed * 0x9E37_79B9_7F4A + 11);
        let elem = rng.pick(&types());
        let dims = [
            rng.pick(&[1, 2, 4, 8]),
            rng.pick(&[1, 3, 8, 11, 16, 32, 64]),
        ];
        let mut b = Builder::new("random");

        let noalias = rng.below(2) == 0;
        let [x, y] = [("x", Access::Read), ("y", Access::ReadWrite)].map(|(name, access)| {
            let mut p = Param::ptr(name, elem, access);
            p.kind = ParamKind::Ptr {
                access,
                noalias,
                align: 64,
            };
            b.param(p)
        });
        let extent = b.param(Param::ranged("n", Scalar::I32, 0, i64::from(i32::MAX)));

        let ints = b.tile(Scalar::I32, &dims);
        let i = b.group_id(0);
        let size = b.int(Ty::I32, i64::from(dims[0] * dims[1]));
        let flags = Flags::NSW | Flags::NUW;
        let base = b.elem(Op::Mul, &[i, size], flags);
        let base = b.splat(base, ints);
        let lane = b.iota(ints);
        let at = b.elem(Op::Add, &[base, lane], flags);
        let extent = b.splat(extent, ints);

        let ty = ints.with(elem);
        let first = b.load(ty, x, at);
        let mut out = Self {
            b,
            rng,
            elem,
            dims,
            ty,
            x,
            y,
            at,
            lane,
            extent,
            vals: vec![first],
        };
        let more = out.convert(lane);
        out.vals.push(more);

        out
    }

    fn any(&mut self) -> Val {
        self.rng.pick(&self.vals)
    }

    /// Converts a tile of `i32` to the element type.
    fn convert(&mut self, v: Val) -> Val {
        let to = self.elem;
        if to.is_float() {
            self.b.cast(Op::SToF, v, to)
        } else {
            self.b.resize(v, true, to)
        }
    }

    /// An operation on each element that cannot give poison.
    fn elementwise(&mut self) -> Val {
        let class = if self.elem.is_float() {
            Class::FLOAT
        } else {
            Class::INT
        };
        let ops: Vec<Op> = (Op::ALL.iter().copied())
            .filter(|op| op.has(Class::ELEM) && op.has(class) && !op.has(Class::CAST))
            // Functions have no exact result, and smaller formats round `fma` twice.
            .filter(|op| !op.has(Class::CMP) && !(*op >= Op::Exp && *op <= Op::Pow))
            .filter(|op| *op != Op::Fma || self.elem.bits() >= 32)
            // Products of parts of words take words.
            .filter(|op| self.elem == Scalar::I32 || !op.is_dot())
            .collect();
        let op = self.rng.pick(&ops);
        let mut args: Vec<Val> = (0..op.arity()).map(|_| self.any()).collect();

        if matches!(op, Op::Shl | Op::LShr | Op::AShr) {
            let most = i64::from(self.elem.bits()) - 1;
            args[1] = self.b.int(self.ty, most / 2);
        }
        if op.has(Class::TRAP) {
            args[1] = self
                .b
                .int(self.ty, if self.elem.bits() > 2 { 3 } else { 1 });
            if self.elem == Scalar::BOOL {
                return args[0];
            }
        }

        self.b.elem(op, &args, Flags::NONE)
    }

    fn mask(&mut self) -> Val {
        let (v, w) = (self.any(), self.any());
        let op = if self.elem.is_float() {
            self.rng.pick(&[Op::FLt, Op::FNe, Op::FLe])
        } else {
            self.rng.pick(&[Op::Slt, Op::Ule, Op::Eq])
        };

        self.b.binary(op, v, w)
    }

    /// Combines all elements or those of a column with a monoid that does not round.
    fn reduce(&mut self) -> Val {
        let v = self.any();
        let ops = if self.elem.is_float() {
            &[Op::FMin, Op::FMax][..]
        } else {
            &[Op::Add, Op::Mul, Op::Xor, Op::Or, Op::UMin, Op::SMax]
        };
        let op = self.rng.pick(ops);
        let axes = self.rng.pick(&[1, 3]);
        let v = self.b.reduce(op, v, axes);

        self.b.broadcast(v, self.ty)
    }

    fn step(&mut self) -> Val {
        let b = 12 + usize::from(self.elem.is_int());
        match self.rng.below(b) {
            0 => self.reduce(),
            1 => {
                let c = self.mask();
                let (v, w) = (self.any(), self.any());
                self.b.select(c, v, w)
            }
            2 => {
                // Behind the end of the buffer there is nothing.
                let ok = self.b.binary(Op::Slt, self.at, self.extent);
                let v = self.any();
                self.b.store_mask(self.y, self.at, v, ok);
                self.b.load_mask(self.ty, self.y, self.at, ok)
            }
            3 => {
                let c = self.mask();
                self.b.load_mask(self.ty, self.x, self.at, c)
            }
            4 => {
                // The tile backwards.
                let ints = self.ty.with(Scalar::I32);
                let last = i64::from(self.dims[0] * self.dims[1]) - 1;
                let last = self.b.int(ints, last);
                let twice = self.b.binary(Op::Add, self.lane, self.lane);
                let back = self.b.binary(Op::Sub, last, twice);
                let back = self.b.binary(Op::Add, self.at, back);
                self.b.load(self.ty, self.x, back)
            }
            5 => {
                let v = self.any();
                let [rows, cols] = self.dims;
                let to = self.b.tile(self.elem, &[cols, rows]);
                let v = self.b.push(Inst::new(Op::Permute, to, &[v]).with_imm(1));
                self.b.push(Inst::new(Op::Reshape, self.ty, &[v]))
            }
            6 => {
                let (v, w) = (self.any(), self.any());
                let op = if self.elem.is_float() {
                    Op::FAdd
                } else {
                    Op::Add
                };
                let [lo, hi, step] = [0, 3, 1].map(|k| self.b.int(Ty::I32, k));
                self.b
                    .for_loop([lo, hi, step], &[v], Flags::NONE, |b, _, c| {
                        vec![b.binary(op, c[0], w)]
                    })[0]
            }
            7 => {
                let (v, w, c) = (self.any(), self.any(), self.mask());
                let i = self.b.group_id(0);
                let three = self.b.int(Ty::I32, 3);
                let first = self.b.binary(Op::Ult, i, three);
                (self.b).branch(first, |_| vec![v], |b| vec![b.select(c, v, w)])[0]
            }

            11 => {
                // A table of eight numbers, and the lower bits of an index.
                let (v, op) = (self.any(), self.elem.is_float());
                let (min, add) = if op {
                    (Op::FMin, Op::FAdd)
                } else {
                    (Op::UMin, Op::Xor)
                };
                let least = self.b.reduce(min, v, 3);
                let table = Ty::vector(self.elem, 8);
                let least = self.b.splat(least, table);
                let lane = self.b.iota(table.with(Scalar::I32));
                let lane = self.convert(lane);
                let table = self.b.binary(add, least, lane);

                let seven = self.b.int(self.ty.with(Scalar::I32), 7);
                let index = self.b.binary(Op::And, self.at, seven);
                self.b.lookup(table, index)
            }

            12 => {
                let v = self.any();
                let inst = Inst::new(Op::Scan, self.ty, &[v]);
                self.b.push(inst.with_sub(Op::Add as u8))
            }
            _ => self.elementwise(),
        }
    }

    fn finish(mut self) -> (Func, u32) {
        let v = *self.vals.last().expect("a value");
        self.b.store(self.y, self.at, v);

        (self.b.finish(), self.dims[0] * self.dims[1])
    }
}

fn random(seed: u64) -> (Func, u32) {
    let mut out = Random::new(seed);
    for _ in 0..2 + out.rng.below(9) {
        let v = out.step();
        out.vals.push(v);
    }

    out.finish()
}

/// Gives all NaN the same bits, since theirs are free.
fn plain(elem: Scalar, bytes: &[u8]) -> Vec<u8> {
    let infinite: u64 = match elem {
        Scalar::F16 => 0x7C00,
        Scalar::BF16 => 0x7F80,
        Scalar::F32 => 0x7F80_0000,
        Scalar::F64 => 0x7FF0_0000_0000_0000,
        _ => return bytes.to_vec(),
    };
    let size = elem.bits() as usize / 8;

    bytes
        .chunks(size)
        .flat_map(|chunk| {
            let mut word = [0; 8];
            word[..size].copy_from_slice(chunk);
            let bits = u64::from_le_bytes(word);
            let nan = bits & elem.mask() >> 1 > infinite;
            let bits = if nan { infinite + 1 } else { bits };
            bits.to_le_bytes()[..size].to_vec()
        })
        .collect()
}

fn check(cpu: &Cpu, seed: u64) {
    let (f, n) = random(seed);
    verify(&f).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{f}"));

    let elem = f.params[0].elem;
    let bytes = ((POINTS * n * elem.bits()) as usize).div_ceil(8);
    let mut rng = Rng(seed + 5);
    let mem = [0, 1].map(|_| {
        let bytes: Vec<u8> = (0..bytes).map(|_| rng.below(256) as u8).collect();
        bytes
    });
    let extent = rng.below((POINTS * n) as usize + 1) as u64;

    let mut machine = Machine::new(mem.to_vec());
    let args = [Arg::Mem(0, 0), Arg::Mem(1, 0), Arg::Bits(extent)];
    machine
        .run(&f, [POINTS, 1, 1], &args)
        .unwrap_or_else(|e| panic!("seed {seed}: {e}\n{f}"));
    let want = plain(elem, &machine.mem[1]);

    for level in [Level::None, Level::Balanced] {
        let g = match optimize(&f, cpu.caps(), level) {
            Ok((g, _)) => g,
            Err(e) if e.0.contains("carries") => continue,
            Err(e) => panic!("seed {seed}: {e}\n{f}"),
        };
        let code = (cpu.compile(&g)).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{f}\n{g}"));

        let bufs = mem.each_ref().map(|m| {
            let buf = cpu.alloc(m.len()).unwrap();
            cpu.write(buf, 0, m).unwrap();
            buf
        });
        let args = [bufs[0].addr, bufs[1].addr, extent];
        cpu.launch(&*code, [POINTS, 1, 1], &args).unwrap();
        let mut got = vec![0; bytes];
        cpu.read(bufs[1], 0, &mut got).unwrap();
        for buf in bufs {
            cpu.free(buf);
        }

        if plain(elem, &got) != want {
            // The interpreter tells whether the optimizer or LLVM is wrong.
            let mut machine = Machine::new(mem.to_vec());
            let args = [Arg::Mem(0, 0), Arg::Mem(1, 0), Arg::Bits(extent)];
            let run = machine.run(&g, [POINTS, 1, 1], &args);
            let kept = run.is_ok() && plain(elem, &machine.mem[1]) == want;
            panic!("seed {seed}, {level:?}, optimizer is right: {kept}, {run:?}\n{f}\n{g}");
        }
    }
}

#[test]
fn random_kernels_agree() {
    let count = std::env::var("YO_FUZZ").map_or(600, |n| n.parse().expect("a number"));
    let cpus = [Level::Balanced, Level::Max].map(|l| Cpu::with_cache(None, l).unwrap());

    std::thread::scope(|s| {
        for part in 0..3 {
            let cpus = &cpus;

            s.spawn(move || {
                for seed in (part..count).step_by(3) {
                    check(&cpus[seed as usize / 3 % 2], seed);
                }
            });
        }
    });
}
