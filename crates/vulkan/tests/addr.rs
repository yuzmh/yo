//! Where accesses to buffers lead: indices on both sides of zero, elements of all sizes,
//! vectors, masks, atomics, tiles, and loops along memory.
//!
//! The interpreter has no elements before a pointer. So it gets a kernel that adds the
//! distance to each index, and the device a pointer into the middle of the buffer.

mod run;

use run::{Rng, compile, device, interpret, is_too_large};
use yo_device::Device;
use yo_opt::{Level, optimize};
use yo_yl::{Access, Builder, Flags, Func, Inst, Op, Param, Scalar, Ty, Val, verify};

/// Elements of a buffer.
const COUNT: usize = 4096;

const POINTS: u32 = 19;

/// A kernel on elements of some type, and what its indices have in common.
struct Maker {
    b: Builder,
    rng: Rng,
    elem: Scalar,

    /// What the pointers of the interpreter miss.
    bias: i64,
}

impl Maker {
    /// Returns an index near `base`.
    fn near(&mut self, base: Val, least: i64, most: i64) -> Val {
        let ty = self.b.ty(base);
        let by = least + self.rng.below((most - least + 1) as usize) as i64;
        let flags = self.rng.pick(&[Flags::NONE, Flags::NSW]);

        let by = self.b.int(ty, by);
        let at = self.b.elem(Op::Add, &[base, by], flags);

        self.based(at)
    }

    fn based(&mut self, at: Val) -> Val {
        if self.bias == 0 {
            return at;
        }

        let bias = self.b.int(self.b.ty(at), self.bias);

        self.b.binary(Op::Add, at, bias)
    }

    /// Adds an element as a word to a sum.
    fn add(&mut self, sum: Val, v: Val) -> Val {
        let bits = self.b.cast(Op::Bitcast, v, Scalar::int(self.elem.bits()));
        let v = self.b.resize(bits, true, Scalar::I32);
        let three = self.b.int(self.b.ty(sum), 3);
        let sum = self.b.binary(Op::Mul, sum, three);

        self.b.binary(Op::Xor, sum, v)
    }

    /// Returns the lowest bits of a word as an element.
    fn cut(&mut self, v: Val) -> Val {
        let v = self.b.resize(v, false, Scalar::int(self.elem.bits()));

        self.b.cast(Op::Bitcast, v, self.elem)
    }

    /// Reads some elements around `base`, in one of several ways.
    fn read(&mut self, x: Val, base: Val, sum: Val) -> Val {
        let one = Ty::scalar(self.elem);

        match self.rng.below(4) {
            0 => {
                // Lanes side by side.
                let at = self.near(base, -40, 40);
                let v = self.b.load(Ty::vector(self.elem, 4), x, at);
                let v = self.b.cast(Op::Bitcast, v, Scalar::int(self.elem.bits()));
                let v = self.b.resize(v, true, Scalar::I32);
                let v = self.b.reduce(Op::Add, v, 1);
                let v = self
                    .b
                    .resize(v, true, Scalar::int(self.elem.bits().max(32)));
                let v = self.b.resize(v, true, Scalar::I32);

                self.b.binary(Op::Xor, sum, v)
            }

            1 => {
                // An index far outside, unless the mask is true.
                let seven = self.b.int(self.b.ty(base), 7);
                let low = self.b.binary(Op::And, base, seven);
                let mask = self.b.binary(Op::Slt, low, seven);

                let at = self.near(base, -40, 40);
                let far = self.b.int(self.b.ty(base), i64::from(i32::MIN) + 5);
                let at = self.b.select(mask, at, far);
                let v = self.b.load_mask(one, x, at, mask);

                self.add(sum, v)
            }

            _ => {
                // Neighbors, and others.
                let mut sum = sum;

                for _ in 0..2 + self.rng.below(4) {
                    let at = self.near(base, -5, 5);
                    let v = self.b.load(one, x, at);
                    sum = self.add(sum, v);
                }

                sum
            }
        }
    }
}

/// Returns a kernel on numbers. Each point of the grid writes elements of its own.
fn numbers(seed: u64, elem: Scalar, bias: i64) -> Func {
    let mut m = Maker {
        b: Builder::new("addresses"),
        rng: Rng(seed * 0x9E37_79B9 + 3),
        elem,
        bias,
    };

    let x = m.b.param(Param::ptr("x", elem, Access::Read));
    let y = m.b.param(Param::ptr("y", elem, Access::ReadWrite));
    let z = m.b.param(Param::ptr("z", elem, Access::ReadWrite));

    let index = m.rng.pick(&[Scalar::I32, Scalar::I32, Scalar::I64]);
    let i = m.b.group_id(0);
    let i = m.b.resize(i, true, index);
    let ty = Ty::scalar(index);

    let [step, back] = [1 + m.rng.below(9) as i64, m.rng.below(200) as i64].map(|c| m.b.int(ty, c));
    let base = m.b.elem(Op::Mul, &[i, step], Flags::NSW);
    let base = m.b.elem(Op::Sub, &[base, back], Flags::NSW);

    let start = m.b.int(Ty::I32, 1);
    let mut sum = m.read(x, base, start);

    // A loop that goes along memory, and also starts below zero.
    let lo = -(m.rng.below(30) as i64);
    let hi = lo + m.rng.below(24) as i64;
    let bounds = [lo, hi, 1].map(|k| m.b.int(ty, k));
    let (open, k, now) = m.b.open(bounds, &[sum]);
    let at = m.b.elem(Op::Add, &[base, k], Flags::NSW);
    sum = m.read(x, at, now[0]);
    sum = m.b.close(open, &[sum])[0];

    // Three elements for each point.
    let three = m.b.int(ty, 3);
    let own = m.b.elem(Op::Mul, &[i, three], Flags::NSW);
    let ahead = m.b.int(ty, -(m.rng.below(60) as i64));
    let own = m.b.elem(Op::Add, &[own, ahead], Flags::NSW);

    for k in 0..3 {
        let at = m.near(own, k, k);
        let v = m.cut(sum);
        m.b.store(y, at, v);

        let odd = m.b.int(Ty::I32, 0x0101_6B3D);
        sum = m.b.binary(Op::Mul, sum, odd);
    }

    // Many points change the same element.
    let mask = m.b.int(ty, 7);
    let at = m.b.binary(Op::And, i, mask);
    let at = m.near(at, -11, 3);
    let v = m.cut(sum);
    let op = m.rng.pick(&[Op::Xor, Op::Or, Op::UMax]);

    if elem.is_int() {
        let ty = m.b.ty(v);
        m.b.push(Inst::new(Op::Atomic, ty, &[z, at, v]).with_sub(op as u8));
    }

    m.b.finish()
}

/// Returns a kernel on tiles, which threads divide.
fn tiles(seed: u64, elem: Scalar, bias: i64) -> Func {
    let mut m = Maker {
        b: Builder::new("tiles"),
        rng: Rng(seed * 0x9E37_79B9 + 7),
        elem,
        bias,
    };

    let x = m.b.param(Param::ptr("x", elem, Access::Read));
    let y = m.b.param(Param::ptr("y", elem, Access::ReadWrite));
    m.b.param(Param::ptr("z", elem, Access::ReadWrite));

    let dims = m.rng.pick(&[[8, 8], [4, 16], [16, 4], [2, 8], [7, 9]]);
    let t = m.b.tile(Scalar::I32, &dims);
    let line = m.b.tile(Scalar::I32, &[dims[1]]);
    let column = m.b.tile(Scalar::I32, &[dims[0], 1]);

    let i = m.b.group_id(0);
    let size = m.b.int(Ty::I32, i64::from(dims[0] * dims[1]));
    let own = m.b.elem(Op::Mul, &[i, size], Flags::NSW);
    let own = m.b.splat(own, t);
    let lane = m.b.iota(t);
    let own = m.b.elem(Op::Add, &[own, lane], Flags::NSW);

    // Rows of a matrix with another width.
    let [row, col] = [column, line].map(|ty| m.b.iota(ty));
    let [row, col] = [row, col].map(|v| m.b.broadcast(v, t));
    let width = m.b.int(t, 3 + m.rng.below(20) as i64);
    let wide = m.b.elem(Op::Mul, &[row, width], Flags::NSW);
    let wide = m.b.elem(Op::Add, &[wide, col], Flags::NSW);

    let mut sum = m.b.int(t, 1);

    for base in [own, wide, row] {
        let at = m.near(base, -90, 20);
        let v = m.b.load(t.with(elem), x, at);
        sum = m.add(sum, v);
    }

    let n = m.rng.below(12) as i64;
    let bounds = [0, n, 1].map(|k| m.b.int(Ty::I32, k));
    let (open, k, now) = m.b.open(bounds, &[sum]);
    let k = m.b.splat(k, t);
    let at = m.b.elem(Op::Add, &[wide, k], Flags::NSW);
    let at = m.near(at, -30, 5);
    let v = m.b.load(t.with(elem), x, at);
    sum = m.add(now[0], v);
    sum = m.b.close(open, &[sum])[0];

    let at = m.near(own, -100, 0);
    let v = m.cut(sum);
    m.b.store(y, at, v);

    m.b.finish()
}

/// Returns how many elements are before the pointer. Those of whole bytes start at an odd
/// one, so that small ones do not fill words.
fn middle(elem: Scalar) -> u64 {
    if elem.bits() < 8 { 2048 } else { 2051 }
}

/// Runs both versions of a kernel, at both levels.
fn check(make: impl Fn(i64) -> Func, elem: Scalar, seed: u64) {
    let Some(device) = device() else { return };
    let bytes = COUNT * elem.bits() as usize / 8;
    let mem = [Rng(seed + 9).bytes(bytes), vec![0; bytes], vec![0; bytes]];
    let grid = [POINTS, 1, 1];

    let want = interpret(&make(middle(elem) as i64), grid, &mem, &[]);
    let f = make(0);
    verify(&f).unwrap_or_else(|e| panic!("{e}\n{f}"));

    if is_too_large(device, &f) {
        return;
    }

    let bufs = [0, 1, 2].map(|_| device.alloc(bytes).unwrap());
    let args = bufs.map(|b| b.addr + middle(elem) * u64::from(elem.bits()) / 8);

    for level in [Level::None, Level::Balanced] {
        for (buf, data) in bufs.iter().zip(&mem) {
            device.write(*buf, 0, data).unwrap();
        }

        let (g, _) = optimize(&f, device.caps(), level).unwrap_or_else(|e| panic!("{e}\n{f}"));
        eprintln!("RUN {seed} {level:?}\n{f}\n{g}");
        let code = compile(device, &g);
        device.launch(&*code, grid, &args).unwrap();

        for (k, (buf, want)) in bufs.iter().zip(&want).enumerate() {
            let mut got = vec![0; bytes];
            device.read(*buf, 0, &mut got).unwrap();

            let at = got.iter().zip(want).position(|(a, b)| a != b);
            assert!(
                at.is_none(),
                "{seed} {level:?}: buffer {k}, byte {at:?}\n{f}\n{g}"
            );
        }
    }

    bufs.into_iter().for_each(|b| device.free(b));
}

const ELEMS: [Scalar; 9] = [
    Scalar::I32,
    Scalar::I8,
    Scalar::I16,
    Scalar::I64,
    Scalar::F32,
    Scalar::BF16,
    Scalar::int(4),
    Scalar::int(2),
    Scalar::BOOL,
];

#[test]
fn numbers_on_both_sides_of_a_pointer() {
    for seed in 0..90 {
        let elem = ELEMS[seed as usize % ELEMS.len()];
        check(|bias| numbers(seed, elem, bias), elem, seed);
    }
}

#[test]
fn tiles_on_both_sides_of_a_pointer() {
    for seed in 0..90 {
        let elem = ELEMS[seed as usize % ELEMS.len()];
        check(|bias| tiles(seed, elem, bias), elem, seed);
    }
}
