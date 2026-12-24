//! Random kernels.

use yo_yl::{Access, Builder, Class, Flags, Func, Op, Param, Scalar, Ty, Val};

/// The kernels are the same in every run.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;

        self.0
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// The type of most values, small enough to meet its limits often.
const INT: Scalar = Scalar::I8;

/// Appends random operations. `ints` and `bools` hold what is in scope.
fn grow(b: &mut Builder, rng: &mut Rng, ints: &mut Vec<Val>, bools: &mut Vec<Val>, n: usize) {
    let ops: Vec<Op> = (Op::ALL.iter().copied())
        .filter(|o| o.has(Class::ELEM | Class::INT) && !o.has(Class::CAST) && !o.has(Class::TRAP))
        // Products of parts take words.
        .filter(|o| !o.is_dot())
        .collect();
    let t = Ty::scalar(INT);

    for _ in 0..n {
        let near = |rng: &mut Rng, l: &[Val]| {
            let skip = if rng.below(3) == 0 {
                0
            } else {
                l.len().saturating_sub(5)
            };

            l[skip + rng.below(l.len() - skip)]
        };

        match rng.below(12) {
            0 => {
                let c = near(rng, bools);
                let v = b.select(c, near(rng, ints), near(rng, ints));
                ints.push(v);
            }

            1 => {
                let op = rng.pick(&[Op::And, Op::Or, Op::Xor]);
                let v = b.binary(op, near(rng, bools), near(rng, bools));
                bools.push(v);
            }

            2 => {
                let v = near(rng, ints);
                let v = b.cast(rng.pick(&[Op::Zext, Op::Sext]), v, Scalar::I16);
                let c = b.int(Ty::scalar(Scalar::I16), rng.next() as i64 & 0xFFF);
                let v = b.binary(rng.pick(&[Op::Add, Op::Mul, Op::And]), v, c);

                ints.push(b.cast(Op::Trunc, v, INT));
            }

            3 => {
                let v = b.cast(rng.pick(&[Op::Zext, Op::Sext]), near(rng, bools), INT);
                ints.push(v);
            }

            4 => {
                let c = rng.pick(&[0, 1, 2, 3, 7, 8, 15, 16, -1, -2, 127, -128, 5]);
                ints.push(b.int(t, c));
            }

            5 => {
                // A division whose divisor is never zero or -1.
                let one = b.int(t, 1);
                let low = b.int(t, 63);
                let d = b.binary(Op::And, near(rng, ints), low);
                let d = b.binary(Op::Or, d, one);

                let op = rng.pick(&[Op::UDiv, Op::SDiv, Op::URem, Op::SRem]);
                ints.push(b.binary(op, near(rng, ints), d));
            }

            _ => {
                let op = rng.pick(&ops);
                let mut args = vec![near(rng, ints)];

                if matches!(op, Op::Shl | Op::LShr | Op::AShr) {
                    let seven = b.int(t, 7);
                    let v = near(rng, ints);
                    args.push(b.binary(Op::And, v, seven));
                }

                while args.len() < op.arity() {
                    args.push(near(rng, ints));
                }

                let v = b.elem(op, &args, Flags::NONE);

                if op.has(Class::CMP) {
                    bools.push(v);
                } else {
                    ints.push(v);
                }
            }
        }
    }
}

/// A kernel with arithmetic, memory, a condition and a loop.
pub fn random(seed: u64) -> Func {
    let mut rng = Rng(seed * 0x9E37_79B9 + 1);
    let t = Ty::scalar(INT);

    let mut b = Builder::new("random");
    let x = b.param(Param::ptr("x", INT, Access::ReadWrite));
    let s = b.param(Param::scalar("s", INT));
    let r = b.param(Param::ranged("r", INT, 1, 9));

    let i = b.group_id(0);
    let eight = b.int(Ty::I32, 8);
    let base = b.binary(Op::Mul, i, eight);

    let mut ints = vec![s, r];
    let mut slots = Vec::new();

    for k in 0..4 {
        let k = b.int(Ty::I32, k);
        let at = b.binary(Op::Add, base, k);
        slots.push(at);

        ints.push(b.load(t, x, at));
    }

    let c = b.binary(Op::Ult, ints[2], ints[3]);
    let mut bools = vec![c];

    let n = 3 + rng.below(20);
    grow(&mut b, &mut rng, &mut ints, &mut bools, n);

    if rng.below(2) == 0 {
        let cond = *bools.last().unwrap();
        let (ints0, bools0) = (ints.clone(), bools.clone());
        let mut seed = Rng(rng.next() | 1);
        let store = rng.below(2) == 0;
        let slot = slots[rng.below(4)];

        let arm = |b: &mut Builder, rng: &mut Rng| {
            let (mut ints, mut bools) = (ints0.clone(), bools0.clone());
            let n = 1 + rng.below(8);
            grow(b, rng, &mut ints, &mut bools, n);

            if store {
                b.store(x, slot, *ints.last().unwrap());
            }

            vec![*ints.last().unwrap()]
        };

        let mut other = Rng(seed.next());
        let out = b.branch(cond, |b| arm(b, &mut seed), |b| arm(b, &mut other));

        ints.extend(out);
    }
    if rng.below(2) == 0 {
        let bounds = [0, rng.below(5) as i64, 1].map(|v| b.int(Ty::I32, v));
        let init = [ints[ints.len() - 1], ints[ints.len() - 2], ints[0]];
        let (ints0, bools0) = (ints.clone(), bools.clone());
        let mut inner = Rng(rng.next() | 1);
        let slot = slots[rng.below(4)];

        let out = b.for_loop(bounds, &init, Flags::NONE, |b, k, c| {
            let (mut ints, mut bools) = (ints0, bools0);
            ints.push(b.load(t, x, slot));
            ints.push(b.cast(Op::Trunc, k, INT));
            ints.extend(c);

            let n = 1 + inner.below(12);
            grow(b, &mut inner, &mut ints, &mut bools, n);

            b.store(x, slot, ints[ints.len() - 1]);

            vec![ints[ints.len() - 1], c[0], c[2]]
        });

        ints.extend(out);
    }

    for (k, &slot) in slots.iter().enumerate() {
        let v = ints[ints.len() - 1 - k];
        b.store(x, slot, v);
    }

    b.finish()
}
