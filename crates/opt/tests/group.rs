//! The threads of a group in step, with a check for races.

use std::collections::HashMap;

use yo_yl::{Blk, Class, Func, Inst, Op, Scalar, Val, eval};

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

/// Runs all threads of a group for some grid points, one after another. Returns the memory
/// behind the parameters, which are all pointers.
pub fn run(f: &Func, mem: &[Vec<u8>], points: u64) -> Vec<Vec<u8>> {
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

    for (k, bytes) in mem.iter().enumerate() {
        let cell = |b: &[u8; 4]| Cell {
            bits: u32::from_le_bytes(*b).into(),
            ..Cell::default()
        };
        let cells = bytes.as_chunks().0.iter().map(cell).collect();
        group.mem.insert(Val(k as u32), cells);
    }

    let all: Vec<usize> = (0..threads).collect();

    for point in 0..points {
        // Points do not wait for each other, and have to be apart.
        group.mem.values_mut().flatten().for_each(Cell::settle);

        group.point = point;
        group.block(Blk::ENTRY, &all);
    }

    let bytes = |k| {
        let cells: &Vec<Cell> = &group.mem[&Val(k as u32)];

        cells
            .iter()
            .flat_map(|c| (c.bits as u32).to_le_bytes())
            .collect()
    };

    (0..mem.len()).map(bytes).collect()
}
