//! Compares memory layouts for instructions and operands.
//!
//! `cargo bench -p yo-yl --bench layout` prints nanoseconds for each
//! instruction. The program is a random DAG with the operand distances and the
//! mix of arities that kernels show: most operands are recent, one instruction
//! in sixteen has five operands.
//!
//! `Inst` uses `aos-20 inline-3`. It is among the fastest to build at every size,
//! reads about as fast as the others, and allocates little.

mod time;

use std::hint::black_box;

use time::{Rng, allocs, median};

/// Fills the operands that an instruction does not have.
const NONE: u32 = u32::MAX;

/// One instruction of the input program.
struct Src {
    op: u8,
    args: Vec<u32>,
}

/// Returns a random program of `n` instructions.
fn program(n: usize) -> Vec<Src> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

    (0..n)
        .map(|i| {
            let arity = match rng.below(16) {
                0 => 5,
                1..=2 => 1,
                3..=5 => 3,
                _ => 2,
            };

            // One in eight takes its operands from anywhere.
            let near = i.min(if rng.below(8) == 0 { i } else { 24 });

            let args = (0..arity)
                .map(|_| (i - rng.below(near.max(1)).min(i)).saturating_sub(1) as u32)
                .collect();

            Src {
                op: rng.below(100) as u8,
                args,
            }
        })
        .collect()
}

/// What every layout offers.
trait Layout: Default {
    const NAME: &'static str;
    fn push(&mut self, op: u8, ty: u32, args: &[u32]);
    fn len(&self) -> usize;
    fn op(&self, i: usize) -> u8;
    fn ty(&self, i: usize) -> u32;
    fn args(&self, i: usize) -> &[u32];
    fn set_arg(&mut self, i: usize, k: usize, v: u32);
}

/// 20 bytes, three inline operands, longer lists in a pool.
#[derive(Clone, Copy)]
struct Inst20 {
    op: u8,
    _flags: u8,
    len: u16,
    ty: u32,
    args: [u32; 3],
}

#[derive(Default)]
struct Aos {
    insts: Vec<Inst20>,
    pool: Vec<u32>,
}

impl Layout for Aos {
    const NAME: &'static str = "aos-20 inline-3";

    fn push(&mut self, op: u8, ty: u32, args: &[u32]) {
        let mut inline = [NONE; 3];

        if args.len() <= 3 {
            inline[..args.len()].copy_from_slice(args);
        } else {
            inline[0] = self.pool.len() as u32;
            self.pool.extend_from_slice(args);
        }

        self.insts.push(Inst20 {
            op,
            _flags: 0,
            len: args.len() as u16,
            ty,
            args: inline,
        });
    }

    fn len(&self) -> usize {
        self.insts.len()
    }

    fn op(&self, i: usize) -> u8 {
        self.insts[i].op
    }

    fn ty(&self, i: usize) -> u32 {
        self.insts[i].ty
    }

    fn args(&self, i: usize) -> &[u32] {
        let inst = &self.insts[i];
        let len = inst.len as usize;

        if len <= 3 {
            &inst.args[..len]
        } else {
            &self.pool[inst.args[0] as usize..][..len]
        }
    }

    fn set_arg(&mut self, i: usize, k: usize, v: u32) {
        let inst = &mut self.insts[i];

        if inst.len <= 3 {
            inst.args[k] = v;
        } else {
            self.pool[inst.args[0] as usize + k] = v;
        }
    }
}

/// One array for each field, three inline operands.
#[derive(Default)]
struct Soa {
    ops: Vec<u8>,
    lens: Vec<u16>,
    types: Vec<u32>,
    args: Vec<[u32; 3]>,
    pool: Vec<u32>,
}

impl Layout for Soa {
    const NAME: &'static str = "soa inline-3";

    fn push(&mut self, op: u8, ty: u32, args: &[u32]) {
        let mut inline = [NONE; 3];

        if args.len() <= 3 {
            inline[..args.len()].copy_from_slice(args);
        } else {
            inline[0] = self.pool.len() as u32;
            self.pool.extend_from_slice(args);
        }

        self.ops.push(op);
        self.lens.push(args.len() as u16);
        self.types.push(ty);
        self.args.push(inline);
    }

    fn len(&self) -> usize {
        self.ops.len()
    }

    fn op(&self, i: usize) -> u8 {
        self.ops[i]
    }

    fn ty(&self, i: usize) -> u32 {
        self.types[i]
    }

    fn args(&self, i: usize) -> &[u32] {
        let len = self.lens[i] as usize;

        if len <= 3 {
            &self.args[i][..len]
        } else {
            &self.pool[self.args[i][0] as usize..][..len]
        }
    }

    fn set_arg(&mut self, i: usize, k: usize, v: u32) {
        if self.lens[i] <= 3 {
            self.args[i][k] = v;
        } else {
            self.pool[self.args[i][0] as usize + k] = v;
        }
    }
}

/// Every operand list lies in the pool.
#[derive(Default)]
struct External {
    /// The opcode, the number of operands, the type and the place in the pool.
    insts: Vec<(u8, u16, u32, u32)>,
    pool: Vec<u32>,
}

impl Layout for External {
    const NAME: &'static str = "aos-16 external";

    fn push(&mut self, op: u8, ty: u32, args: &[u32]) {
        self.insts
            .push((op, args.len() as u16, ty, self.pool.len() as u32));
        self.pool.extend_from_slice(args);
    }

    fn len(&self) -> usize {
        self.insts.len()
    }

    fn op(&self, i: usize) -> u8 {
        self.insts[i].0
    }

    fn ty(&self, i: usize) -> u32 {
        self.insts[i].2
    }

    fn args(&self, i: usize) -> &[u32] {
        let (_, len, _, at) = self.insts[i];

        &self.pool[at as usize..][..len as usize]
    }

    fn set_arg(&mut self, i: usize, k: usize, v: u32) {
        let at = self.insts[i].3 as usize;

        self.pool[at + k] = v;
    }
}

/// The idiomatic but heavy choice: a vector in each instruction.
#[derive(Default)]
struct Boxed(Vec<(u8, u32, Vec<u32>)>);

impl Layout for Boxed {
    const NAME: &'static str = "aos-32 vec";

    fn push(&mut self, op: u8, ty: u32, args: &[u32]) {
        self.0.push((op, ty, args.to_vec()));
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn op(&self, i: usize) -> u8 {
        self.0[i].0
    }

    fn ty(&self, i: usize) -> u32 {
        self.0[i].1
    }

    fn args(&self, i: usize) -> &[u32] {
        &self.0[i].2
    }

    fn set_arg(&mut self, i: usize, k: usize, v: u32) {
        self.0[i].2[k] = v;
    }
}

/// Copies the program into a layout.
fn build<L: Layout>(src: &[Src]) -> L {
    let mut out = L::default();

    for (i, inst) in src.iter().enumerate() {
        out.push(inst.op, i as u32 & 7, &inst.args);
    }

    out
}

/// Reads only opcodes, as a filter of a pass does.
fn scan<L: Layout>(f: &L) -> usize {
    (0..f.len()).filter(|&i| f.op(i) == 7).count()
}

/// Reads an instruction, and the opcode, type and operands of its operands.
/// This is what matching a pattern of depth two reads.
fn matching<L: Layout>(f: &L) -> u64 {
    let mut sum = 0u64;

    for i in 0..f.len() {
        if f.op(i) > 90 {
            continue;
        }

        for &a in f.args(i) {
            let a = a as usize;
            sum += u64::from(f.op(a)) + u64::from(f.ty(a));
            sum += f.args(a).first().map_or(0, |&x| u64::from(x));
        }
    }

    sum
}

/// Rewrites every operand through a table.
fn rename<L: Layout>(f: &mut L, map: &[u32]) {
    for i in 0..f.len() {
        for k in 0..f.args(i).len() {
            let v = f.args(i)[k];
            f.set_arg(i, k, map[v as usize]);
        }
    }
}

/// Measures one layout, and prints a line.
fn run<L: Layout>(src: &[Src]) {
    let n = src.len();
    let construct = median(n, || build::<L>(src));
    let (count, bytes) = allocs(|| build::<L>(src));

    let mut f = build::<L>(src);
    let traverse = median(n, || scan(black_box(&f)));
    let pattern = median(n, || matching(black_box(&f)));

    let map: Vec<u32> = (0..n as u32).collect();
    let mutate = median(n, || rename(black_box(&mut f), &map));

    println!(
        "{n:>8} {:<16} build {construct:>6.2}  scan {traverse:>5.2}  match {pattern:>6.2}  \
         rename {mutate:>5.2}  allocs {count:>7}  bytes/inst {:>5.1}",
        L::NAME,
        bytes as f64 / n as f64
    );
}

fn main() {
    for n in [100, 10_000, 1_000_000] {
        let src = program(n);

        run::<Aos>(&src);
        run::<Soa>(&src);
        run::<External>(&src);
        run::<Boxed>(&src);
    }
}
