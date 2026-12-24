//! The reference interpreter.
//!
//! It runs grid points one after another and tracks poison, so that tests can
//! compare optimized and generated code with the semantics of the program.

use std::fmt;

use crate::{Blk, Class, Flags, Func, Inst, Op, Scalar, Ty, Val, eval, fold::sext};

/// An argument of a kernel.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    /// The memory with an index in [`Machine::mem`], from a byte offset on.
    Mem(usize, usize),
    /// The bits of a number.
    Bits(u64),
}

/// Why a kernel stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trap {
    /// Memory outside of the buffer was touched.
    Bounds(Val, i64),
    /// The result of an operation is undefined, or depends on poison.
    Undefined(Val),
    /// The interpreter cannot run the operation.
    Unsupported(Op),
}

impl fmt::Display for Trap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bounds(v, at) => write!(f, "%{}: element {at} is out of bounds", v.0),
            Self::Undefined(v) => write!(f, "%{}: undefined", v.0),
            Self::Unsupported(op) => write!(f, "cannot interpret {op:?}"),
        }
    }
}

impl std::error::Error for Trap {}

/// The elements of a value. `None` is poison.
type Lanes = Vec<Option<u64>>;

/// Memory, and the state of one run.
#[derive(Clone, Debug, Default)]
pub struct Machine {
    /// The buffers that arguments refer to.
    pub mem: Vec<Vec<u8>>,
    vals: Vec<Lanes>,
    id: [u32; 3],
    grid: [u32; 3],
}

const OFFSET: u32 = 40;

impl Machine {
    /// Returns a machine with the given buffers.
    pub fn new(mem: Vec<Vec<u8>>) -> Self {
        Self {
            mem,
            ..Self::default()
        }
    }

    /// Runs a kernel for every point of a grid.
    pub fn run(&mut self, f: &Func, grid: [u32; 3], args: &[Arg]) -> Result<(), Trap> {
        assert_eq!(
            args.len(),
            f.params.len(),
            "one argument for each parameter"
        );
        self.vals = vec![Vec::new(); f.len()];
        self.grid = grid;
        for (k, arg) in args.iter().enumerate() {
            let bits = match *arg {
                Arg::Mem(at, offset) => (at as u64) << OFFSET | offset as u64,
                Arg::Bits(bits) => bits & f.params[k].elem.mask(),
            };
            self.vals[k] = vec![Some(bits)];
        }
        for v in (0..f.len() as u32).map(Val) {
            if let Some(bits) = f.bits(v) {
                self.vals[v.idx()] = vec![Some(bits); f.count(f.ty(v)) as usize];
            }
        }

        let buffers = self.mem.len();
        for z in 0..grid[2] {
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    self.id = [x, y, z];
                    self.block(f, Blk::ENTRY)?;
                    self.mem.truncate(buffers);
                }
            }
        }

        Ok(())
    }

    /// Runs a block, and returns what it gives.
    fn block(&mut self, f: &Func, b: Blk) -> Result<Vec<Lanes>, Trap> {
        for &v in &f.block(b).insts {
            let inst = f.inst(v);
            if inst.op == Op::Yield {
                return Ok(self.all(f.args(v)));
            }
            if inst.op.has(Class::FLOW) {
                self.flow(f, v)?;
            } else {
                let out = self.inst(f, v, inst)?;
                self.vals[v.idx()] = out;
            }
        }

        Ok(Vec::new())
    }

    fn all(&self, vals: &[Val]) -> Vec<Lanes> {
        vals.iter().map(|a| self.vals[a.idx()].clone()).collect()
    }

    fn set(&mut self, to: impl Iterator<Item = Val>, from: Vec<Lanes>) {
        for (p, v) in to.zip(from) {
            self.vals[p.idx()] = v;
        }
    }

    fn one(&self, at: Val, v: Val) -> Result<u64, Trap> {
        self.vals[v.idx()][0].ok_or(Trap::Undefined(at))
    }

    fn flow(&mut self, f: &Func, v: Val) -> Result<(), Trap> {
        let inst = f.inst(v);
        let args = f.args(v);
        let out = match inst.op {
            Op::Loop => {
                let elem = f.ty(args[0]).elem();
                let bound = |m: &Self, k: usize| Ok(sext(elem, m.one(v, args[k])?));
                let (mut i, hi, step) = (bound(self, 0)?, bound(self, 1)?, bound(self, 2)?);
                if step <= 0 {
                    return Err(Trap::Undefined(v));
                }
                let mut carried = self.all(&args[3..]);
                while i < hi {
                    let mut params = f.block(inst.body()).params();
                    let counter = params.next().expect("a loop has a counter");
                    self.vals[counter.idx()] = vec![Some(i as u64 & elem.mask())];
                    self.set(params, carried);
                    carried = self.block(f, inst.body())?;
                    i += step;
                }
                carried
            }
            Op::Repeat => {
                let mut carried = self.all(args);
                loop {
                    self.set(f.block(inst.body()).params(), carried);
                    let mut out = self.block(f, inst.body())?;
                    let go = out.remove(0)[0].ok_or(Trap::Undefined(v))?;
                    carried = out;
                    if go == 0 {
                        break;
                    }
                }
                carried
            }
            _ => {
                let arm = usize::from(self.one(v, args[0])? == 0);
                self.block(f, inst.arms()[arm])?
            }
        };
        self.set(f.results(v), out);

        Ok(())
    }

    fn inst(&mut self, f: &Func, v: Val, inst: &Inst) -> Result<Lanes, Trap> {
        let args = f.args(v);
        let ty = inst.ty;
        let count = f.count(ty) as usize;
        if inst.op.has(Class::ELEM) {
            return Ok(self.elements(f, inst, args, count));
        }

        Ok(match inst.op {
            Op::Splat => vec![self.vals[args[0].idx()][0]; count],
            Op::Iota => (0..count as u64)
                .map(|k| Some(k & ty.elem().mask()))
                .collect(),
            Op::Extract => vec![self.vals[args[0].idx()][inst.imm() as usize]],
            Op::Insert => {
                let mut out = self.vals[args[0].idx()].clone();
                out[inst.imm() as usize] = self.vals[args[1].idx()][0];
                out
            }
            Op::Reshape => self.vals[args[0].idx()].clone(),
            Op::Broadcast => {
                let to = f.shape(ty);
                let strides = to.strides_from(f.shape(f.ty(args[0])));
                self.pick(args[0], to.dims(), &strides)
            }
            Op::Permute => {
                let inner = f.shape(f.ty(args[0])).strides();
                let dims = f.shape(ty).dims();
                let strides: Vec<u32> = (0..dims.len())
                    .map(|k| inner[(inst.imm() >> (4 * k) & 15) as usize])
                    .collect();
                self.pick(args[0], dims, &strides)
            }
            Op::Reduce => self.reduce(f, inst, args[0], count),
            Op::Scan => {
                let row = f.shape(ty).dims().last().copied().unwrap_or(1) as usize;
                let mut out = self.vals[args[0].idx()].clone();
                for k in (0..out.len()).filter(|k| k % row != 0) {
                    out[k] = combine(inst.monoid(), ty.elem(), out[k - 1], out[k]);
                }
                out
            }
            Op::GroupId => vec![Some(u64::from(self.id[inst.sub as usize]))],
            Op::Grid => vec![Some(u64::from(self.grid[inst.sub as usize]))],
            Op::Alloc => {
                let bits = inst.imm() as usize * Scalar::from_code(inst.sub).bits() as usize;
                self.mem.push(vec![0xAA; bits.div_ceil(8)]);
                vec![Some((self.mem.len() as u64 - 1) << OFFSET)]
            }
            Op::Assume => {
                if self.one(v, args[0])? == 0 {
                    return Err(Trap::Undefined(v));
                }
                Vec::new()
            }
            Op::Load | Op::LoadMask | Op::Store | Op::StoreMask | Op::Atomic | Op::Cas => {
                self.memory(f, v, inst, args)?
            }
            op => return Err(Trap::Unsupported(op)),
        })
    }

    fn elements(&self, f: &Func, inst: &Inst, args: &[Val], count: usize) -> Lanes {
        let from = f.ty(args[usize::from(inst.op == Op::Select)]).elem();
        (0..count)
            .map(|k| {
                if inst.op == Op::Select {
                    // The operand that is not chosen may be poison.
                    let arm = if self.vals[args[0].idx()][k]? == 1 {
                        1
                    } else {
                        2
                    };
                    return self.vals[args[arm].idx()][k];
                }
                let mut vals = [0; 3];
                for (slot, a) in vals.iter_mut().zip(args) {
                    *slot = self.vals[a.idx()][k]?;
                }
                let vals = &vals[..args.len()];
                let out = eval(inst.op, from, inst.ty.elem(), vals)?;

                kept(inst.op, inst.flags, from, vals).then_some(out)
            })
            .collect()
    }

    fn pick(&self, from: Val, dims: &[u32], strides: &[u32]) -> Lanes {
        let from = &self.vals[from.idx()];
        let total: u32 = dims.iter().product();
        (0..total)
            .map(|mut k| {
                let mut at = 0;
                for (d, s) in dims.iter().zip(strides).rev() {
                    at += k % d * s;
                    k /= d;
                }
                from[at as usize]
            })
            .collect()
    }

    fn reduce(&self, f: &Func, inst: &Inst, arg: Val, count: usize) -> Lanes {
        let from = f.ty(arg);
        let elem = from.elem();
        let mut out = vec![Some(inst.monoid().identity(elem)); count];
        for (k, &v) in self.vals[arg.idx()].iter().enumerate() {
            let (mut k, mut at, mut size) = (k as u32, 0, 1);
            for (axis, d) in f.shape(from).dims().iter().enumerate().rev() {
                if inst.imm() >> axis & 1 == 0 {
                    at += k % d * size;
                    size *= d;
                }
                k /= d;
            }
            out[at as usize] = combine(inst.monoid(), elem, out[at as usize], v);
        }

        out
    }

    fn memory(&mut self, f: &Func, v: Val, inst: &Inst, args: &[Val]) -> Result<Lanes, Trap> {
        let reads = matches!(inst.op, Op::Load | Op::LoadMask);
        let ty = if reads { inst.ty } else { f.ty(args[2]) };
        let mask = matches!(inst.op, Op::LoadMask | Op::StoreMask).then(|| args[args.len() - 1]);
        let ptr = self.one(v, args[0])?;
        let index = f.ty(args[1]);
        let mut out = Lanes::new();

        for k in 0..f.count(ty) as usize {
            if let Some(mask) = mask
                && self.vals[mask.idx()][k].ok_or(Trap::Undefined(v))? == 0
            {
                out.push(Some(0));
                continue;
            }
            // A scalar index with a vector addresses neighbors.
            let near = index.is_scalar() && ty.is_vector();
            let at = self.vals[args[1].idx()][if near { 0 } else { k }];
            let mut at = sext(index.elem(), at.ok_or(Trap::Undefined(v))?);
            if near {
                at += k as i64;
            }

            let old = self.read(v, ptr, at, ty.elem())?;
            if reads {
                out.push(Some(old));
                continue;
            }
            let arg = |n: usize| self.vals[args[n].idx()][k].ok_or(Trap::Undefined(v));
            let new = arg(2)?;
            let new = match inst.op {
                Op::Atomic if inst.monoid() != Op::Select => {
                    eval(inst.monoid(), ty.elem(), ty.elem(), &[old, new])
                        .ok_or(Trap::Undefined(v))?
                }
                Op::Cas if old == new => arg(3)?,
                Op::Cas => old,
                _ => new,
            };
            self.write(ptr, at, ty.elem(), new);
            out.push(Some(old));
        }

        Ok(if inst.ty == Ty::VOID { Vec::new() } else { out })
    }

    fn read(&self, v: Val, ptr: u64, at: i64, elem: Scalar) -> Result<u64, Trap> {
        let mem = &self.mem[(ptr >> OFFSET) as usize];
        let bits = i64::from(elem.bits());
        let start = (ptr & ((1 << OFFSET) - 1)) as i64 * 8 + at * bits;
        if at < 0 || start + bits > mem.len() as i64 * 8 {
            return Err(Trap::Bounds(v, at));
        }

        Ok((0..bits).fold(0, |out, k| {
            let bit = (start + k) as usize;
            out | u64::from(mem[bit / 8] >> (bit % 8) & 1) << k
        }))
    }

    fn write(&mut self, ptr: u64, at: i64, elem: Scalar, new: u64) {
        let mem = &mut self.mem[(ptr >> OFFSET) as usize];
        let bits = i64::from(elem.bits());
        let start = (ptr & ((1 << OFFSET) - 1)) as i64 * 8 + at * bits;
        for k in 0..bits {
            let bit = (start + k) as usize;
            mem[bit / 8] = mem[bit / 8] & !(1 << (bit % 8)) | ((new >> k & 1) as u8) << (bit % 8);
        }
    }
}

fn combine(op: Op, elem: Scalar, a: Option<u64>, b: Option<u64>) -> Option<u64> {
    eval(op, elem, elem, &[a?, b?])
}

/// Returns whether the operands keep what the flags of an integer operation promise.
fn kept(op: Op, flags: Flags, elem: Scalar, args: &[u64]) -> bool {
    if !op.has(Class::INT) || flags == Flags::NONE || args.len() != 2 {
        return true;
    }
    let bits = elem.bits();
    let (a, b) = (u128::from(args[0]), u128::from(args[1]));
    let (sa, sb) = (
        i128::from(sext(elem, args[0])),
        i128::from(sext(elem, args[1])),
    );
    let fits = |v: i128| v >= -(1 << (bits - 1)) && v < 1 << (bits - 1);
    let (nsw, nuw) = match op {
        Op::Add => (fits(sa + sb), (a + b) >> bits == 0),
        Op::Sub => (fits(sa - sb), a >= b),
        Op::Mul => (fits(sa * sb), (a * b) >> bits == 0),
        Op::Shl => (fits(sa << sb), (a << b) >> bits == 0),
        _ => (true, true),
    };
    let exact = match op {
        Op::UDiv => a % b == 0,
        Op::SDiv => sa % sb == 0,
        Op::LShr | Op::AShr => (a >> b) << b == a,
        _ => true,
    };

    (nsw || !flags.has(Flags::NSW))
        && (nuw || !flags.has(Flags::NUW))
        && (exact || !flags.has(Flags::EXACT))
        && (op != Op::Or || a & b == 0 || !flags.has(Flags::DISJOINT))
}
