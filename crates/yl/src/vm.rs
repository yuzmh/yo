//! The reference interpreter.
//!
//! It runs grid points one after another and tracks poison, so that tests can
//! compare optimized and generated code with the semantics of the program.

use std::fmt;

use crate::{Blk, Class, Flags, Func, Inst, Op, Scalar, Ty, Val, eval};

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

/// The bits of a pointer that hold an offset in bytes. Those above are the index of
/// the memory.
const OFFSET: u32 = 40;

/// Memory, and the state of one run.
///
/// ```
/// use yo_yl::{Access, Arg, Builder, Machine, Op, Param, Scalar, Ty};
///
/// let mut b = Builder::new("twice");
/// let x = b.param(Param::ptr("x", Scalar::I8, Access::ReadWrite));
/// let i = b.group_id(0);
/// let v = b.load(Ty::scalar(Scalar::I8), x, i);
/// let v = b.binary(Op::Add, v, v);
/// b.store(x, i, v);
///
/// let mut m = Machine::new(vec![vec![1, 2, 3]]);
/// m.run(&b.finish(), [3, 1, 1], &[Arg::Mem(0, 0)])?;
///
/// assert_eq!(m.mem[0], [2, 4, 6]);
/// # Ok::<_, yo_yl::Trap>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct Machine {
    /// The buffers that arguments refer to. During a grid point, the memory that it
    /// allocated follows them.
    pub mem: Vec<Vec<u8>>,

    /// The current elements of each value.
    vals: Vec<Lanes>,

    /// The grid point.
    id: [u32; 3],

    /// The extent of the grid.
    grid: [u32; 3],
}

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
        let count = f.params.len();
        assert_eq!(args.len(), count, "one argument for each parameter");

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
            let op = f.inst(v).op;

            if op == Op::Yield {
                return Ok(self.all(f.args(v)));
            }

            if op.has(Class::FLOW) {
                self.flow(f, v)?;
            } else {
                self.vals[v.idx()] = self.inst(f, v)?;
            }
        }

        Ok(Vec::new())
    }

    /// Returns the elements of several values.
    fn all(&self, vals: &[Val]) -> Vec<Lanes> {
        vals.iter().map(|v| self.vals[v.idx()].clone()).collect()
    }

    /// Sets the elements of several values.
    fn set(&mut self, to: impl Iterator<Item = Val>, from: Vec<Lanes>) {
        for (v, lanes) in to.zip(from) {
            self.vals[v.idx()] = lanes;
        }
    }

    /// Returns the scalar `v`, which the instruction `at` needs without poison.
    fn one(&self, at: Val, v: Val) -> Result<u64, Trap> {
        self.vals[v.idx()][0].ok_or(Trap::Undefined(at))
    }

    /// Runs a loop or condition, and sets its results.
    fn flow(&mut self, f: &Func, v: Val) -> Result<(), Trap> {
        let inst = f.inst(v);
        let args = f.args(v);

        let out = match inst.op {
            Op::Loop => {
                let elem = f.ty(args[0]).elem();
                let bound = |k: usize| Ok(elem.signed(self.one(v, args[k])?));
                let (mut i, hi, step) = (bound(0)?, bound(1)?, bound(2)?);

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

                    // Beyond 64 bits is beyond every end.
                    i = i.saturating_add(step);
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

    /// Runs an instruction without blocks, and returns the elements of its result.
    fn inst(&mut self, f: &Func, v: Val) -> Result<Lanes, Trap> {
        let inst = f.inst(v);
        let args = f.args(v);

        let ty = inst.ty;
        let count = f.count(ty) as usize;

        if inst.op.has(Class::ELEM) {
            return Ok(self.elements(f, inst, args, count));
        }

        let lanes = |k: usize| &self.vals[args[k].idx()];

        Ok(match inst.op {
            Op::Splat => vec![lanes(0)[0]; count],
            Op::Extract => vec![lanes(0)[inst.imm() as usize]],
            Op::Reshape => lanes(0).clone(),

            Op::Iota => (0..count as u64)
                .map(|k| Some(k & ty.elem().mask()))
                .collect(),

            Op::Insert => {
                let mut out = lanes(0).clone();
                out[inst.imm() as usize] = lanes(1)[0];

                out
            }

            Op::Lookup => {
                let lane = |k: &Option<u64>| *lanes(0).get((*k)? as usize)?;

                lanes(1).iter().map(lane).collect()
            }

            Op::Compress => compress(lanes(0), lanes(1)),

            Op::Broadcast => {
                let to = f.shape(ty);
                let strides = to.strides_from(f.shape(f.ty(args[0])));

                pick(lanes(0), to.dims(), &strides)
            }

            Op::Permute => {
                let inner = f.shape(f.ty(args[0])).strides();
                let dims = f.shape(ty).dims();

                let strides: Vec<u32> = (0..dims.len()).map(|k| inner[inst.source(k)]).collect();

                pick(lanes(0), dims, &strides)
            }

            Op::Reduce => self.reduce(f, inst, args[0], count),

            Op::Scan => {
                let row = f.shape(ty).dims().last().copied().unwrap_or(1) as usize;
                let mut out = lanes(0).clone();

                for k in (0..out.len()).filter(|k| k % row != 0) {
                    out[k] = combine(inst.monoid(), ty.elem(), out[k - 1], out[k]);
                }

                out
            }

            Op::GroupId => vec![Some(u64::from(self.id[inst.sub as usize]))],
            Op::Grid => vec![Some(u64::from(self.grid[inst.sub as usize]))],

            Op::Alloc => {
                let bits = inst.imm() as usize * Scalar::from_code(inst.sub).bits() as usize;
                let at = self.mem.len() as u64;
                self.mem.push(vec![0xAA; bits.div_ceil(8)]);

                vec![Some(at << OFFSET)]
            }

            Op::Assume => {
                if self.one(v, args[0])? == 0 {
                    return Err(Trap::Undefined(v));
                }

                Vec::new()
            }

            Op::Load | Op::LoadMask | Op::Store | Op::StoreMask | Op::Atomic | Op::Cas => {
                self.memory(f, v)?
            }

            op => return Err(Trap::Unsupported(op)),
        })
    }

    /// Evaluates an operation that works on each element.
    fn elements(&self, f: &Func, inst: &Inst, args: &[Val], count: usize) -> Lanes {
        let lane = |n: usize, k: usize| self.vals[args[n].idx()][k];

        // The operand that is not chosen may be poison.
        if inst.op == Op::Select {
            return (0..count)
                .map(|k| lane(if lane(0, k)? == 1 { 1 } else { 2 }, k))
                .collect();
        }

        let from = f.ty(args[0]).elem();

        (0..count)
            .map(|k| {
                let mut vals = [0; 3];

                for (n, slot) in vals[..args.len()].iter_mut().enumerate() {
                    *slot = lane(n, k)?;
                }

                let vals = &vals[..args.len()];
                let out = eval(inst.op, from, inst.ty.elem(), vals)?;

                kept(inst.op, inst.flags, from, vals).then_some(out)
            })
            .collect()
    }

    /// Combines the elements of `arg` into `count` results.
    fn reduce(&self, f: &Func, inst: &Inst, arg: Val, count: usize) -> Lanes {
        let from = f.ty(arg);
        let elem = from.elem();
        let monoid = inst.monoid();

        let mut out = vec![Some(monoid.identity(elem)); count];

        for (k, &v) in self.vals[arg.idx()].iter().enumerate() {
            // The place of the result, from the dimensions that stay.
            let (mut rest, mut at, mut size) = (k as u32, 0, 1);

            for (axis, d) in f.shape(from).dims().iter().enumerate().rev() {
                if inst.imm() >> axis & 1 == 0 {
                    at += rest % d * size;
                    size *= d;
                }

                rest /= d;
            }

            let slot = &mut out[at as usize];
            *slot = combine(monoid, elem, *slot, v);
        }

        out
    }

    /// Runs an access to memory, and returns what it read.
    fn memory(&mut self, f: &Func, v: Val) -> Result<Lanes, Trap> {
        let inst = f.inst(v);
        let args = f.args(v);

        let reads = matches!(inst.op, Op::Load | Op::LoadMask);
        let masked = matches!(inst.op, Op::LoadMask | Op::StoreMask);

        let ty = if reads { inst.ty } else { f.ty(args[2]) };
        let elem = ty.elem();
        let index = f.ty(args[1]);

        // A scalar index with a vector addresses neighbors.
        let near = index.is_scalar() && ty.is_vector();

        let ptr = self.one(v, args[0])?;
        let mut out = Lanes::new();

        for k in 0..f.count(ty) as usize {
            let arg = |n: usize, k: usize| self.vals[args[n].idx()][k].ok_or(Trap::Undefined(v));

            if masked && arg(args.len() - 1, k)? == 0 {
                out.push(Some(0));
                continue;
            }

            let at = if near {
                index.elem().signed(arg(1, 0)?) + k as i64
            } else {
                index.elem().signed(arg(1, k)?)
            };

            let old = self.read(v, ptr, at, elem)?;
            out.push(Some(old));

            if reads {
                continue;
            }

            let given = arg(2, k)?;

            let new = match inst.op {
                Op::Atomic if inst.monoid() != Op::Select => {
                    eval(inst.monoid(), elem, elem, &[old, given]).ok_or(Trap::Undefined(v))?
                }

                Op::Cas if old == given => arg(3, k)?,
                Op::Cas => old,
                _ => given,
            };

            self.write(ptr, at, elem, new);
        }

        Ok(if inst.ty == Ty::VOID { Vec::new() } else { out })
    }

    /// Reads the element `at` for the instruction `v`.
    fn read(&self, v: Val, ptr: u64, at: i64, elem: Scalar) -> Result<u64, Trap> {
        let (buffer, start) = locate(ptr, at, elem);
        let mem = &self.mem[buffer];
        let bits = i64::from(elem.bits());

        if at < 0 || start + bits > mem.len() as i64 * 8 {
            return Err(Trap::Bounds(v, at));
        }

        Ok((0..bits).fold(0, |out, k| {
            let bit = (start + k) as usize;

            out | u64::from(mem[bit / 8] >> (bit % 8) & 1) << k
        }))
    }

    /// Writes the element `at`, which [`read`](Self::read) found within bounds.
    fn write(&mut self, ptr: u64, at: i64, elem: Scalar, new: u64) {
        let (buffer, start) = locate(ptr, at, elem);
        let mem = &mut self.mem[buffer];

        for k in 0..i64::from(elem.bits()) {
            let bit = (start + k) as usize;
            let byte = &mut mem[bit / 8];

            *byte = *byte & !(1 << (bit % 8)) | ((new >> k & 1) as u8) << (bit % 8);
        }
    }
}

/// Returns the index of the memory that a pointer leads to, and the first bit of the
/// element `at` in it.
fn locate(ptr: u64, at: i64, elem: Scalar) -> (usize, i64) {
    let offset = (ptr & ((1 << OFFSET) - 1)) as i64;

    (
        (ptr >> OFFSET) as usize,
        offset * 8 + at * i64::from(elem.bits()),
    )
}

/// Returns elements for a tile with extents `dims`, which lie in `from` at the
/// distances `strides`.
fn pick(from: &Lanes, dims: &[u32], strides: &[u32]) -> Lanes {
    let total: u32 = dims.iter().product();

    (0..total)
        .map(|k| {
            let (mut rest, mut at) = (k, 0);

            for (d, s) in dims.iter().zip(strides).rev() {
                at += rest % d * s;
                rest /= d;
            }

            from[at as usize]
        })
        .collect()
}

/// Returns the lanes where a mask is true, then zeros. A mask with poison leaves the
/// place of every lane open.
fn compress(from: &Lanes, mask: &Lanes) -> Lanes {
    if mask.contains(&None) {
        return vec![None; from.len()];
    }

    let mut out: Lanes = (from.iter().zip(mask))
        .filter_map(|(&v, &m)| (m == Some(1)).then_some(v))
        .collect();
    out.resize(from.len(), Some(0));

    out
}

/// Combines two elements. Poison spreads.
fn combine(op: Op, elem: Scalar, a: Option<u64>, b: Option<u64>) -> Option<u64> {
    eval(op, elem, elem, &[a?, b?])
}

/// Returns whether the operands keep what the flags of an integer operation promise.
/// The operation itself has to be defined for them.
fn kept(op: Op, flags: Flags, elem: Scalar, args: &[u64]) -> bool {
    if !op.has(Class::INT) || flags == Flags::NONE || args.len() != 2 {
        return true;
    }

    let bits = elem.bits();
    let signed = |v: u64| i128::from(elem.signed(v));
    let (a, b) = (u128::from(args[0]), u128::from(args[1]));
    let (sa, sb) = (signed(args[0]), signed(args[1]));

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

    let disjoint = op != Op::Or || a & b == 0;

    (nsw || !flags.has(Flags::NSW))
        && (nuw || !flags.has(Flags::NUW))
        && (exact || !flags.has(Flags::EXACT))
        && (disjoint || !flags.has(Flags::DISJOINT))
}
