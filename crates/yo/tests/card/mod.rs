//! A graphics card that exists only here.
//!
//! It is a device for tests that behaves as differently from a CPU as a real card may:
//!
//! - The host cannot see its memory.
//! - Launches, writes and frees wait in a queue, until something reads or synchronizes.
//! - Groups have threads, which run in step. An element that two threads touch without a
//!   barrier between them, or two groups at all, is an error if one of them writes and
//!   the accesses are not atomic. So are accesses outside of the memory.

use std::{
    any::Any,
    collections::BTreeMap,
    mem,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use yo::{Caps, Error, Kind, Result};
use yo_device::{Code, Device, Mem};
use yo_yl::{Blk, Class, Func, Inst, Op, Scalar, Space, Val, eval};

/// What an undefined result is here.
const GARBAGE: u64 = 0x0BAD_F00D_0BAD_F00D;

/// The first address of memory that belongs to a group or thread.
const LOCAL: u64 = 1 << 48;

pub struct Card {
    caps: Caps,
    state: Mutex<State>,

    /// The most instructions of a kernel so far.
    longest: AtomicUsize,
}

/// Memory, and what has not happened yet.
#[derive(Default)]
struct State {
    next: u64,
    heap: BTreeMap<u64, Buffer>,
    queue: Vec<Task>,

    /// The groups that ran so far.
    groups: u32,
}

enum Task {
    Write(u64, usize, Vec<u8>),
    Launch(Arc<Func>, [u32; 3], Vec<u64>),
    Free(u64),
}

struct Buffer {
    bytes: Vec<u8>,

    /// Who touched each byte.
    marks: Vec<[Mark; 2]>,
}

impl Buffer {
    fn new(bytes: usize) -> Self {
        Self {
            bytes: vec![0xAA; bytes],
            marks: vec![[Mark::default(); 2]; bytes],
        }
    }
}

/// The last access of a kind: the group, the time between two barriers and the thread.
#[derive(Clone, Copy, Default)]
struct Mark {
    group: u32,
    time: u32,
    thread: u32,

    /// Several groups, or several threads at that time.
    groups: bool,
    threads: bool,

    is_atomic: bool,
}

/// A kernel stands for its own code.
struct Program(Arc<Func>);

impl Code for Program {
    fn text(&self) -> String {
        self.0.to_string()
    }

    fn bytes(&self) -> usize {
        self.0.len()
    }
}

impl Card {
    /// Returns the most instructions that a kernel had.
    pub fn longest(&self) -> usize {
        self.longest.load(Ordering::Relaxed)
    }

    pub fn new() -> Self {
        Self {
            caps: Caps {
                name: "card of the tests".into(),
                kind: Kind::Gpu,
                vector_bits: 32,
                max_threads: 1024,
                subgroups: (32, 32),
                shared_bytes: 1 << 16,
                f16: true,
                f64: true,
                small_ints: true,
                i64: true,
                atomic_f32: true,
                native_math: false,
                tag: "card".into(),
            },
            state: Mutex::default(),
            longest: AtomicUsize::new(0),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    /// Does all that waits in the queue.
    fn settle(&mut self) -> Result<()> {
        for task in mem::take(&mut self.queue) {
            match task {
                Task::Write(at, offset, bytes) => {
                    let buffer = self.heap.get_mut(&at).expect("the memory exists");
                    buffer.bytes[offset..offset + bytes.len()].copy_from_slice(&bytes);
                }

                Task::Free(at) => {
                    self.heap.remove(&at);
                }

                Task::Launch(func, grid, args) => self.launch(&func, grid, &args)?,
            }
        }

        Ok(())
    }

    fn launch(&mut self, f: &Func, grid: [u32; 3], args: &[u64]) -> Result<()> {
        let mut group = Group {
            f,
            grid,
            heap: &mut self.heap,
            vals: (0..f.len() as u32)
                .map(|v| values(f, Val(v), args))
                .collect(),
            id: [0; 3],
            number: self.groups,
            first: self.groups + 1,
            time: 0,
            next: LOCAL,
        };
        let threads: Vec<usize> = (0..f.threads as usize).collect();

        for z in 0..grid[2] {
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    group.id = [x, y, z];
                    group.number += 1;
                    group.time = 0;
                    group.next = LOCAL;

                    let done = group.block(Blk::ENTRY, &threads);
                    done.map_err(|e| Error(format!("{e}, in group {:?} of\n{f}", group.id)))?;

                    group.heap.retain(|&at, _| at < LOCAL);
                }
            }
        }
        self.groups = group.number;

        Ok(())
    }
}

/// Returns the lanes that a parameter or constant has in each thread.
fn values(f: &Func, v: Val, args: &[u64]) -> Vec<Vec<u64>> {
    let lanes = match (args.get(v.idx()), f.bits(v)) {
        (Some(&bits), _) => vec![bits],
        (None, Some(bits)) => vec![bits; f.count(f.ty(v)) as usize],
        (None, None) => Vec::new(),
    };

    vec![lanes; f.threads as usize]
}

impl Device for Card {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn alloc(&self, bytes: usize) -> Result<Mem> {
        let mut state = self.state();
        state.next += 64;
        let addr = state.next;

        state.next = (addr + bytes as u64).next_multiple_of(64);
        state.heap.insert(addr, Buffer::new(bytes));

        Ok(Mem {
            addr,
            bytes,
            key: addr,
        })
    }

    fn free(&self, mem: Mem) {
        self.state().queue.push(Task::Free(mem.addr));
    }

    fn write(&self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()> {
        assert!(offset + bytes.len() <= mem.bytes, "a copy is too long");
        let task = Task::Write(mem.addr, offset, bytes.to_vec());
        self.state().queue.push(task);

        Ok(())
    }

    fn read(&self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()> {
        let mut state = self.state();
        state.settle()?;
        out.copy_from_slice(&state.heap[&mem.addr].bytes[offset..offset + out.len()]);

        Ok(())
    }

    fn compile(&self, func: &Func) -> Result<Box<dyn Code>> {
        assert!(
            func.threads <= self.caps.max_threads,
            "{} threads",
            func.threads
        );

        self.longest.fetch_max(func.len(), Ordering::Relaxed);

        Ok(Box::new(Program(Arc::new(func.clone()))))
    }

    fn launch(&self, code: &dyn Code, grid: [u32; 3], args: &[u64]) -> Result<()> {
        let code: &dyn Any = code;
        let func = &code.downcast_ref::<Program>().expect("our own code").0;
        let task = Task::Launch(func.clone(), grid, args.to_vec());
        self.state().queue.push(task);

        Ok(())
    }

    fn sync(&self) -> Result<()> {
        self.state().settle()
    }
}

/// The threads of a group.
struct Group<'a> {
    f: &'a Func,
    grid: [u32; 3],
    heap: &'a mut BTreeMap<u64, Buffer>,

    /// The lanes of each value in each thread.
    vals: Vec<Vec<Vec<u64>>>,

    id: [u32; 3],

    /// The number of the group, and of the first one of the launch.
    number: u32,
    first: u32,

    /// How many barriers there were.
    time: u32,

    /// Where the next memory of the group starts.
    next: u64,
}

impl Group<'_> {
    /// Runs the threads in `on` through a block. Its last instruction is returned if that
    /// gives values.
    fn block(&mut self, b: Blk, on: &[usize]) -> Result<Vec<Val>> {
        let f = self.f;

        for &v in &f.block(b).insts {
            let inst = f.inst(v);

            if inst.op == Op::Yield {
                return Ok(f.args(v).to_vec());
            }

            if inst.op.has(Class::FLOW) {
                self.flow(v, on)?;
            } else {
                self.inst(v, inst, on)?;
            }
        }

        Ok(Vec::new())
    }

    /// Gives some threads new values, all at once.
    fn set(&mut self, to: &[Val], from: &[Val], on: &[usize]) {
        assert_eq!(to.len(), from.len(), "one value for each");

        let new: Vec<Vec<Vec<u64>>> = (from.iter())
            .map(|a| on.iter().map(|&t| self.vals[a.idx()][t].clone()).collect())
            .collect();

        for (v, new) in to.iter().zip(new) {
            for (&t, lanes) in on.iter().zip(new) {
                self.vals[v.idx()][t] = lanes;
            }
        }
    }

    /// Returns a number of a thread.
    fn one(&self, v: Val, t: usize) -> u64 {
        self.vals[v.idx()][t][0]
    }

    /// Runs a loop or condition. The threads may leave it at different times.
    fn flow(&mut self, v: Val, on: &[usize]) -> Result<()> {
        let f = self.f;
        let inst = f.inst(v);
        let args = f.args(v);
        let results: Vec<Val> = f.results(v).collect();
        let mut on = on.to_vec();

        match inst.op {
            Op::Loop => {
                let elem = f.ty(args[0]).elem();
                let params: Vec<Val> = f.block(inst.body()).params().collect();
                let (&counter, carried) = params.split_first().expect("a loop has a counter");
                let mut now: Vec<i64> = (0..f.threads as usize)
                    .map(|t| on.contains(&t).then(|| elem.signed(self.one(args[0], t))))
                    .map(Option::unwrap_or_default)
                    .collect();

                self.set(carried, &args[3..], &on);

                loop {
                    // Those that are done have their results.
                    let more = |t: &usize| now[*t] < elem.signed(self.one(args[1], *t));
                    let (go, done): (Vec<usize>, Vec<usize>) = on.iter().partition(|t| more(t));
                    self.set(&results, carried, &done);
                    on = go;

                    if on.is_empty() {
                        return Ok(());
                    }

                    for &t in &on {
                        self.vals[counter.idx()][t] = vec![now[t] as u64 & elem.mask()];
                        now[t] += elem.signed(self.one(args[2], t));
                    }

                    let next = self.block(inst.body(), &on)?;
                    self.set(carried, &next, &on);
                }
            }

            Op::Repeat => {
                let carried: Vec<Val> = f.block(inst.body()).params().collect();
                self.set(&carried, args, &on);

                loop {
                    let next = self.block(inst.body(), &on)?;
                    let (go, done): (Vec<usize>, Vec<usize>) =
                        on.iter().partition(|&&t| self.one(next[0], t) == 1);
                    self.set(&results, &next[1..], &done);
                    on = go;

                    if on.is_empty() {
                        return Ok(());
                    }
                    self.set(&carried, &next[1..], &on);
                }
            }

            _ => {
                let (yes, no): (Vec<usize>, Vec<usize>) =
                    on.iter().partition(|&&t| self.one(args[0], t) == 1);

                for (arm, on) in inst.arms().into_iter().zip([yes, no]) {
                    if !on.is_empty() {
                        let out = self.block(arm, &on)?;
                        self.set(&results, &out, &on);
                    }
                }

                Ok(())
            }
        }
    }

    /// Runs an instruction without blocks.
    fn inst(&mut self, v: Val, inst: &Inst, on: &[usize]) -> Result<()> {
        let f = self.f;

        match inst.op {
            Op::Barrier if on.len() < f.threads as usize => {
                Err(Error::new("some threads never reach a barrier"))
            }

            Op::Barrier => {
                self.time += 1;

                Ok(())
            }

            Op::Alloc => {
                let bits = u64::from(inst.imm()) * u64::from(Scalar::from_code(inst.sub).bits());
                let is_shared = inst.ty.elem().space() == Some(Space::Shared);
                let mut own = 0;

                for &t in on {
                    if own == 0 || !is_shared {
                        own = self.next;
                        self.next = (own + bits.div_ceil(8) + 1).next_multiple_of(64);

                        let bytes = bits.div_ceil(8) as usize;
                        self.heap.insert(own, Buffer::new(bytes));
                    }

                    self.vals[v.idx()][t] = vec![own];
                }

                Ok(())
            }

            Op::SubReduce | Op::SubScan => self.combine(v, inst, on),

            _ => {
                for &t in on {
                    self.vals[v.idx()][t] = self.thread(v, inst, t)?;
                }

                Ok(())
            }
        }
    }

    /// Combines a number over subgroups, which have to be full if the kernel counts on it.
    fn combine(&mut self, v: Val, inst: &Inst, on: &[usize]) -> Result<()> {
        let f = self.f;
        let size = f.subgroup.max(1) as usize;
        let elem = inst.ty.elem();

        for part in on.chunk_by(|a, b| a / size == b / size) {
            if part.len() < size {
                return Err(Error::new("a subgroup is not full"));
            }

            let mut sum = inst.monoid().identity(elem);

            for &t in part {
                let own = self.one(f.args(v)[0], t);
                sum = eval(inst.monoid(), elem, elem, &[sum, own]).unwrap_or(GARBAGE);
                self.vals[v.idx()][t] = vec![sum];
            }

            if inst.op == Op::SubReduce {
                for &t in part {
                    self.vals[v.idx()][t] = vec![sum];
                }
            }
        }

        Ok(())
    }

    /// Returns what an instruction gives in one thread.
    fn thread(&mut self, v: Val, inst: &Inst, t: usize) -> Result<Vec<u64>> {
        let f = self.f;
        let args = f.args(v);
        let count = f.count(inst.ty) as usize;
        let elem = inst.ty.elem();
        let lanes = |n: usize| &self.vals[args[n].idx()][t];

        Ok(match inst.op {
            op if op.has(Class::ELEM) => {
                let from = f.ty(args[0]).elem();
                let lane = |k: usize| -> u64 {
                    if op == Op::Select {
                        return lanes(if lanes(0)[k] == 1 { 1 } else { 2 })[k];
                    }

                    let vals: Vec<u64> = (0..args.len()).map(|n| lanes(n)[k]).collect();

                    eval(op, from, elem, &vals).unwrap_or(GARBAGE & elem.mask())
                };

                (0..count).map(lane).collect()
            }

            Op::GroupId => vec![u64::from(self.id[inst.sub as usize])],
            Op::Grid => vec![u64::from(self.grid[inst.sub as usize])],
            Op::LocalId => vec![t as u64],
            Op::SubId => vec![(t / f.subgroup.max(1) as usize) as u64],

            Op::Splat => vec![lanes(0)[0]; count],
            Op::Iota => (0..count as u64).collect(),
            Op::Extract => vec![lanes(0)[inst.imm() as usize]],

            Op::Insert => {
                let mut out = lanes(0).clone();
                out[inst.imm() as usize] = lanes(1)[0];
                out
            }

            Op::Lookup => {
                let table = lanes(0);
                let lane = |k: &u64| table.get(*k as usize).copied().unwrap_or(GARBAGE);

                lanes(1).iter().map(lane).collect()
            }

            Op::Compress => {
                let pairs = lanes(0).iter().zip(lanes(1));
                let mut out: Vec<u64> = pairs.filter(|(_, m)| **m == 1).map(|(v, _)| *v).collect();
                out.resize(count, 0);
                out
            }

            Op::Reduce => {
                let none = inst.monoid().identity(elem);
                let next = |a, &b| eval(inst.monoid(), elem, elem, &[a, b]).unwrap_or(GARBAGE);

                vec![lanes(0).iter().fold(none, next)]
            }

            Op::Assume if lanes(0)[0] == 1 => Vec::new(),
            Op::Assume => return Err(Error::new("a promise does not hold")),

            op if op.has(Class::READ) || op.has(Class::WRITE) => self.access(v, inst, t)?,
            op => return Err(Error(format!("the card has no {op:?}"))),
        })
    }

    /// Runs an access to memory in one thread, and returns what it read.
    fn access(&mut self, v: Val, inst: &Inst, t: usize) -> Result<Vec<u64>> {
        let f = self.f;
        let args = f.args(v);
        let reads = matches!(inst.op, Op::Load | Op::LoadMask);
        let is_masked = matches!(inst.op, Op::LoadMask | Op::StoreMask);
        let is_atomic = matches!(inst.op, Op::Atomic | Op::Cas);

        let ty = if reads { inst.ty } else { f.ty(args[2]) };
        let elem = ty.elem();

        // An element of less than a byte is read with its word, in which others may change.
        let param = f.params.get(args[0].idx());
        let is_narrow = reads && param.is_some_and(|p| p.elem.bits() < 8);
        let is_atomic = is_atomic || is_narrow;
        let index = f.ty(args[1]);
        let is_near = index.is_scalar() && ty.is_vector();
        let ptr = self.one(args[0], t);
        let mut out = Vec::new();

        for k in 0..f.count(ty) as usize {
            let arg = |n: usize| self.vals[args[n].idx()][t][k];

            if is_masked && arg(args.len() - 1) == 0 {
                out.push(0);
                continue;
            }

            let at = if is_near {
                index.elem().signed(self.one(args[1], t)) + k as i64
            } else {
                index.elem().signed(arg(1))
            };
            let given = if reads {
                [0; 2]
            } else {
                [2, args.len().min(4) - 1].map(arg)
            };

            let place = self.place(ptr, at, elem);
            let (start, first) = place
                .ok_or_else(|| Error(format!("%{}: the element {at} is out of bounds", v.0)))?;
            self.mark(start, first / 8, elem, t, !reads, is_atomic)
                .map_err(|e| Error(format!("%{}: {e}", v.0)))?;

            let bytes = &mut self.heap.get_mut(&start).expect("it was found").bytes;
            let old = get(bytes, first, elem);
            out.push(old);

            let new = match inst.op {
                Op::Load | Op::LoadMask => continue,
                Op::Atomic if inst.monoid() != Op::Select => {
                    eval(inst.monoid(), elem, elem, &[old, given[0]]).unwrap_or(GARBAGE)
                }
                Op::Cas if old != given[0] => old,
                Op::Cas => given[1],
                _ => given[0],
            };
            put(bytes, first, elem, new);
        }

        Ok(if f.count(inst.ty) as usize == out.len() {
            out
        } else {
            Vec::new()
        })
    }

    /// Returns the start of the memory of an element, and its first bit.
    fn place(&self, ptr: u64, at: i64, elem: Scalar) -> Option<(u64, usize)> {
        let (&start, buffer) = self.heap.range(..=ptr).next_back()?;
        let first = (ptr - start) as i64 * 8 + at * i64::from(elem.bits());
        let end = first + i64::from(elem.bits());

        (first >= 0 && end <= buffer.bytes.len() as i64 * 8).then_some((start, first as usize))
    }

    /// Notes an access, and fails if it is a race.
    fn mark(
        &mut self,
        start: u64,
        byte: usize,
        elem: Scalar,
        t: usize,
        writes: bool,
        is_atomic: bool,
    ) -> Result<()> {
        let (number, first, time) = (self.number, self.first, self.time);
        let marks = &mut self.heap.get_mut(&start).expect("it was found").marks;

        for pair in &mut marks[byte..byte + elem.bits().div_ceil(8) as usize] {
            // A write must be apart from all others, and a read from writes.
            let others = if writes { &pair[..] } else { &pair[1..] };

            for old in others {
                let is_open = old.group >= first && !(is_atomic && old.is_atomic);
                let is_far = old.groups || old.group != number;
                let is_now = old.time == time && (old.threads || old.thread != t as u32);

                if is_open && is_far {
                    return Err(Error::new("a race between groups"));
                }
                if is_open && is_now {
                    return Err(Error::new("a race between threads"));
                }
            }

            let old = &mut pair[usize::from(writes)];
            let again = old.group >= first;
            let same = again && old.group == number;
            let now = same && old.time == time;

            *old = Mark {
                group: number,
                time,
                thread: t as u32,
                groups: again && (old.groups || !same),
                threads: now && (old.threads || old.thread != t as u32),
                is_atomic,
            };
        }

        Ok(())
    }
}

/// Reads an element from its first bit on.
fn get(bytes: &[u8], first: usize, elem: Scalar) -> u64 {
    let size = elem.bits().div_ceil(8) as usize;
    let mut word = [0; 8];
    word[..size].copy_from_slice(&bytes[first / 8..first / 8 + size]);

    u64::from_le_bytes(word) >> (first % 8) & elem.mask()
}

/// Writes an element from its first bit on.
fn put(bytes: &mut [u8], first: usize, elem: Scalar, new: u64) {
    let size = elem.bits().div_ceil(8) as usize;

    if elem.bits() < 8 {
        let mask = (elem.mask() << (first % 8)) as u8;
        let byte = &mut bytes[first / 8];
        *byte = *byte & !mask | (new << (first % 8)) as u8 & mask;
        return;
    }

    bytes[first / 8..first / 8 + size].copy_from_slice(&new.to_le_bytes()[..size]);
}
