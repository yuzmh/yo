//! Kernels for the sizes of a launch.
//!
//! A variant works for every grid and every length of its arrays. For some kernels, code that
//! knows these numbers is much faster, so sizes that come back get a kernel of their own:
//!
//! 1. [`gains`] finds the sizes that are worth a constant. Most kernels have none, and
//!    launches of them do nothing here.
//! 2. [`Sizes::pick`] looks for the kernel of a launch. Until there is one, the launch uses
//!    the general kernel, and [`Sizes::learn`] adds up the time.
//! 3. Once the launches have taken longer than a compilation, a thread in the background
//!    makes the sizes constants of the traced Yolang, and compiles it.
//! 4. The new kernel and the general one take turns for some launches, and the faster one
//!    stays.
//!
//! In `benches/size.rs`, on a CPU, a length that divides makes a kernel 1.4 to 3.5 times as
//! fast, a loop over a length of 3 to 16 elements 1.1 to 1.5 times, and a grid that is a
//! factor of the innermost index 1.1 to 1.6 times. Longer loops, and sizes that only bound
//! indices or are factors of the outer ones, gain nothing for many elements, and at most 0.2
//! µs for few. So they stay open, and a kernel serves all launches that differ in them.

use std::{
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

use yo_device::{Kind, Result};
use yo_opt::Level;
use yo_yl::{Blk, Class, Func, Inst, Op, Ty, Val};

use crate::{Device, Kernel, back, sim};

/// The longest loop that gains from a constant length. One of 32 rounds gains 3%.
const ROUNDS: u64 = 16;

/// The most combinations of sizes that a variant remembers. Each kernel takes about 30 KiB of
/// memory.
const MOST: usize = 8;

/// The most sizes of a kernel that are constants. The others stay open.
const WIDTH: usize = 4;

/// The launches after which sizes that did not come back make room for others, even if they
/// have a kernel.
const IDLE: u64 = 1 << 12;

/// The least time that launches take together before their sizes are worth a kernel. LLVM
/// takes 4 to 7 ms for most kernels.
const LEAST: Duration = Duration::from_millis(10);

/// How many launches of each kernel decide which one is faster.
const TRIES: u32 = 16;

/// How long a launch takes at least for each one to be measured, as clocks take 50 ns. Of
/// shorter ones on a CPU, one of [`TRIES`] stands for all.
const LONG: Duration = Duration::from_micros(10);

/// The number for each size that is worth a constant, or 0 if it is none.
type Nums = [u64; WIDTH];

/// A size of a launch.
#[derive(Clone, Copy, PartialEq)]
enum Size {
    /// The length that the parameter with this number has.
    Length(usize),

    /// The extent of the grid along an axis.
    Grid(usize),
}

/// A kernel for certain sizes.
pub struct Fit {
    /// The sizes with their names: `x.size` for the length of an array, and `grid(0)` for the
    /// extent of the grid along an axis.
    pub sizes: Vec<(String, u64)>,

    /// The kernel. It takes the same arguments as that of the variant.
    pub kernel: Arc<Kernel>,
}

/// The kernels of a variant for certain sizes.
pub(crate) struct Sizes {
    device: Device,
    general: Arc<Kernel>,

    /// The greatest number of indices that a group owns along each axis, which each launch
    /// checks.
    spans: [u32; 3],

    /// The sizes that are worth a constant, and the greatest number for which they are.
    gains: Vec<(Size, u64)>,

    seen: Mutex<Seen>,
}

struct Seen {
    all: Vec<Entry>,

    /// The number of launches so far.
    now: u64,

    /// How long launches take together before their sizes get a kernel.
    worth: Duration,
}

/// Sizes that launches had.
struct Entry {
    nums: Nums,

    state: State,

    /// The launches with these sizes, and the number of the last one of all.
    runs: u32,
    last: u64,

    /// When the last measured launch started.
    start: Option<Instant>,

    /// The time of all launches, and the least one of the general kernel.
    time: Duration,
    best: Duration,
}

enum State {
    /// The general kernel is good enough so far.
    Open,

    /// The background compiles.
    Waiting,

    /// The kernel has to show that it is faster. It takes turns with the general one, so that
    /// both run under the same conditions: the least time of each, that of the general one
    /// first, and the launches so far.
    Trial(Arc<Kernel>, [Duration; 2], u32),

    /// The kernel stays.
    Ready(Arc<Kernel>),

    /// The general kernel is as fast, or the other one failed.
    General,
}

/// What a launch runs.
pub(crate) struct Choice {
    /// The kernel for the sizes, if there is one.
    pub kernel: Option<Arc<Kernel>>,

    /// Whether [`Sizes::learn`] wants to know the time.
    pub timed: bool,
}

impl Sizes {
    /// Returns nothing if no size of a kernel is worth a constant. The last `lengths`
    /// parameters are lengths of arrays.
    pub fn new(
        device: &Device,
        general: &Arc<Kernel>,
        spans: [u32; 3],
        lengths: usize,
    ) -> Option<Self> {
        // The reference is there to find mistakes, and so is the lowest level.
        if device.level() == Level::None || device.caps().tag == sim::TAG {
            return None;
        }

        let gains = gains(general.source(), lengths, device.caps().kind);

        (!gains.is_empty()).then(|| Self {
            device: device.clone(),
            general: general.clone(),
            spans,
            gains,
            seen: Mutex::new(Seen {
                all: Vec::new(),
                now: 0,
                worth: LEAST,
            }),
        })
    }

    /// Returns whether launches wait for their kernel, so that a clock can measure it.
    fn waits(&self) -> bool {
        self.device.caps().kind == Kind::Cpu
    }

    fn seen(&self) -> MutexGuard<'_, Seen> {
        self.seen.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns the sizes of a launch that are worth a constant, if there are any.
    fn nums(&self, grid: [u32; 3], words: &[u64]) -> Option<Nums> {
        let mut out = [0; WIDTH];

        for (slot, &(size, most)) in out.iter_mut().zip(&self.gains) {
            let num = match size {
                Size::Length(k) => words[k],
                Size::Grid(axis) => grid[axis].into(),
            };

            if num <= most {
                *slot = num;
            }
        }

        (out != [0; WIDTH]).then_some(out)
    }

    /// Finds the kernel for a launch with these words.
    pub fn pick(&self, grid: [u32; 3], words: &[u64]) -> Choice {
        let Some(nums) = self.nums(grid, words) else {
            return Choice {
                kernel: None,
                timed: false,
            };
        };

        let mut seen = self.seen();
        let entry = seen.entry(nums);

        let kernel = match &entry.state {
            State::Ready(kernel) => Some(kernel.clone()),
            State::Trial(kernel, ..) if entry.runs.is_multiple_of(2) => Some(kernel.clone()),
            _ => None,
        };
        let timed = match entry.state {
            State::Trial(..) => true,
            // Sizes that never come back are not worth a look at the clock.
            State::Open if entry.runs == 0 => false,
            State::Open => !self.waits() || entry.best >= LONG || entry.runs.is_multiple_of(TRIES),
            _ => false,
        };

        if !timed && entry.runs > 0 && matches!(entry.state, State::Open) {
            entry.time += entry.best;
        }
        entry.runs = entry.runs.wrapping_add(1);

        Choice { kernel, timed }
    }

    /// Adds a launch that [`pick`](Self::pick) wanted to be measured, and has a kernel
    /// compiled for its sizes if that is worth it now. `own` tells whether it ran the kernel
    /// for them.
    pub fn learn(self: &Arc<Self>, grid: [u32; 3], words: &[u64], own: bool, start: Instant) {
        let time = start.elapsed();

        let Some(nums) = self.nums(grid, words) else {
            return;
        };

        let mut seen = self.seen();
        let worth = seen.worth;
        let Some(entry) = seen.find(&nums) else {
            return;
        };

        match &mut entry.state {
            State::Open => {
                // A launch on a GPU returns before it ends. The time between two of them is at
                // least as long.
                let last = entry.start.replace(start);
                let time = match last {
                    _ if self.waits() => time,
                    Some(last) => start - last,
                    None => return,
                };

                entry.best = entry.best.min(time);
                entry.time += time;

                if entry.time < worth || entry.runs < 3 {
                    return;
                }
                entry.state = State::Waiting;
            }

            State::Trial(kernel, best, runs) => {
                let least = &mut best[usize::from(own)];
                *least = time.min(*least);
                *runs += 1;

                if *runs == 2 * TRIES {
                    entry.state = if best[1] < best[0] {
                        State::Ready(kernel.clone())
                    } else {
                        State::General
                    };
                }

                return;
            }

            _ => return,
        }

        drop(seen);

        // Kernels that are gone meanwhile need nothing any more.
        let me = Arc::downgrade(self);
        back::later(Box::new(move || {
            if let Some(me) = me.upgrade() {
                me.add(nums);
            }
        }));
    }

    /// Compiles the kernel for sizes that launches had.
    fn add(&self, nums: Nums) {
        let start = Instant::now();
        let new = self.build(&nums);
        let time = start.elapsed();

        let mut seen = self.seen();
        // Compiling never takes more than half as long as the launches that it is for.
        seen.worth = LEAST.max(2 * time);

        let Some(entry) = seen.find(&nums) else {
            return;
        };
        entry.state = match new {
            Err(_) => State::General,
            Ok(kernel) if self.waits() => State::Trial(kernel, [Duration::MAX; 2], 0),
            Ok(kernel) => State::Ready(kernel),
        };
    }

    /// Returns the kernel for the sizes of a launch, which stays whether it is faster or not.
    /// If no size is worth a constant, that is the general one.
    pub fn compile(&self, grid: [u32; 3], words: &[u64]) -> Result<Arc<Kernel>> {
        let Some(nums) = self.nums(grid, words) else {
            return Ok(self.general.clone());
        };

        if let Some(Entry {
            state: State::Ready(kernel) | State::Trial(kernel, ..),
            ..
        }) = self.seen().find(&nums)
        {
            return Ok(kernel.clone());
        }

        let new = self.build(&nums)?;

        let mut seen = self.seen();
        let entry = seen.entry(nums);
        entry.state = State::Ready(new.clone());
        // Whoever asks for a kernel wants to keep it.
        entry.time = Duration::MAX;
        drop(seen);

        Ok(new)
    }

    /// Returns the kernels that exist.
    pub fn all(&self) -> Vec<Fit> {
        let params = &self.general.source().params;
        let name = |size| match size {
            Size::Length(k) => params[k].name.clone(),
            Size::Grid(axis) => format!("grid({axis})"),
        };

        let named = |nums: &Nums| {
            let pairs = self.gains.iter().zip(nums).filter(|(_, num)| **num != 0);

            pairs.map(|(&(size, _), &num)| (name(size), num)).collect()
        };

        let seen = self.seen();
        let kernels = seen.all.iter().filter_map(|entry| match &entry.state {
            State::Ready(kernel) | State::Trial(kernel, ..) => Some(Fit {
                sizes: named(&entry.nums),
                kernel: kernel.clone(),
            }),
            _ => None,
        });

        kernels.collect()
    }

    /// Compiles the kernel with constants for its sizes. It keeps the parameters, so that the
    /// words of a launch are the same.
    fn build(&self, nums: &Nums) -> Result<Arc<Kernel>> {
        let mut f = self.general.source().clone();
        let mut to: Vec<Val> = (0..f.len() as u32).map(Val).collect();
        let mut axes = [false; 3];

        let num = |size| {
            let k = self.gains.iter().position(|&(s, _)| s == size)?;

            Some(nums[k]).filter(|&n| n != 0)
        };

        for v in to.clone() {
            let inst = *f.inst(v);
            let axis = usize::from(inst.sub);

            let num = match inst.op {
                Op::Param => num(Size::Length(v.idx())),
                Op::Grid => num(Size::Grid(axis)),
                Op::GroupId => {
                    axes[axis] = true;
                    None
                }
                _ => None,
            };

            if let Some(num) = num {
                to[v.idx()] = f.constant(inst.ty, num);
            }
        }

        f.rename(|v| to.get(v.idx()).copied().unwrap_or(v));

        // Indices without a sign divide faster, and only a bound tells that they have none.
        let mut bounds = Vec::new();

        for axis in (0..3).filter(|&axis| axes[axis]) {
            let most = i32::MAX as u32 / self.spans[axis].max(1);
            let most = num(Size::Grid(axis)).unwrap_or(most.into());

            let id = f.draft(Inst::new(Op::GroupId, Ty::I32, &[]).with_sub(axis as u8));
            let most = f.constant(Ty::I32, most);
            let less = f.draft(Inst::new(Op::Slt, Ty::BOOL, &[id, most]));
            let assume = f.draft(Inst::new(Op::Assume, Ty::VOID, &[less]));

            bounds.extend([id, less, assume]);
        }

        f.block_mut(Blk::ENTRY).splice(0..0, bounds);

        self.device.make(&f).map(Arc::new)
    }
}

impl Seen {
    fn find(&mut self, nums: &Nums) -> Option<&mut Entry> {
        self.all.iter_mut().find(|entry| entry.nums == *nums)
    }

    /// Finds sizes for a launch, or adds them. The ones that took the least time make room.
    fn entry(&mut self, nums: Nums) -> &mut Entry {
        self.now += 1;
        let now = self.now;

        let known = self.all.iter().position(|entry| entry.nums == nums);
        let at = known.unwrap_or_else(|| {
            if self.all.len() == MOST {
                let least = (self.all.iter().enumerate())
                    .min_by_key(|(_, e)| (now - e.last < IDLE, e.time))
                    .map(|(k, _)| k);
                self.all.swap_remove(least.expect("there are some"));
            }

            self.all.push(Entry {
                nums,
                state: State::Open,
                runs: 0,
                last: now,
                start: None,
                time: Duration::ZERO,
                best: Duration::MAX,
            });

            self.all.len() - 1
        });

        self.all[at].last = now;

        &mut self.all[at]
    }
}

/// Returns the sizes that are worth a constant, and the greatest number for which they are.
///
/// That are lengths and extents which decide alone, or with other constants, about one of
/// these, for each element that the kernel computes:
///
/// - the divisor of a quotient or remainder,
/// - a factor of an index on a CPU, where threads do not compute neighbors together,
/// - the rounds of a loop, if they are few.
fn gains(f: &Func, lengths: usize, kind: Kind) -> Vec<(Size, u64)> {
    let first = f.params.len() - lengths;
    let sizes: Vec<Size> = (first..f.params.len())
        .map(Size::Length)
        .chain((0..3).map(Size::Grid))
        .collect();
    let bit = |size| {
        sizes
            .iter()
            .position(|&s| s == size)
            .map_or(0, |k| 1u64 << k)
    };

    // Each size has a bit below.
    if sizes.len() > 64 {
        return Vec::new();
    }

    let mut plain = true;
    f.walk(Blk::ENTRY, &mut |v| {
        plain &= !f.ty(v).is_tile() && !matches!(f.inst(v).op, Op::Loop | Op::Repeat);
    });

    // The sizes that decide each value alone, and whether others differ between elements.
    let mut from: Vec<Option<u64>> = Vec::with_capacity(f.len());
    let mut varies = Vec::with_capacity(f.len());

    for v in (0..f.len() as u32).map(Val) {
        let op = f.inst(v).op;
        from.push(match op {
            Op::Const => Some(0),
            Op::Param if v.idx() >= first => Some(bit(Size::Length(v.idx()))),
            _ => None,
        });
        varies.push(matches!(op, Op::Arg | Op::Result));
    }

    let (mut any, mut few) = (0, 0);

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        let args = f.args(v);
        let all = |args: &[Val]| {
            let from = args.iter().map(|a| from[a.idx()]);
            from.reduce(|a, b| Some(a? | b?)).flatten()
        };

        match (inst.op, args) {
            (Op::Loop, _) => few |= all(&args[..3]).unwrap_or(0),

            (Op::UDiv | Op::SDiv | Op::URem | Op::SRem, &[a, by]) if varies[a.idx()] => {
                any |= from[by.idx()].unwrap_or(0);
            }

            (Op::Mul, &[a, b]) if kind == Kind::Cpu => {
                for (a, by) in [(a, b), (b, a)] {
                    if varies[a.idx()] {
                        any |= from[by.idx()].unwrap_or(0);
                    }
                }
            }

            _ => {}
        }

        let now = match inst.op {
            Op::Grid => Some(bit(Size::Grid(inst.sub.into()))),
            op if op.has(Class::PURE) => all(args),
            _ => None,
        };
        let differs = match inst.op {
            Op::GroupId => plain && inst.sub == 0,
            Op::Iota | Op::LocalId => true,
            _ => args.iter().any(|a| varies[a.idx()]),
        };

        from[v.idx()] = now;
        varies[v.idx()] = differs;
    });

    let found = sizes.iter().filter_map(|&size| {
        let bit = bit(size);
        let most = if any & bit != 0 { u64::MAX } else { ROUNDS };

        ((any | few) & bit != 0).then_some((size, most))
    });

    found.take(WIDTH).collect()
}
