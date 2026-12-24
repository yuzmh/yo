//! Loops that carry as many running values as a CPU has registers for.
//!
//! A processor starts two additions in each cycle, and each needs about four. So a loop
//! with one running sum waits most of the time, and at least eight are needed to keep it
//! busy. More than its registers hold go through memory in each iteration instead. This
//! pass brings loops into this range:
//!
//! - Loops of the same block with the same bounds are joined, if they carry little.
//! - A loop that carries too much is split into several. Each computes the values that
//!   share most of their work, which gives the blocks of a product of matrices.
//!
//! Only innermost loops that write nothing change. A split loop reads the same elements
//! as before, and nothing writes them while it runs. A joined loop runs as often as each
//! of its parts did, since their bounds are the same values. What stood between them moves
//! before or behind it, unless both sides touch the same memory.

use rustc_hash::{FxHashMap, FxHashSet};
use yo_ana::{Alias, alias};
use yo_device::Caps;
use yo_yl::{Blk, Class, Func, Op, Val};

use crate::copy::Copier;

/// The least values that keep the processor busy.
const BUSY: usize = 8;

/// The most values that leave registers for their operands, if there are 16 of them.
const MOST: usize = 12;

/// The same for 32 registers, which come with vectors of 512 bits.
const WIDE: usize = 24;

/// How many instructions a loop may be away from one that it joins.
const NEAR: usize = 256;

/// The largest body of a loop that is split.
const BODY: usize = 2048;

/// What becomes of the loops that change.
#[derive(Default)]
struct Jam {
    /// Loops that become one, which stand next to each other.
    joined: Vec<Vec<Val>>,

    /// Loops that become several, with the numbers of the values that each one carries.
    split: Vec<(Val, Vec<Vec<usize>>)>,
}

/// Returns a kernel whose loops suit the registers of a CPU, or `None` if they do.
pub(crate) fn jam(f: &Func, caps: &Caps) -> Option<Func> {
    let most = if caps.vector_bits >= 512 { WIDE } else { MOST };
    let mut jam = Jam::default();
    let mut order = Vec::new();

    for b in (0..f.block_count() as u32).map(Blk) {
        for &v in &f.block(b).insts {
            if f.inst(v).op == Op::Loop && carried(f, v) > most && is_plain(f, v) {
                let groups = groups(f, v);

                if groups.len() > 1 {
                    jam.split.push((v, groups));
                }
            }
        }

        order.extend(join(f, b, &mut jam.joined).map(|insts| (b, insts)));
    }

    if jam.joined.is_empty() && jam.split.is_empty() {
        return None;
    }

    let mut f = f.clone();

    for (b, insts) in order {
        *f.block_mut(b) = insts;
    }

    let mut c = Copier::new(&f);

    c.block(Blk::ENTRY, &mut |c, v| {
        if c.src.inst(v).op != Op::Loop {
            return None;
        }

        if let Some((_, groups)) = jam.split.iter().find(|s| s.0 == v) {
            groups.iter().for_each(|g| emit(c, &[(v, g)]));
            return Some(Val::NONE);
        }

        let group = jam.joined.iter().find(|g| g.contains(&v))?;

        // All of them stand where the first one does.
        if group[0] == v {
            let all: Vec<usize> = (0..MOST).collect();
            let parts: Vec<_> = (group.iter())
                .map(|&v| (v, &all[..carried(c.src, v)]))
                .collect();

            emit(c, &parts);
        }

        Some(Val::NONE)
    });

    Some(c.b.finish())
}

/// Returns how many values a loop carries.
fn carried(f: &Func, v: Val) -> usize {
    f.args(v).len() - 3
}

/// Returns whether a loop has no other inside, and writes nothing.
fn is_plain(f: &Func, v: Val) -> bool {
    let insts = &f.block(f.inst(v).body()).insts;

    insts.len() <= BODY
        && insts.iter().all(|&v| {
            let op = f.inst(v).op;

            op == Op::Yield || !op.has(Class::FLOW) && !op.has(Class::WRITE)
        })
}

/// Emits one loop that computes the given values of several loops with the same bounds.
fn emit(c: &mut Copier<'_>, parts: &[(Val, &[usize])]) {
    let src = c.src;
    let first = parts[0].0;

    let bounds = [0, 1, 2].map(|k| c.get(src.args(first)[k]));
    let mut init = Vec::new();

    for &(v, keep) in parts {
        init.extend(keep.iter().map(|&k| c.get(src.args(v)[3 + k])));
    }

    let (open, i, now) = c.b.open(bounds, &init);
    let mut now = now.into_iter();
    let mut next = Vec::with_capacity(init.len());

    for &(v, keep) in parts {
        let body = Body::new(src, v);
        c.set(body.params[0], i);

        for &k in keep {
            c.set(body.params[1 + k], now.next().expect("one for each value"));
        }

        let need = body.needed(src, keep);
        let block = src.inst(v).body();
        c.block(block, &mut |_, v| (!need.contains(&v)).then_some(Val::NONE));

        next.extend(keep.iter().map(|&k| c.get(body.ends[k])));
    }

    let mut out = c.b.close(open, &next).into_iter();

    let block = c.b.block();
    let f = c.b.func_mut();
    let new = *f.block(block).insts.last().expect("the loop was added");
    f.inst_mut(new).flags = src.inst(first).flags;

    for &(v, keep) in parts {
        let results: Vec<Val> = src.results(v).collect();

        for &k in keep {
            c.set(results[k], out.next().expect("one for each value"));
        }
    }
}

/// The body of a loop.
struct Body<'f> {
    /// The counter, and the values that it carries.
    params: Vec<Val>,

    /// What it carries to the next iteration.
    ends: &'f [Val],

    /// Its instructions, and its parameters with their number.
    inside: FxHashMap<Val, Option<usize>>,
}

impl<'f> Body<'f> {
    fn new(f: &'f Func, v: Val) -> Self {
        let body = f.inst(v).body();
        let params: Vec<Val> = f.block(body).params().collect();

        let mut inside: FxHashMap<_, _> = f.block(body).insts.iter().map(|&v| (v, None)).collect();
        inside.extend(params.iter().enumerate().map(|(k, &p)| (p, Some(k))));

        Self {
            params,
            ends: f.args(f.terminator(body).expect("a loop ends with yield")),
            inside,
        }
    }

    /// Returns what the given values need of the body, also by others that it carries.
    fn needed(&self, f: &Func, keep: &[usize]) -> FxHashSet<Val> {
        let mut out = FxHashSet::default();
        let mut work: Vec<Val> = keep.iter().map(|&k| self.ends[k]).collect();

        while let Some(v) = work.pop() {
            let Some(param) = self.inside.get(&v) else {
                continue;
            };

            if !out.insert(v) {
                continue;
            }

            match *param {
                None => work.extend(f.args(v)),
                Some(k) if k > 0 => work.push(self.ends[k - 1]),
                Some(_) => {}
            }
        }

        out
    }
}

// Loops that carry too much.

/// Divides the values that a loop carries into groups for loops of their own.
fn groups(f: &Func, v: Val) -> Vec<Vec<usize>> {
    let body = Body::new(f, v);
    let mut parts = parts(f, &body);

    // Groups of one size are best. Else the last one should not be much smaller.
    let count = body.ends.len();
    let size = (BUSY..=MOST)
        .max_by_key(|s| match count % s {
            0 => (1, *s),
            rest => (0, rest),
        })
        .expect("a range");

    let mut out = Vec::new();

    while !parts.is_empty() {
        let (mut group, mut have) = parts.remove(0);

        loop {
            // What shares the most work comes next.
            let next = (parts.iter().enumerate())
                .filter(|(_, p)| group.len() + p.0.len() <= size)
                .min_by_key(|(_, p)| p.1.difference(&have).count())
                .map(|(k, _)| k);

            let Some(k) = next else {
                break;
            };

            let (more, need) = parts.remove(k);
            group.extend(more);
            have.extend(need);
        }

        group.sort_unstable();
        out.push(group);
    }

    out
}

/// Returns the values that a loop carries, together with those that they depend on, and
/// what each of these sets needs of the body.
fn parts(f: &Func, body: &Body<'_>) -> Vec<(Vec<usize>, FxHashSet<Val>)> {
    let mut out: Vec<(Vec<usize>, FxHashSet<Val>)> = Vec::new();

    for k in 0..body.ends.len() {
        let mut keep = vec![k];
        let mut need = body.needed(f, &keep);
        need.insert(body.params[1 + k]);

        // Sets that have a carried value in common are one.
        let shares = |need: &FxHashSet<Val>, other: &FxHashSet<Val>| {
            body.params[1..]
                .iter()
                .any(|p| need.contains(p) && other.contains(p))
        };

        while let Some(at) = out.iter().position(|p| shares(&need, &p.1)) {
            let (others, more) = out.remove(at);
            keep.extend(others);
            need.extend(more);
        }

        keep.sort_unstable();
        out.push((keep, need));
    }

    out.sort_unstable_by_key(|p| p.0[0]);

    out
}

// Loops that carry little.

/// Finds loops of a block to join, and returns its instructions in an order where they
/// stand next to each other, if there are some.
fn join(f: &Func, b: Blk, joined: &mut Vec<Vec<Val>>) -> Option<Vec<Val>> {
    let is_small =
        |v: Val| f.inst(v).op == Op::Loop && (1..MOST).contains(&carried(f, v)) && is_plain(f, v);

    if f.block(b).insts.iter().filter(|&&v| is_small(v)).count() < 2 {
        return None;
    }

    let mut insts = f.block(b).insts.clone();
    let before = joined.len();
    let mut at = 0;

    while at < insts.len() {
        if !is_small(insts[at]) {
            at += 1;
            continue;
        }

        let first = insts[at];
        let mut group = vec![first];
        let mut width = carried(f, first);

        // What has to stay behind the loop, and the values and accesses of both.
        let mut late = Vec::new();
        let mut early = Vec::new();
        let mut moved = Moved::default();
        moved.add(f, first);

        let mut end = at + 1;

        while end < insts.len().min(at + NEAR) {
            let v = insts[end];

            // Nothing moves past a barrier.
            let mut stops = f.inst(v).op == Op::Yield;
            each(f, v, &mut |v| stops |= f.inst(v).op == Op::Barrier);

            if stops {
                break;
            }

            let is_alike = is_small(v)
                && f.args(v)[..3] == f.args(first)[..3]
                && f.inst(v).flags == f.inst(first).flags;
            let fits = is_alike && width + carried(f, v) <= MOST;

            if fits && !moved.holds(f, v) {
                width += carried(f, v);
                group.push(v);
                moved.add(f, v);
            } else if is_alike || moved.holds(f, v) {
                // A loop that is too much for this group may start the next one.
                late.push(v);
                moved.add(f, v);
            } else {
                early.push(v);
            }

            end += 1;
        }

        if group.len() == 1 {
            at += 1;
            continue;
        }

        let next = at + early.len() + group.len();
        insts.splice(
            at..end,
            early.into_iter().chain(group.iter().copied()).chain(late),
        );
        joined.push(group);
        at = next;
    }

    (joined.len() > before).then_some(insts)
}

/// Instructions that move behind others.
#[derive(Default)]
struct Moved {
    /// What they give.
    vals: FxHashSet<Val>,

    /// The pointers of their accesses, and whether these write.
    touches: Vec<(Val, bool)>,
}

impl Moved {
    fn add(&mut self, f: &Func, v: Val) {
        self.vals.insert(v);
        self.vals.extend(f.results(v));

        each(f, v, &mut |v| self.touches.extend(touch(f, v)));
    }

    /// Returns whether an instruction has to move, too: it needs one of the others, or
    /// the order of their accesses matters.
    fn holds(&self, f: &Func, v: Val) -> bool {
        let mut out = false;

        each(f, v, &mut |v| {
            out |= f.args(v).iter().any(|a| self.vals.contains(a));

            if let Some((ptr, writes)) = touch(f, v) {
                let clash = |&(p, w): &(Val, bool)| (w || writes) && alias(f, p, ptr) != Alias::No;
                out |= self.touches.iter().any(clash);
            }
        });

        out
    }
}

/// Visits an instruction and all those inside of it.
fn each(f: &Func, v: Val, visit: &mut impl FnMut(Val)) {
    visit(v);

    for b in f.inst(v).blocks() {
        f.walk(b, visit);
    }
}

/// Returns the pointer of an access, and whether it writes.
fn touch(f: &Func, v: Val) -> Option<(Val, bool)> {
    let op = f.inst(v).op;
    let writes = op.has(Class::WRITE);

    (op != Op::Assume && op != Op::Barrier && (writes || op.has(Class::READ)))
        .then(|| (f.args(v)[0], writes))
}
