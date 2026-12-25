//! Sums over subgroups that wait for others, and until a loop has ended.
//!
//! The sum of two such sums is that of what each thread adds itself, so threads add first
//! and combine once.
//!
//! A loop that adds the sum of a subgroup in each iteration can as well let each thread add
//! its own values, and combine these sums once behind the loop:
//!
//! ```text
//! s = loop (p) { yield p + sub_reduce x }    ->    s = sub_reduce (loop (p) { yield p + x })
//! ```

use yo_yl::{Blk, Class, Flags, Func, Inst, Op, Val};

use crate::copy::Copier;

/// A carried value to which each iteration only adds sums of the subgroup.
struct Sum {
    /// The loop, and which of its carried values this is.
    of: (Val, usize),

    /// One of the reductions, which tells the operation.
    reduce: Val,
}

/// What changes in a kernel.
struct Plan {
    /// How often each value is used.
    uses: Vec<u32>,

    /// Whether two sums become one somewhere.
    pairs: bool,
    sums: Vec<Sum>,

    /// Reductions that give way to their operand.
    gone: Vec<Val>,

    /// The operations that add to the carried values.
    steps: Vec<Val>,
}

/// Returns a kernel with fewer sums of subgroups, or `None` if there is nothing to do.
pub(crate) fn late(f: &Func) -> Option<Func> {
    let mut uses = vec![0u32; f.len()];
    f.walk(Blk::ENTRY, &mut |v| {
        f.args(v).iter().for_each(|a| uses[a.idx()] += 1);
    });

    let mut plan = Plan {
        uses,
        pairs: false,
        sums: Vec::new(),
        gone: Vec::new(),
        steps: Vec::new(),
    };
    f.walk(Blk::ENTRY, &mut |v| {
        if f.inst(v).op == Op::Loop {
            plan.add(f, v);
        }

        plan.pairs |= plan.joins(f, v) && f.args(v).iter().all(|&a| is_sum(f, a, f.inst(v)));
    });

    if plan.sums.is_empty() && !plan.pairs {
        return None;
    }

    let mut c = Copier::new(f);
    c.block(Blk::ENTRY, &mut |c, v| plan.replace(c, v));

    Some(c.b.finish())
}

impl Plan {
    /// Returns whether an operation may combine its operands in another order, and nobody
    /// else sees them.
    fn joins(&self, f: &Func, v: Val) -> bool {
        let inst = f.inst(v);
        let args = f.args(v);

        inst.op.has(Class::COMM)
            && args.len() == 2
            && is_free(inst.op, inst.flags)
            && args.iter().all(|a| self.uses[a.idx()] == 1)
    }

    /// Looks at each carried value of a loop.
    fn add(&mut self, f: &Func, v: Val) {
        let body = f.inst(v).body();
        let end = f.terminator(body).expect("verified");
        let params = f.block(body).params().skip(1);

        for (k, (p, &next)) in params.zip(f.args(end)).enumerate() {
            let (mut gone, mut steps) = (Vec::new(), Vec::new());
            let mut found = false;
            let mut work = vec![next];
            let op = f.inst(next).op;

            // Every operation on the way from the parameter to the next value is the same,
            // and nobody else sees its result.
            let fits = f.ty(p).is_scalar()
                && op.has(Class::COMM)
                && loop {
                    let Some(v) = work.pop() else { break true };
                    let inst = f.inst(v);

                    if self.uses[v.idx()] != 1 {
                        break false;
                    }

                    if v == p {
                        found = true;
                    } else if inst.op == op && is_free(op, inst.flags) {
                        steps.push(v);
                        work.extend(f.args(v));
                    } else if is_sum(f, v, f.inst(next)) {
                        gone.push(v);
                    } else {
                        break false;
                    }
                };

            if !fits || !found {
                continue;
            }

            if let Some(&reduce) = gone.first() {
                self.sums.push(Sum { of: (v, k), reduce });
                self.gone.extend(gone);
                self.steps.extend(steps);
            }
        }
    }

    fn replace(&self, c: &mut Copier<'_>, v: Val) -> Option<Val> {
        let src = c.src;

        if self.gone.contains(&v) {
            return Some(c.get(src.args(v)[0]));
        }

        if self.steps.contains(&v) {
            let args = c.args(v);
            let inst = src.inst(v);

            return Some(c.b.elem(inst.op, &args, kept(inst.op, inst.flags)));
        }

        let sums: Vec<&Sum> = self.sums.iter().filter(|s| s.of.0 == v).collect();
        if sums.is_empty() {
            return if self.joins(src, v) {
                self.pair(c, v)
            } else {
                None
            };
        }

        // Each thread starts at nothing, since all of them add up.
        let mut args = c.args(v);
        let starts: Vec<Val> = (sums.iter())
            .map(|s| {
                let ty = src.ty(s.reduce);
                let none = src.inst(s.reduce).monoid().identity(ty.elem());
                let none = c.b.bits(ty, none);

                std::mem::replace(&mut args[3 + s.of.1], none)
            })
            .collect();

        c.flow(v, &args, &mut |c, v| self.replace(c, v));

        for (s, start) in sums.iter().zip(starts) {
            let old = src.results(v).nth(s.of.1).expect("a result for each value");
            let own = c.get(old);
            let inst = src.inst(s.reduce);

            let sum = total(c, inst, own);
            let all = c.b.elem(
                inst.monoid(),
                &[start, sum],
                kept(inst.monoid(), inst.flags),
            );
            c.set(old, all);
        }

        Some(Val::NONE)
    }
}

impl Plan {
    /// Combines two sums that the copy has, one of which may come from a pair itself.
    fn pair(&self, c: &mut Copier<'_>, v: Val) -> Option<Val> {
        let inst = c.src.inst(v);
        let args = c.args(v);
        let f = c.b.func();

        if !args.iter().all(|&a| is_sum(f, a, inst)) {
            return None;
        }

        let reduce = *f.inst(args[0]);
        let own: Vec<Val> = args.iter().map(|&a| f.args(a)[0]).collect();
        let own = c.b.elem(inst.op, &own, kept(inst.op, inst.flags));

        Some(total(c, &reduce, own))
    }
}

/// Appends another sum of a subgroup like the given one.
fn total(c: &mut Copier<'_>, like: &Inst, own: Val) -> Val {
    let sum = Inst::new(Op::SubReduce, like.ty, &[own])
        .with_sub(like.sub)
        .with_flags(like.flags);

    c.b.push(sum)
}

/// Returns whether a value is the sum of a subgroup by the operation of an instruction.
fn is_sum(f: &Func, v: Val, by: &Inst) -> bool {
    let inst = f.inst(v);

    inst.op == Op::SubReduce && inst.monoid() == by.op && is_free(by.op, inst.flags)
}

/// Returns the flags that remain for the sum of one thread, which may pass limits that the
/// sum of all does not.
fn kept(op: Op, flags: Flags) -> Flags {
    if op.has(Class::INT) {
        Flags::NONE
    } else {
        flags
    }
}

/// Returns whether an operation may combine its values in another order.
fn is_free(op: Op, flags: Flags) -> bool {
    let exact = matches!(op, Op::FAdd | Op::FMul);

    !exact || flags.has(Flags::REASSOC)
}
