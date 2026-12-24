//! Which values a kernel needs, and how often.

use std::mem::replace;

use yo_yl::{Blk, Class, Func, Op, Val};

use crate::facts::yields;

/// Returns how many operands name each value.
pub fn uses(f: &Func) -> Vec<u32> {
    let mut out = vec![0; f.len()];

    f.walk(Blk::ENTRY, &mut |v| {
        for a in f.args(v) {
            out[a.idx()] += 1;
        }
    });

    out
}

/// Values found to be live, and those whose operands still wait.
struct Marks {
    live: Vec<bool>,
    work: Vec<Val>,
}

impl Marks {
    fn add(&mut self, v: Val) {
        if !replace(&mut self.live[v.idx()], true) {
            self.work.push(v);
        }
    }
}

/// Returns which values the effects of a kernel depend on.
///
/// A carried value of a loop is needed only if something other than its own next
/// value needs it.
pub fn live(f: &Func) -> Vec<bool> {
    let mut marks = Marks {
        live: vec![false; f.len()],
        work: Vec::new(),
    };

    // The instruction that owns each block.
    let mut owners = vec![Val::NONE; f.block_count()];

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);

        for b in inst.blocks() {
            owners[b.idx()] = v;
        }

        if inst.op.has(Class::WRITE) {
            marks.add(v);
        }
    });

    let homes = homes(f);
    let mut runs = vec![false; f.block_count()];

    while let Some(v) = marks.work.pop() {
        let inst = f.inst(v);
        let args = f.args(v);
        let k = inst.sub as usize;

        // A block with something live needs the instruction that owns it.
        if !inst.op.has(Class::FREE) {
            let home = homes[v.idx()];
            let owner = owners[home.idx()];

            if !replace(&mut runs[home.idx()], true) && owner != Val::NONE {
                marks.add(owner);
            }
        }

        match inst.op {
            // Bounds decide how often the body runs. Carried values wait until
            // something asks for them.
            Op::Loop => args[..3].iter().for_each(|&a| marks.add(a)),
            Op::Repeat => marks.add(yields(f, inst.body())[0]),

            Op::Result => {
                let from = f.owner(v);
                let owner = f.inst(from);
                marks.add(from);

                // The condition of a `Repeat` stands before the values.
                let skip = usize::from(owner.op == Op::Repeat);

                for b in owner.blocks() {
                    marks.add(yields(f, b)[k + skip]);
                }

                match owner.op {
                    Op::Loop => marks.add(f.args(from)[k + 3]),
                    Op::Repeat => marks.add(f.args(from)[k]),
                    _ => {}
                }
            }

            Op::Arg => {
                let body = f.arg_block(v);
                let from = owners[body.idx()];
                marks.add(from);

                // A carried value needs its first and its next value. The first
                // parameter of a `Loop` is the counter.
                match f.inst(from).op {
                    Op::Loop if k > 0 => {
                        marks.add(yields(f, body)[k - 1]);
                        marks.add(f.args(from)[k + 2]);
                    }

                    Op::Repeat => {
                        marks.add(yields(f, body)[k + 1]);
                        marks.add(f.args(from)[k]);
                    }

                    _ => {}
                }
            }

            _ => args.iter().for_each(|&a| marks.add(a)),
        }
    }

    marks.live
}

/// Returns the block of each instruction.
fn homes(f: &Func) -> Vec<Blk> {
    let mut out = vec![Blk::ENTRY; f.len()];

    for b in (0..f.block_count() as u32).map(Blk) {
        for &v in &f.block(b).insts {
            out[v.idx()] = b;
        }
    }

    out
}
