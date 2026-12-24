//! Compares ways to know the users of a value.
//!
//! The workload is what an optimizer does to a program: a share of the
//! instructions turns out to equal an earlier value, and every operand that
//! named one must name the other. The variants are:
//!
//! - `forward`: a table of replacements, applied to the operands of later
//!   instructions during one sweep in program order. Keeps use counts.
//! - `linked`: intrusive doubly linked lists of uses, replaced eagerly.
//! - `lists`: one vector of users for each value, replaced eagerly.
//! - `rebuild`: replacement by a table, then all users again in one array.
//!
//! `cargo bench -p yo-yl --bench uses` prints nanoseconds for each instruction.
//! `forward` costs the least in large programs and allocates the least, so passes
//! rebuild a kernel in one sweep, and [`Func`](yo_yl::Func) keeps no users.

mod time;

use time::{Rng, allocs, median};

/// The operands of one instruction.
type Args = [u32; 2];

/// Stands for no value and for the end of a list.
const NONE: u32 = u32::MAX;

/// Returns operands and, for some instructions, the earlier value they equal.
fn program(n: usize) -> (Vec<Args>, Vec<u32>) {
    let mut rng = Rng(77);

    let args = (0..n)
        .map(|i| [(); 2].map(|()| i.saturating_sub(1 + rng.below(24)) as u32))
        .collect();

    let same = (0..n)
        .map(|i| {
            if i > 0 && rng.below(5) == 0 {
                rng.below(i) as u32
            } else {
                NONE
            }
        })
        .collect();

    (args, same)
}

/// Returns the new operands and the number of uses of each value.
fn forward(args: &[Args], same: &[u32]) -> (Vec<Args>, Vec<u32>) {
    let mut out = args.to_vec();
    let mut map: Vec<u32> = Vec::with_capacity(out.len());
    let mut uses = vec![0u32; out.len()];

    for (i, inst) in out.iter_mut().enumerate() {
        for a in inst {
            *a = map.get(*a as usize).copied().unwrap_or(*a);
            uses[*a as usize] += 1;
        }

        map.push(if same[i] == NONE {
            i as u32
        } else {
            map[same[i] as usize]
        });
    }

    (out, uses)
}

/// Returns the new operands.
fn linked(args: &[Args], same: &[u32]) -> Vec<Args> {
    let mut out = args.to_vec();

    // The first use of each value.
    let mut head = vec![NONE; out.len()];

    // The previous and next use of the use with index `inst * 2 + operand`.
    let mut links = vec![[NONE; 2]; out.len() * 2];

    for (i, inst) in out.iter().enumerate() {
        for (k, &a) in inst.iter().enumerate() {
            let at = (i * 2 + k) as u32;
            let old = std::mem::replace(&mut head[a as usize], at);
            links[at as usize] = [NONE, old];

            if old != NONE {
                links[old as usize][0] = at;
            }
        }
    }

    for i in 0..out.len() {
        if same[i] == NONE {
            continue;
        }

        let to = same[i] as usize;
        let mut at = std::mem::replace(&mut head[i], NONE);

        while at != NONE {
            let next = links[at as usize][1];
            out[at as usize / 2][at as usize % 2] = to as u32;

            // Put the use into the list of the other value.
            let old = std::mem::replace(&mut head[to], at);
            links[at as usize] = [NONE, old];

            if old != NONE {
                links[old as usize][0] = at;
            }

            at = next;
        }
    }

    out
}

/// Returns the new operands.
fn lists(args: &[Args], same: &[u32]) -> Vec<Args> {
    let mut out = args.to_vec();
    let mut users: Vec<Vec<u32>> = vec![Vec::new(); out.len()];

    for (i, inst) in out.iter().enumerate() {
        for &a in inst {
            users[a as usize].push(i as u32);
        }
    }

    for i in 0..out.len() {
        if same[i] == NONE {
            continue;
        }

        for user in std::mem::take(&mut users[i]) {
            for a in &mut out[user as usize] {
                if *a == i as u32 {
                    *a = same[i];
                }
            }

            users[same[i] as usize].push(user);
        }
    }

    out
}

/// Returns the new operands, where the users of each value start, and the users.
fn rebuild(args: &[Args], same: &[u32]) -> (Vec<Args>, Vec<u32>, Vec<u32>) {
    let (out, uses) = forward(args, same);

    let mut start = Vec::with_capacity(uses.len() + 1);
    let mut sum = 0;

    for n in uses {
        start.push(sum);
        sum += n;
    }

    start.push(sum);

    let mut next = start.clone();
    let mut users = vec![0; sum as usize];

    for (i, inst) in out.iter().enumerate() {
        for &a in inst {
            users[next[a as usize] as usize] = i as u32;
            next[a as usize] += 1;
        }
    }

    (out, start, users)
}

fn main() {
    for n in [100, 10_000, 1_000_000] {
        let (args, same) = program(n);

        let report = |name: &str, time: f64, (count, bytes): (usize, usize)| {
            println!(
                "{n:>8} {name:<8} {time:>7.2} ns/inst  allocs {count:>8}  bytes/inst {:>6.1}",
                bytes as f64 / n as f64
            );
        };

        let time = median(n, || forward(&args, &same));
        report("forward", time, allocs(|| forward(&args, &same)));

        let time = median(n, || rebuild(&args, &same));
        report("rebuild", time, allocs(|| rebuild(&args, &same)));

        let time = median(n, || linked(&args, &same));
        report("linked", time, allocs(|| linked(&args, &same)));

        let time = median(n, || lists(&args, &same));
        report("lists", time, allocs(|| lists(&args, &same)));
    }
}
