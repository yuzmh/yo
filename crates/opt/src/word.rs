//! Operations on bits and lanes that GPUs lack, in terms of those that they have.
//!
//! All are straight code. A constant mask turns most of the work of `pdep` and `pext`
//! into constants, and a constant index leaves nothing of a `lookup`.

use yo_yl::{Builder, Func, Op, Scalar, Val, word};

use crate::copy::rebuild;

/// Returns whether [`expand`] replaces an operation.
pub(crate) fn is_missing(op: Op) -> bool {
    matches!(
        op,
        Op::Pdep | Op::Pext | Op::ClMul | Op::ClMulHi | Op::SDot2 | Op::Lookup | Op::Compress
    )
}

/// Replaces the operations that no GPU has.
pub(crate) fn expand(f: &Func) -> Func {
    rebuild(f, &mut |c, v| {
        let op = c.src.inst(v).op;

        if !is_missing(op) {
            return None;
        }

        let args = c.args(v);
        let (b, x, y) = (&mut c.b, args[0], args[1]);

        Some(match op {
            Op::SDot2 => dot(b, x, y, args[2]),
            Op::Lookup => lookup(b, x, y),
            Op::Compress => compress(b, x, y),
            _ => in_words(b, op, x, y),
        })
    })
}

/// Adds the products of the halves of words, which have a sign.
fn dot(b: &mut Builder, x: Val, y: Val, sum: Val) -> Val {
    [16, 0].into_iter().fold(sum, |sum, up| {
        let [x, y] = [x, y].map(|v| {
            let v = with(b, Op::Shl, v, up);
            with(b, Op::AShr, v, 16)
        });
        let product = b.binary(Op::Mul, x, y);

        b.binary(Op::Add, sum, product)
    })
}

/// Computes on words of 32 or 64 bits, which hold smaller integers.
fn in_words(b: &mut Builder, op: Op, x: Val, y: Val) -> Val {
    let elem = b.ty(x).elem();
    let word = if elem.bits() <= 32 {
        Scalar::I32
    } else {
        Scalar::I64
    };
    let [x, y] = [x, y].map(|v| b.resize(v, false, word));

    let out = match op {
        Op::Pdep => deposit(b, x, y),
        Op::Pext => extract(b, x, y),
        Op::ClMul => clmul(b, x, y),
        _ => clmul_hi(b, x, y, elem.bits()),
    };

    b.resize(out, false, elem)
}

/// Appends an operation whose second operand is a constant.
pub(crate) fn with(b: &mut Builder, op: Op, x: Val, c: u64) -> Val {
    let c = b.bits(b.ty(x), c);

    b.binary(op, x, c)
}

// Bits move by powers of two, as in "Hacker's Delight" by Warren, chapter 7.

/// The bits that move by 1, 2, 4 and so on places when all ones of a mask move down.
fn moves(b: &mut Builder, mask: Val) -> Vec<Val> {
    let bits = b.ty(mask).elem().bits();
    let mut mask = mask;
    let mut out = Vec::new();

    // Ones at the places above each zero.
    let zeros = with(b, Op::Xor, mask, u64::MAX);
    let mut above = with(b, Op::Shl, zeros, 1);

    for k in 0..bits.ilog2() {
        // Whether the number of zeros below is odd.
        let mut odd = above;

        for j in 0..bits.ilog2() {
            let more = with(b, Op::Shl, odd, 1 << j);
            odd = b.binary(Op::Xor, odd, more);
        }

        let moved = b.binary(Op::And, odd, mask);
        out.push(moved);

        let left = b.binary(Op::Xor, mask, moved);
        let down = with(b, Op::LShr, moved, 1 << k);
        mask = b.binary(Op::Or, left, down);

        let even = with(b, Op::Xor, odd, u64::MAX);
        above = b.binary(Op::And, above, even);
    }

    out
}

fn extract(b: &mut Builder, x: Val, mask: Val) -> Val {
    let mut out = b.binary(Op::And, x, mask);

    for (k, moved) in moves(b, mask).into_iter().enumerate() {
        let bits = b.binary(Op::And, out, moved);
        let left = b.binary(Op::Xor, out, bits);
        let down = with(b, Op::LShr, bits, 1 << k);
        out = b.binary(Op::Or, left, down);
    }

    out
}

/// Undoes the steps of [`extract`], the last one first.
fn deposit(b: &mut Builder, x: Val, mask: Val) -> Val {
    let mut out = x;

    for (k, moved) in moves(b, mask).into_iter().enumerate().rev() {
        let up = with(b, Op::Shl, out, 1 << k);
        let differ = b.binary(Op::Xor, out, up);
        let differ = b.binary(Op::And, differ, moved);
        out = b.binary(Op::Xor, out, differ);
    }

    b.binary(Op::And, out, mask)
}

/// Multiplies numbers with every fourth bit, whose sums have room for their carries,
/// and drops these. In the highest group of 64 bits they leave the word.
fn clmul(b: &mut Builder, x: Val, y: Val) -> Val {
    let ty = b.ty(x);
    let masks = [1, 2, 4, 8].map(|m| b.bits(ty, 0x1111_1111_1111_1111 * m));
    let [xs, ys] = [x, y].map(|v| masks.map(|m| b.binary(Op::And, v, m)));
    let mut out = b.int(ty, 0);

    for (k, &mask) in masks.iter().enumerate() {
        let mut sum = b.int(ty, 0);

        for (j, &x) in xs.iter().enumerate() {
            let part = b.binary(Op::Mul, x, ys[(k + 4 - j) % 4]);
            sum = b.binary(Op::Xor, sum, part);
        }

        let sum = b.binary(Op::And, sum, mask);
        out = b.binary(Op::Or, out, sum);
    }

    out
}

fn clmul_hi(b: &mut Builder, x: Val, y: Val, bits: u32) -> Val {
    let word = b.ty(x).elem().bits();

    // The whole product fits.
    if 2 * bits <= word {
        let out = clmul(b, x, y);

        return with(b, Op::LShr, out, bits.into());
    }

    // Reversed, the upper bits of a product are the lower ones. Operands at the top of
    // the word leave the upper half there.
    let [x, y] = [x, y].map(|v| {
        let v = with(b, Op::Shl, v, (word - bits).into());
        b.unary(Op::BitRev, v)
    });
    let out = clmul(b, x, y);
    let out = b.unary(Op::BitRev, out);

    // The product has one bit less than both operands.
    let up = with(b, Op::LShr, out, 1);

    with(b, Op::LShr, up, (word - bits).into())
}

/// Chooses between two halves of the table by each bit of the index.
fn lookup(b: &mut Builder, table: Val, index: Val) -> Val {
    let ty = b.ty(index);
    let to = ty.with(b.ty(table).elem());

    let mut lanes: Vec<Val> = (0..b.ty(table).lanes())
        .map(|k| {
            let one = b.lane(table, k);
            b.splat(one, to)
        })
        .collect();

    // An index with few bits does not reach the lanes beyond them.
    for k in 0..ty.elem().bits() {
        if lanes.len() == 1 {
            break;
        }

        let bit = b.bits(ty, 1 << k);
        let none = b.int(ty, 0);
        let bit = b.binary(Op::And, index, bit);
        let odd = b.binary(Op::Ne, bit, none);

        lanes = (lanes.chunks(2))
            .map(|pair| match *pair {
                [even, last] => b.select(odd, last, even),
                _ => pair[0],
            })
            .collect();
    }

    lanes[0]
}

/// Moves the lanes down by powers of two, each by the number of false ones before it.
fn compress(b: &mut Builder, v: Val, mask: Val) -> Val {
    let ty = b.ty(v);
    let n = ty.lanes();
    let ints = ty.with(Scalar::I32);
    let (none, stay) = (b.bits(ty, 0), b.bits(ints, 0));

    let rank = word::rank(b, mask);
    let lane = b.iota(ints);
    let by = b.binary(Op::Sub, lane, rank);
    let mut by = b.select(mask, by, stay);
    let mut out = b.select(mask, v, none);
    let mut step = 1;

    while step < n {
        let from: Vec<u32> = (step..n + step).collect();
        let bit = with(b, Op::And, by, step.into());
        let leaves = b.binary(Op::Ne, bit, stay);
        let no = b.bits(ty.with(Scalar::BOOL), 0);
        let comes = word::shuffle(b, leaves, no, &from);

        let mut shift = |x: Val, none: Val| {
            let next = word::shuffle(b, x, none, &from);
            let kept = b.select(leaves, none, x);
            b.select(comes, next, kept)
        };

        out = shift(out, none);
        by = shift(by, stay);
        step *= 2;
    }

    out
}
