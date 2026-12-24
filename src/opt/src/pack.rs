//! Arithmetic on many narrow elements in one word.
//!
//! Elements of 1, 2 or 4 bits lie side by side in memory. A tile of them that is
//! read and written in whole words needs no unpacking for logic, and sums only need
//! care at the top bit of each element. This pass finds stores, and sums of
//! Booleans, whose inputs can stay packed, and computes them on words of 32 bits.

use std::cell::OnceCell;

use rustc_hash::FxHashMap;
use yo_ana::{Facts, strides};
use yo_yl::{Blk, Func, Op, Scalar, Ty, Val};

use crate::rebuild::{Copier, rebuild};

/// Bits of a word.
const WORD: u32 = 32;

/// The words of each tile that has some.
type Words = FxHashMap<Val, Val>;

/// Returns the kernel with packed arithmetic, or `None` if nothing can be packed.
pub fn pack(f: &Func) -> Option<Func> {
    let mut packer = Packer {
        f,
        facts: OnceCell::new(),
        can: FxHashMap::default(),
    };

    // Stores and sums that take words, and the tile that each needs as words.
    let mut roots = Vec::new();

    f.walk(Blk::ENTRY, &mut |v| {
        roots.extend(packer.root(v).map(|x| (v, x)));
    });

    if roots.is_empty() {
        return None;
    }

    // The tiles that the roots depend on have to exist as words too.
    let mut need = vec![false; f.len()];
    let mut work: Vec<Val> = roots.iter().map(|r| r.1).collect();

    while let Some(v) = work.pop() {
        let seen = std::mem::replace(&mut need[v.idx()], true);

        // The index of a load is a tile as well, but no word.
        if !seen && f.inst(v).op != Op::Load {
            work.extend(f.args(v).iter().filter(|a| f.ty(**a).is_tile()));
        }
    }

    let mut words = Words::default();

    Some(rebuild(f, &mut |c, v| {
        if let Some(&(_, x)) = roots.iter().find(|r| r.0 == v) {
            return Some(finish(c, v, x, &words));
        }

        // Others may still use the elements, so the tile itself is copied as well.
        if need[v.idx()] {
            let new = word(c, v, &words);
            words.insert(v, new);
        }

        None
    }))
}

/// Finds out what can be packed.
struct Packer<'f> {
    f: &'f Func,

    /// Facts about the kernel, once an index asks for them.
    facts: OnceCell<Facts>,

    /// Whether a tile can be computed in words.
    can: FxHashMap<Val, bool>,
}

impl Packer<'_> {
    /// Returns the tile that a store or sum can take as words.
    fn root(&mut self, v: Val) -> Option<Val> {
        let f = self.f;
        let inst = f.inst(v);
        let args = f.args(v);

        match inst.op {
            Op::Store => {
                let data = args[2];
                let bits = f.ty(data).elem().bits();

                let ok =
                    f.ty(data).is_tile() && self.can_pack(data) && self.is_dense(args[1], bits);

                ok.then_some(data)
            }

            Op::Reduce if inst.monoid() == Op::Add && f.inst(args[0]).op == Op::Zext => {
                let data = f.args(args[0])[0];
                let ty = f.ty(data);

                let ok = inst.ty.is_scalar()
                    && inst.ty.elem().bits() >= 16
                    && ty.elem() == Scalar::BOOL
                    && f.count(ty).is_multiple_of(WORD)
                    && f.inst(data).op != Op::Const
                    && self.can_pack(data);

                ok.then_some(data)
            }

            _ => None,
        }
    }

    /// Returns whether a tile can be computed in words.
    fn can_pack(&mut self, v: Val) -> bool {
        if let Some(&known) = self.can.get(&v) {
            return known;
        }

        let f = self.f;
        let inst = f.inst(v);
        let args = f.args(v);

        let elem = inst.ty.elem();
        let bits = elem.bits();
        let fits = inst.ty.is_tile() && elem.is_int() && matches!(bits, 1 | 2 | 4);

        let out = fits
            && match inst.op {
                Op::Const | Op::Splat => true,
                Op::And | Op::Or | Op::Xor => self.can_pack(args[0]) && self.can_pack(args[1]),
                Op::Add | Op::Sub => bits > 1 && self.can_pack(args[0]) && self.can_pack(args[1]),
                Op::Load => self.is_dense(args[1], bits),
                _ => false,
            };

        self.can.insert(v, out);

        out
    }

    /// Returns whether an index leads to whole words of consecutive elements.
    fn is_dense(&self, index: Val, bits: u32) -> bool {
        let f = self.f;
        let shape = f.shape(f.ty(index));
        let per_word = WORD / bits;

        let Some(steps) = strides(f, index) else {
            return false;
        };

        let consecutive = shape
            .dims()
            .iter()
            .zip(shape.strides())
            .zip(steps)
            .all(|((&d, want), step)| d == 1 || step == i64::from(want));

        consecutive
            && shape.len().is_multiple_of(per_word)
            && self.is_aligned(index, per_word.ilog2())
    }

    /// Returns whether the first element of an index is a multiple of `2^log`.
    fn is_aligned(&self, v: Val, log: u32) -> bool {
        let f = self.f;

        match f.inst(v).op {
            Op::Iota => true,
            Op::Add | Op::Sub | Op::Or => f.args(v).iter().all(|&a| self.is_aligned(a, log)),

            _ => {
                let facts = self.facts.get_or_init(|| Facts::new(f));

                facts.get(v).trailing() >= log
            }
        }
    }
}

/// Returns the type of the words that hold a tile.
fn word_ty(c: &mut Copier<'_>, ty: Ty) -> Ty {
    let count = c.src.count(ty) * ty.elem().bits() / WORD;

    c.b.tile(Scalar::I32, &[count])
}

/// Repeats the bits of an element over a word.
fn repeat(bits: u64, width: u32) -> u64 {
    (0..WORD / width).fold(0, |word, k| word | bits << (k * width))
}

/// Returns the words of a tile.
fn get(c: &mut Copier<'_>, v: Val, words: &Words) -> Val {
    let Some(bits) = c.src.bits(v) else {
        return words[&v];
    };

    let ty = c.src.ty(v);
    let to = word_ty(c, ty);

    c.b.bits(to, repeat(bits, ty.elem().bits()))
}

/// Returns the word index of a dense index of elements.
fn word_index(c: &mut Copier<'_>, index: Val, bits: u32, to: Ty) -> Val {
    // The new index starts at the first element divided by the elements of a word.
    let first = c.first(index);
    let ty = c.b.ty(first);
    let log = c.b.int(ty, i64::from((WORD / bits).ilog2()));
    let start = c.b.binary(Op::LShr, first, log);

    let to = to.with(ty.elem());
    let start = c.b.splat(start, to);
    let lane = c.b.iota(to);

    c.b.binary(Op::Add, start, lane)
}

/// Computes a tile in words.
fn word(c: &mut Copier<'_>, v: Val, words: &Words) -> Val {
    let src = c.src;
    let inst = src.inst(v);
    let args = src.args(v);

    let bits = inst.ty.elem().bits();
    let to = word_ty(c, inst.ty);

    match inst.op {
        Op::Load => {
            let ptr = c.get(args[0]);
            let at = word_index(c, args[1], bits, to);

            c.b.load(to, ptr, at)
        }

        Op::Splat => {
            let x = c.get(args[0]);
            let x = c.b.cast(Op::Zext, x, Scalar::I32);

            // The product has a copy of the element at each one.
            let ones = c.b.int(Ty::I32, repeat(1, bits) as i64);
            let x = c.b.binary(Op::Mul, x, ones);

            c.b.splat(x, to)
        }

        op => {
            let [x, y] = [args[0], args[1]].map(|a| get(c, a, words));

            match op {
                Op::Add => add(c, x, y, bits),
                Op::Sub => sub(c, x, y, bits),
                _ => c.b.binary(op, x, y),
            }
        }
    }
}

/// Returns words with only the top bit of each element, and words with all others.
fn halves(c: &mut Copier<'_>, ty: Ty, bits: u32) -> (Val, Val) {
    let top = repeat(1 << (bits - 1), bits);

    (c.b.bits(ty, top), c.b.bits(ty, !top))
}

/// Adds the elements of words. No carry leaves an element, as the lower bits are
/// added alone, and the top bits without their carry.
fn add(c: &mut Copier<'_>, x: Val, y: Val, bits: u32) -> Val {
    let (high, low) = halves(c, c.b.ty(x), bits);

    let low_y = c.b.binary(Op::And, y, low);
    let differ = c.b.binary(Op::Xor, x, y);

    let low_x = c.b.binary(Op::And, x, low);
    let sum = c.b.binary(Op::Add, low_x, low_y);
    let tops = c.b.binary(Op::And, differ, high);

    c.b.binary(Op::Xor, sum, tops)
}

/// Subtracts the elements of words. The top bit of each is set before, so that no
/// element borrows from the next, and corrected after.
fn sub(c: &mut Copier<'_>, x: Val, y: Val, bits: u32) -> Val {
    let ty = c.b.ty(x);
    let (high, low) = halves(c, ty, bits);

    let low_y = c.b.binary(Op::And, y, low);
    let differ = c.b.binary(Op::Xor, x, y);

    let guard = c.b.binary(Op::Or, x, high);
    let sum = c.b.binary(Op::Sub, guard, low_y);
    let ones = c.b.bits(ty, u64::MAX);
    let same = c.b.binary(Op::Xor, differ, ones);
    let tops = c.b.binary(Op::And, same, high);

    c.b.binary(Op::Xor, sum, tops)
}

/// Writes words, or counts their ones. Returns what takes the place of the root.
fn finish(c: &mut Copier<'_>, root: Val, x: Val, words: &Words) -> Val {
    let src = c.src;
    let inst = src.inst(root);

    let data = get(c, x, words);

    if inst.op == Op::Reduce {
        let ones = c.b.unary(Op::Popcnt, data);
        let sum = c.b.reduce(Op::Add, ones, 1);

        return c.b.resize(sum, false, inst.ty.elem());
    }

    let args = src.args(root);
    let ptr = c.get(args[0]);
    let to = c.b.ty(data);
    let at = word_index(c, args[1], src.ty(x).elem().bits(), to);
    c.b.store(ptr, at, data);

    Val::NONE
}
