//! Arithmetic on many narrow elements in one word.
//!
//! Elements of 1, 2 or 4 bits lie side by side in memory. A tile of them that is
//! read and written in whole words needs no unpacking for logic, for choices between and
//! comparisons of Booleans, and sums only need care at the top bit of each element. This
//! pass finds stores and reductions whose inputs can stay packed, and computes them on
//! words of 32 bits.
//!
//! The words of a tile have its shape, with a shorter last dimension. If that does not
//! consist of whole words, they have one dimension for all elements.

use std::cell::OnceCell;

use rustc_hash::FxHashMap;
use yo_ana::{Facts, strides};
use yo_yl::{Blk, Func, Op, Scalar, Ty, Val};

use crate::copy::{Copier, rebuild};

/// Bits of a word.
const WORD: u32 = 32;

/// The words of each tile that has some.
type Words = FxHashMap<Val, Val>;

/// Returns the kernel with packed arithmetic, or `None` if nothing can be packed.
pub(crate) fn pack(f: &Func) -> Option<Func> {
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

            Op::Reduce if args.iter().all(|&a| f.ty(a).is_tile()) => {
                let sum = Sum::of(f, v)?;
                let ty = f.ty(sum.data);

                // The words have the last dimension apart, or none.
                let last = f.shape(ty).dims().len() as u32 - 1;
                let whole = inst.ty.is_scalar() || has_rows(f, ty) && inst.imm() >> last & 1 == 1;

                let ok = whole
                    && f.inst(sum.data).op != Op::Const
                    && (f.count(ty) * ty.elem().bits()).is_multiple_of(WORD)
                    && self.can_pack(sum.data);

                ok.then_some(sum.data)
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
                Op::And | Op::Or | Op::Xor => self.can_pack_all(args),
                Op::Add | Op::Sub => bits > 1 && self.can_pack_all(args),

                // Comparisons of Booleans are logic, and so are choices between them.
                Op::Eq | Op::Ne | Op::Ult | Op::Ule if f.ty(args[0]).elem() == Scalar::BOOL => {
                    self.can_pack_all(args)
                }

                Op::Select if bits == 1 => self.can_pack_all(args),

                // Whole rows repeat.
                Op::Broadcast => {
                    let from = f.ty(args[0]);
                    let row = |ty| f.shape(ty).dims().last();

                    row(from) == row(inst.ty) && has_rows(f, from) && self.can_pack(args[0])
                }

                Op::Load => self.is_dense(args[1], bits),
                _ => false,
            };

        self.can.insert(v, out);

        out
    }

    fn can_pack_all(&mut self, args: &[Val]) -> bool {
        args.iter().all(|&a| self.can_pack(a))
    }

    /// Returns whether an index leads to whole words of consecutive elements.
    fn is_dense(&self, index: Val, bits: u32) -> bool {
        let f = self.f;
        let shape = f.shape(f.ty(index));
        let per_word = WORD / bits;

        let consecutive = shape
            .dims()
            .iter()
            .zip(shape.strides())
            .zip(strides(f, index))
            .all(|((&d, want), step)| d == 1 || step == Some(i64::from(want)));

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

/// A sum of packed elements that became wide numbers.
struct Sum {
    /// The packed tile.
    data: Val,

    /// What the sum is multiplied by.
    scale: u64,

    /// What each element adds to that.
    base: u64,

    /// Whether the elements have a sign.
    signed: bool,
}

impl Sum {
    /// Returns what the reduction `v` adds, if it is such a sum. A sum of 32 bits with its
    /// upper bits cut off wraps like one of fewer bits, and never wraps itself.
    fn of(f: &Func, v: Val) -> Option<Self> {
        let from = f.args(v)[0];
        let args = f.args(from);

        let sum = |data, signed| Self {
            data,
            scale: 1,
            base: 0,
            signed,
        };

        let out = match (f.inst(v).monoid(), f.inst(from).op) {
            (Op::Add, Op::Zext) => sum(args[0], false),
            (Op::Add, Op::Sext) => sum(args[0], true),

            // `a` where it is true and `b` elsewhere is `b + (a - b) * x`.
            (Op::Add, Op::Select) => {
                let (a, b) = (f.bits(args[1])?, f.bits(args[2])?);

                Self {
                    scale: a.wrapping_sub(b),
                    base: b,
                    ..sum(args[0], false)
                }
            }

            _ => return None,
        };

        matches!(f.ty(out.data).elem().bits(), 1 | 2 | 4).then_some(out)
    }
}

/// Returns whether the last dimension of a tile consists of whole words.
fn has_rows(f: &Func, ty: Ty) -> bool {
    let row = f.shape(ty).dims().last();

    row.is_some_and(|d| (d * ty.elem().bits()).is_multiple_of(WORD))
}

/// Returns the type of the words that hold a tile.
fn word_ty(c: &mut Copier<'_>, ty: Ty) -> Ty {
    let bits = ty.elem().bits();

    if !has_rows(c.src, ty) {
        let count = c.src.count(ty) * bits / WORD;

        return c.b.tile(Scalar::I32, &[count]);
    }

    let mut dims = c.src.shape(ty).dims().to_vec();
    let row = dims.last_mut().expect("a tile has dimensions");
    *row = *row * bits / WORD;

    c.b.tile(Scalar::I32, &dims)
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
    let start = c.b.binary(Op::AShr, first, log);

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

        Op::Broadcast => {
            let x = get(c, args[0], words);

            c.b.broadcast(x, to)
        }

        Op::Select => {
            let [mask, x, y] = [args[0], args[1], args[2]].map(|a| get(c, a, words));

            // Where the mask is set, the difference turns `y` into `x`.
            let differ = c.b.binary(Op::Xor, x, y);
            let differ = c.b.binary(Op::And, differ, mask);

            c.b.binary(Op::Xor, y, differ)
        }

        op => {
            let [x, y] = [args[0], args[1]].map(|a| get(c, a, words));

            match op {
                Op::Add => add(c, x, y, bits),
                Op::Sub => sub(c, x, y, bits),
                Op::Ne => c.b.binary(Op::Xor, x, y),

                Op::Eq => {
                    let differ = c.b.binary(Op::Xor, x, y);
                    not(c, differ)
                }

                Op::Ult => {
                    let no = not(c, x);
                    c.b.binary(Op::And, no, y)
                }

                Op::Ule => {
                    let no = not(c, x);
                    c.b.binary(Op::Or, no, y)
                }

                _ => c.b.binary(op, x, y),
            }
        }
    }
}

/// Returns words with all bits the other way.
fn not(c: &mut Copier<'_>, x: Val) -> Val {
    let ones = c.b.bits(c.b.ty(x), u64::MAX);

    c.b.binary(Op::Xor, x, ones)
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
    let same = not(c, differ);
    let tops = c.b.binary(Op::And, same, high);

    c.b.binary(Op::Xor, sum, tops)
}

/// Adds the elements of each word, up to a sum of 255.
fn total(c: &mut Copier<'_>, x: Val, bits: u32) -> Val {
    if bits == 1 {
        return c.b.unary(Op::Popcnt, x);
    }

    let ty = c.b.ty(x);
    let mut out = x;
    let mut width = bits;

    // Neighbors add up to one number of twice the width.
    while width < 8 {
        let low = c.b.bits(ty, repeat((1 << width) - 1, 2 * width));
        let by = c.b.bits(ty, u64::from(width));

        let odd = c.b.binary(Op::LShr, out, by);
        let odd = c.b.binary(Op::And, odd, low);
        let even = c.b.binary(Op::And, out, low);

        out = c.b.binary(Op::Add, even, odd);
        width *= 2;
    }

    // The product has the sum of all bytes in the upper one.
    let ones = c.b.bits(ty, repeat(1, 8));
    let by = c.b.bits(ty, 24);
    let out = c.b.binary(Op::Mul, out, ones);

    c.b.binary(Op::LShr, out, by)
}

/// Adds the elements of words for a reduction.
fn reduce(c: &mut Copier<'_>, root: Val, mut data: Val) -> Val {
    let src = c.src;
    let inst = src.inst(root);
    let sum = Sum::of(src, root).expect("checked before");
    let ty = src.ty(sum.data);
    let bits = ty.elem().bits();

    // With the sign flipped, an element is larger by its weight.
    let mut base = sum.base;

    if sum.signed {
        let sign = repeat(1 << (bits - 1), bits);
        let sign = c.b.bits(c.b.ty(data), sign);

        data = c.b.binary(Op::Xor, data, sign);
        base = base.wrapping_sub(1 << (bits - 1));
    }

    let words = total(c, data, bits);
    let axes = if has_rows(src, ty) { inst.imm() } else { 1 };
    let out = c.b.reduce(Op::Add, words, axes);
    let out = c.b.resize(out, false, inst.ty.elem());

    // Each result has the same number of elements.
    let to = c.b.ty(out);
    let count = u64::from(src.count(ty) / src.count(inst.ty));
    let scale = c.b.bits(to, sum.scale);
    let base = c.b.bits(to, base.wrapping_mul(count));

    let out = c.b.binary(Op::Mul, out, scale);

    c.b.binary(Op::Add, out, base)
}

/// Writes words, or adds their elements. Returns what takes the place of the root.
fn finish(c: &mut Copier<'_>, root: Val, x: Val, words: &Words) -> Val {
    let src = c.src;
    let data = get(c, x, words);

    if src.inst(root).op == Op::Reduce {
        return reduce(c, root, data);
    }

    let args = src.args(root);
    let ptr = c.get(args[0]);
    let to = c.b.ty(data);
    let at = word_index(c, args[1], src.ty(x).elem().bits(), to);
    c.b.store(ptr, at, data);

    Val::NONE
}
