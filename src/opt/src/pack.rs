//! Arithmetic on many narrow elements in one word.
//!
//! Elements of 1, 2 or 4 bits lie side by side in memory. A tile of them that is
//! read and written in whole words needs no unpacking for logic, and sums only need
//! care at the top bit of each element. This pass finds stores, and sums of
//! Booleans, whose inputs can stay packed, and computes them on words of 32 bits.

use rustc_hash::FxHashMap;
use yo_ana::{Facts, strides};
use yo_yl::{Blk, Class, Func, Inst, Op, Scalar, Ty, Val};

use crate::rebuild::{Copier, rebuild};

/// Bits of a word.
const WORD: u32 = 32;

struct Packer<'f> {
    f: &'f Func,
    facts: Facts,
    /// Whether a tile can be computed in words.
    can: FxHashMap<Val, bool>,
}

impl Packer<'_> {
    /// Returns whether an index leads to whole words of consecutive elements.
    fn is_dense(&self, index: Val, bits: u32) -> bool {
        let f = self.f;
        let shape = f.shape(f.ty(index));
        let steps = shape.strides().map(i64::from);
        let per_word = WORD / bits;
        let even = (strides(f, index)).is_some_and(|s| {
            let dims = shape.dims();
            (0..dims.len()).all(|k| dims[k] == 1 || s[k] == steps[k])
        });

        even && shape.len().is_multiple_of(per_word)
            && self.start_is_aligned(index, per_word.ilog2())
    }

    /// Returns whether the first element of an index is a multiple of a power of two.
    fn start_is_aligned(&self, v: Val, log: u32) -> bool {
        let f = self.f;
        let args = f.args(v);
        match f.inst(v).op {
            Op::Iota => true,
            Op::Add | Op::Sub | Op::Or => args.iter().all(|&a| self.start_is_aligned(a, log)),
            _ => self.facts.get(v).trailing() >= log,
        }
    }

    fn can_pack(&mut self, v: Val) -> bool {
        if let Some(&known) = self.can.get(&v) {
            return known;
        }
        let f = self.f;
        let inst = f.inst(v);
        let bits = inst.ty.elem().bits();
        let args = f.args(v);
        let out = inst.ty.is_tile()
            && inst.ty.elem().is_int()
            && matches!(bits, 1 | 2 | 4)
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
}

/// Returns the kernel with packed arithmetic, or `None` if nothing can be packed.
pub fn pack(f: &Func) -> Option<Func> {
    let mut p = Packer {
        f,
        facts: Facts::new(f),
        can: FxHashMap::default(),
    };
    // Stores and sums that take words, and the tiles that they need as words.
    let mut roots = Vec::new();
    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        let args = f.args(v);
        match inst.op {
            Op::Store if f.ty(args[2]).is_tile() => {
                let bits = f.ty(args[2]).elem().bits();
                if bits < 8 && p.can_pack(args[2]) && p.is_dense(args[1], bits) {
                    roots.push((v, args[2]));
                }
            }
            Op::Reduce if inst.monoid() == Op::Add && inst.ty.is_scalar() => {
                let x = args[0];
                let from = f.inst(x);
                let wide = from.op == Op::Zext && inst.ty.elem().bits() >= 16;
                let inner = f.args(x).first().copied();
                if let Some(inner) = inner.filter(|_| wide)
                    && f.ty(inner).elem() == Scalar::BOOL
                    && f.count(f.ty(inner)).is_multiple_of(WORD)
                    && f.inst(inner).op != Op::Const
                    && p.can_pack(inner)
                {
                    roots.push((v, inner));
                }
            }
            _ => {}
        }
    });
    if roots.is_empty() {
        return None;
    }

    let mut need = vec![false; f.len()];
    let mut work: Vec<Val> = roots.iter().map(|r| r.1).collect();
    while let Some(v) = work.pop() {
        if !std::mem::replace(&mut need[v.idx()], true) && f.inst(v).op != Op::Load {
            work.extend(f.args(v).iter().filter(|a| f.ty(**a).is_tile()));
        }
    }
    let mut words: FxHashMap<Val, Val> = FxHashMap::default();

    Some(rebuild(f, &mut |c, v| {
        if let Some(&(_, x)) = roots.iter().find(|r| r.0 == v) {
            return Some(finish(c, v, x, &mut words));
        }
        if need[v.idx()] {
            let new = word(c, v, &mut words);
            words.insert(v, new);
        }
        None
    }))
}

/// Returns the type of the words that hold a tile.
fn word_ty(c: &mut Copier<'_>, ty: Ty) -> Ty {
    let count = c.src.count(ty) * ty.elem().bits() / WORD;

    c.b.tile(Scalar::I32, &[count])
}

/// Repeats the bits of an element over a word.
fn repeat(bits: u64, width: u32) -> u64 {
    (0..WORD / width).fold(0, |w, k| w | bits << (k * width))
}

fn get(c: &mut Copier<'_>, v: Val, words: &mut FxHashMap<Val, Val>) -> Val {
    let ty = c.src.ty(v);
    match c.src.bits(v) {
        Some(bits) => {
            let to = word_ty(c, ty);
            c.b.bits(to, repeat(bits, ty.elem().bits()))
        }
        None => words[&v],
    }
}

/// Returns the word index of a dense index of elements.
fn word_index(c: &mut Copier<'_>, index: Val, bits: u32, to: Ty) -> Val {
    // The new index starts at the first element divided by the elements of a word.
    let first = first(c, index);
    let ty = c.b.ty(first);
    let log = c.b.int(ty, i64::from((WORD / bits).ilog2()));
    let start = c.b.binary(Op::LShr, first, log);
    let to = to.with(ty.elem());
    let start = c.b.splat(start, to);
    let lane = c.b.iota(to);

    c.b.binary(Op::Add, start, lane)
}

/// Returns the first element of an affine index. Its scalars have copies already.
fn first(c: &mut Copier<'_>, v: Val) -> Val {
    let src = c.src;
    let inst = src.inst(v);
    let ty = Ty::scalar(inst.ty.elem());
    let args = src.args(v);
    match inst.op {
        Op::Const => c.b.bits(ty, inst.bits().expect("a constant")),
        Op::Iota => c.b.bits(ty, 0),
        Op::Splat => c.get(args[0]),
        Op::Broadcast | Op::Permute | Op::Reshape => first(c, args[0]),
        op => {
            let args: Vec<Val> = args.iter().map(|&a| first(c, a)).collect();
            c.b.elem(op, &args, inst.flags)
        }
    }
}

/// Computes a tile in words.
fn word(c: &mut Copier<'_>, v: Val, words: &mut FxHashMap<Val, Val>) -> Val {
    let src = c.src;
    let inst = *src.inst(v);
    let bits = inst.ty.elem().bits();
    let to = word_ty(c, inst.ty);
    let args = src.args(v);

    match inst.op {
        Op::Load => {
            let ptr = c.get(args[0]);
            let at = word_index(c, args[1], bits, to);
            c.b.load(to, ptr, at)
        }
        Op::Splat => {
            let x = c.get(args[0]);
            let x = c.b.cast(Op::Zext, x, Scalar::I32);
            let ones = c.b.int(Ty::I32, repeat(1, bits) as i64);
            let x = c.b.binary(Op::Mul, x, ones);
            c.b.splat(x, to)
        }
        op => {
            let [a, b] = [args[0], args[1]].map(|a| get(c, a, words));
            if !matches!(op, Op::Add | Op::Sub) {
                return c.b.binary(op, a, b);
            }
            // The top bit of each element is added without its carry.
            let top = repeat(1 << (bits - 1), bits);
            let high = c.b.bits(to, top);
            let low = c.b.bits(to, !top);
            let low_b = c.b.binary(Op::And, b, low);
            let differ = c.b.binary(Op::Xor, a, b);
            if op == Op::Add {
                let low_a = c.b.binary(Op::And, a, low);
                let sum = c.b.binary(Op::Add, low_a, low_b);
                let tops = c.b.binary(Op::And, differ, high);
                return c.b.binary(Op::Xor, sum, tops);
            }
            let guard = c.b.binary(Op::Or, a, high);
            let sum = c.b.binary(Op::Sub, guard, low_b);
            let ones = c.b.bits(to, u64::MAX);
            let same = c.b.binary(Op::Xor, differ, ones);
            let tops = c.b.binary(Op::And, same, high);
            c.b.binary(Op::Xor, sum, tops)
        }
    }
}

/// Writes words, or counts their ones.
fn finish(c: &mut Copier<'_>, v: Val, x: Val, words: &mut FxHashMap<Val, Val>) -> Val {
    let src = c.src;
    let inst: Inst = *src.inst(v);
    let args = src.args(v);
    let data = get(c, x, words);
    let to = c.b.ty(data);
    if inst.op.has(Class::WRITE) {
        let ptr = c.get(args[0]);
        let at = word_index(c, args[1], src.ty(x).elem().bits(), to);
        c.b.store(ptr, at, data);
        return Val::NONE;
    }
    let ones = c.b.unary(Op::Popcnt, data);
    let sum = c.b.reduce(Op::Add, ones, 1);

    c.b.resize(sum, false, inst.ty.elem())
}
