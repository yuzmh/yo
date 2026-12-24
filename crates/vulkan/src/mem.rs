//! Memory in SPIR-V.
//!
//! Buffers are arrays at an address. An address in a parameter is seen as an array
//! of each type that some access needs. Memory of the group is a variable of the
//! workgroup, that of a thread one of the function.
//!
//! An index has a sign, as a pointer may lead into the middle of a buffer. Drivers extend
//! it to 64 bits before they multiply it. No buffer has more than 2^32 bytes, so if an
//! index is known not to be negative, a word counts the bytes before the element, which is
//! cheaper. For a negative one that would lead 2^32 bytes too far.
//!
//! Several accesses of a block often have indices that only differ by constants. One of
//! them is the origin, and the others add the constant to its address. Hardware does both
//! sums for free, and drivers see which accesses are neighbors and join them.
//!
//! Masked accesses are conditions. Atomics that the device lacks repeat a
//! comparison and exchange until no other thread came in between. Elements of less than a
//! word do so with the word around them.

use rustc_hash::FxHashMap;
use yo_ana::Facts;
use yo_yl::{Access, Blk, Flags, Func, Inst, Op, ParamKind, Scalar, Space, Ty, Val};

use crate::{
    emit::{Emitter, WORKGROUP},
    num::{NO_UNSIGNED_WRAP, room},
    spv::{Capability, Class, Id, Spv},
};

// Decorations.
const ARRAY_STRIDE: u32 = 6;
const NON_WRITABLE: u32 = 24;
const NON_READABLE: u32 = 25;

// Properties of an access.
pub(crate) const ALIGNED: u32 = 2;
const NON_PRIVATE: u32 = 0x20;

/// The threads that see an atomic on a buffer.
const QUEUE_FAMILY: u32 = 5;

/// How an element lies in memory.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Cell {
    /// As in registers.
    Same,

    /// An integer of so many bits that only memory knows.
    Small(u32),

    /// The bits as a word. Atomics that the device lacks need this.
    Bits,
}

/// An element in memory.
#[derive(Clone, Copy)]
struct Place {
    ptr: Id,
    cell: Cell,
    space: Space,
}

/// The index of an element.
#[derive(Clone, Copy)]
struct Index {
    id: Id,
    bits: u32,

    /// The origin that the element is near to, by its number, and the elements between.
    near: Option<(u32, u32)>,

    /// Whether the bytes before the element fit into a word without a sign.
    is_short: bool,
}

/// The most bytes between an origin and an element, which all hardware can add for free.
const REACH: u32 = 2032;

/// The most operations of a sum that are split.
const STEPS: u32 = 32;

/// Where the accesses of a kernel are, in relation to each other.
#[derive(Default)]
pub(crate) struct Origins {
    /// For each access the number of its origin, and the elements between.
    near: FxHashMap<Val, (u32, u32)>,

    /// The address of each origin, once some access needed it.
    addrs: Vec<Option<Id>>,
}

/// An index as a sum of values with factors, and a constant.
#[derive(PartialEq, Eq, Default)]
struct Sum {
    terms: Vec<(Val, u32)>,
    constant: u32,
}

impl Sum {
    /// Splits an index of 32 bits. All arithmetic wraps.
    fn new(f: &Func, index: Val) -> Self {
        let mut out = Self::default();
        out.add(f, index, 1, &mut { STEPS });
        out.terms.retain(|t| t.1 != 0);
        out.terms.sort_unstable();

        out
    }

    fn add(&mut self, f: &Func, v: Val, by: u32, steps: &mut u32) {
        let left = *steps > 0;
        *steps = steps.saturating_sub(1);

        let inst = f.inst(v);
        let args = f.args(v);
        let factor = args.get(1).and_then(|&a| f.bits(a)).map(|c| c as u32);
        let is_sum = inst.op == Op::Add || inst.op == Op::Or && inst.flags.has(Flags::DISJOINT);

        match (inst.op, inst.bits(), factor) {
            (_, Some(bits), _) => {
                self.constant = (self.constant).wrapping_add(by.wrapping_mul(bits as u32));
            }

            (Op::Mul, _, Some(c)) if left => self.add(f, args[0], by.wrapping_mul(c), steps),
            (Op::Shl, _, Some(c)) if left && c < 32 => self.add(f, args[0], by << c, steps),

            _ if is_sum && left => {
                self.add(f, args[0], by, steps);
                self.add(f, args[1], by, steps);
            }

            _ => match self.terms.iter_mut().find(|t| t.0 == v) {
                Some(term) => term.1 = term.1.wrapping_add(by),
                None => self.terms.push((v, by)),
            },
        }
    }
}

impl Origins {
    /// Finds the origins of a kernel.
    pub(crate) fn new(f: &Func, facts: &Facts) -> Self {
        let mut out = Self::default();
        out.block(f, facts, Blk::ENTRY);

        out
    }

    /// Relates the accesses of a block. All of them happen if one does, so an origin is no
    /// more out of bounds than any other access.
    fn block(&mut self, f: &Func, facts: &Facts, b: Blk) {
        // The pointer, the size of an element, the sum and the access.
        let mut all: Vec<(Val, u32, Sum, Val)> = Vec::new();

        for &v in &f.block(b).insts {
            let inst = f.inst(v);
            let args = f.args(v);

            let data = match inst.op {
                Op::Load => f.ty(v),
                Op::Store => f.ty(args[2]),

                _ => {
                    inst.blocks().for_each(|b| self.block(f, facts, b));
                    continue;
                }
            };

            let index = f.ty(args[1]);
            let global = f.inst(args[0]).op == Op::Param;

            let is_word = index.is_scalar() && index.elem().bits() == 32;

            // The origin is one of these, so its index is not negative either.
            if global && is_word && facts.get(args[1]).smin >= 0 {
                let sum = Sum::new(f, args[1]);
                all.push((args[0], data.elem().bits().div_ceil(8), sum, v));
            }
        }

        // Indices that are certainly not negative have the order of their constants.
        all.sort_by(|a, b| {
            let key = |a: &(Val, u32, Sum, Val)| (a.0, a.1);
            let order = key(a).cmp(&key(b)).then_with(|| a.2.terms.cmp(&b.2.terms));

            order.then((a.2.constant as i32).cmp(&(b.2.constant as i32)))
        });

        let mut first: Option<&(Val, u32, Sum, Val)> = None;

        for item in &all {
            let (ptr, size, sum, v) = item;

            let ahead = first.and_then(|(p, s, origin, _)| {
                let same = (p, s, &origin.terms) == (ptr, size, &sum.terms);
                let ahead = sum.constant.wrapping_sub(origin.constant);

                (same && ahead <= REACH / size).then_some(ahead)
            });

            if ahead.is_none() {
                first = Some(item);
                self.addrs.push(None);
            }

            let origin = self.addrs.len() as u32 - 1;
            self.near.insert(*v, (origin, ahead.unwrap_or(0)));
        }
    }
}

impl Emitter<'_> {
    /// Returns how elements lie in memory.
    pub(crate) fn cell(&self, elem: Scalar, space: Space, atomic: bool) -> Cell {
        let caps = &self.target.caps;
        let bits = elem.bits();

        match space {
            Space::Private => Cell::Same,
            Space::Shared if atomic => Cell::Bits,
            Space::Shared if !caps.small_ints || elem == Scalar::BOOL => Cell::Same,
            _ if self.is_real(elem) || bits > 16 => Cell::Same,
            _ => Cell::Small(bits.next_power_of_two().max(8)),
        }
    }

    /// Returns the type of elements in memory.
    fn cell_ty(&mut self, elem: Scalar, cell: Cell) -> Id {
        match cell {
            Cell::Same => self.ty(elem),
            Cell::Small(bits) => self.uint(bits),
            Cell::Bits => self.uint(room(elem.bits())),
        }
    }

    /// Returns the type of the address of an array that a parameter leads to.
    pub(crate) fn array_ptr(&mut self, k: usize, elem: Scalar, cell: Cell) -> Id {
        let f = self.f;
        let ty = self.cell_ty(elem, cell);

        match (cell, elem) {
            (Cell::Small(8), _) => self.m.require(Capability::Storage8),
            (Cell::Small(_), _) | (_, Scalar::F16) => self.m.require(Capability::Storage16),
            _ => {}
        }

        let array = self.m.new_ty(Spv::TypeRuntimeArray, &[ty]);
        let stride = elem.bits() / 8;
        self.m.decorate(&[array, ARRAY_STRIDE, stride]);
        let out = self.record(&[array], 0);

        if let ParamKind::Ptr {
            access, noalias, ..
        } = f.params[k].kind
        {
            match access {
                // Drivers take this for a promise that nobody writes the memory, so
                // another pointer must not lead there.
                Access::Read if !noalias => {}
                Access::Read => self.m.decorate_member(&[out, 0, NON_WRITABLE]),
                Access::Write => self.m.decorate_member(&[out, 0, NON_READABLE]),
                Access::ReadWrite => {}
            }
        }

        self.m.pointer(Class::Physical, out)
    }

    /// Returns the place of an element.
    fn place(&mut self, ptr: Val, index: Index, elem: Scalar, atomic: bool) -> Place {
        let space = self.f.ty(ptr).elem().space().expect("verified");
        if space != Space::Global {
            return self.local_place(ptr, index.id, elem);
        }

        let cell = if atomic {
            Cell::Bits
        } else {
            self.cell(elem, space, false)
        };

        let zero = self.word(0);

        let (base, at) = if index.is_short {
            (self.moved(ptr, index, elem, cell), zero)
        } else {
            (self.base(ptr, elem, cell), index.id)
        };

        let ty = self.cell_ty(elem, cell);
        let ty = self.m.pointer(Class::Physical, ty);

        Place {
            ptr: self.m.op(Spv::AccessChain, ty, &[base, zero, at]),
            cell,
            space,
        }
    }

    /// Returns the address in a parameter as that of an array of some type.
    fn base(&mut self, ptr: Val, elem: Scalar, cell: Cell) -> Id {
        let key = (ptr.0, elem, cell);
        if let Some(&id) = self.bases.get(&key) {
            return id;
        }

        let ty = self.array_ptr(ptr.idx(), elem, cell);
        let id = self.params[ptr.idx()];
        let id = self.m.early(Spv::Bitcast, ty, &[id]);
        self.bases.insert(key, id);

        id
    }

    /// Returns the address of an element, as that of an array which starts there.
    fn moved(&mut self, ptr: Val, index: Index, elem: Scalar, cell: Cell) -> Id {
        let long = self.uint(64);
        let size = elem.bits() / 8;

        let addr = match index.near {
            Some((origin, ahead)) => {
                let known = self.origins.addrs[origin as usize];
                let start = known.unwrap_or_else(|| {
                    let (word, back) = (self.uint(32), self.word(ahead));
                    let first = if ahead == 0 {
                        index.id
                    } else {
                        self.m.op(Spv::ISub, word, &[index.id, back])
                    };

                    self.addr(ptr, first, size)
                });

                self.origins.addrs[origin as usize] = Some(start);
                let bytes = self.int(64, u64::from(ahead * size));

                if ahead == 0 {
                    start
                } else {
                    self.m.op(Spv::IAdd, long, &[start, bytes])
                }
            }

            None => self.addr(ptr, index.id, size),
        };

        let ty = self.array_ptr(ptr.idx(), elem, cell);

        self.m.op(Spv::Bitcast, ty, &[addr])
    }

    /// Returns the address of an element as a number.
    fn addr(&mut self, ptr: Val, index: Id, size: u32) -> Id {
        let (word, long) = (self.uint(32), self.uint(64));
        let size = self.word(size);

        let offset = self.m.op(Spv::IMul, word, &[index, size]);
        self.m.decorate(&[offset, NO_UNSIGNED_WRAP]);
        let offset = self.m.op(Spv::UConvert, long, &[offset]);
        let start = self.m.op(Spv::Bitcast, long, &[self.params[ptr.idx()]]);

        self.m.op(Spv::IAdd, long, &[start, offset])
    }

    fn local_place(&mut self, ptr: Val, index: Id, elem: Scalar) -> Place {
        let atomic = self.atomics.contains(&ptr);
        let (space, class) = self.local_space(ptr);
        let cell = self.cell(elem, space, atomic);
        let ty = self.cell_ty(elem, cell);
        let ty = self.m.pointer(class, ty);
        let array = self.allocs[&ptr];

        Place {
            ptr: self.m.op(Spv::AccessChain, ty, &[array, index]),
            cell,
            space,
        }
    }

    /// Returns where memory of the group or thread lives. A single thread has the
    /// memory of its group for itself.
    fn local_space(&self, ptr: Val) -> (Space, Class) {
        let shared = self.f.ty(ptr).elem().space() == Some(Space::Shared);
        if shared && self.f.threads > 1 {
            (Space::Shared, Class::Workgroup)
        } else {
            (Space::Private, Class::Function)
        }
    }

    pub(crate) fn alloc(&mut self, v: Val) {
        let inst = self.f.inst(v);
        let elem = Scalar::from_code(inst.sub);
        let atomic = self.atomics.contains(&v);
        let (space, class) = self.local_space(v);
        let cell = self.cell(elem, space, atomic);

        match cell {
            Cell::Small(8) => self.m.require(Capability::Int8),
            Cell::Small(_) => self.m.require(Capability::Int16),
            _ => {}
        }

        let one = self.cell_ty(elem, cell);
        let count = self.word(inst.imm().max(1));
        let array = self.m.ty(Spv::TypeArray, &[one, count]);

        let var = if class == Class::Workgroup {
            // A Boolean takes a word.
            let bits = match cell {
                Cell::Small(bits) => bits,
                Cell::Same if elem == Scalar::F16 => 16,
                Cell::Same | Cell::Bits => room(elem.bits()),
            };
            self.shared += u64::from(inst.imm().max(1)) * u64::from(bits / 8);

            self.m.variable(class, array)
        } else {
            self.m.local(array)
        };

        self.allocs.insert(v, var);
        self.set(v, [var]);
    }

    /// Appends what the memory model has to know about an access.
    fn access(&self, place: Place, elem: Scalar, words: &mut Vec<u32>) {
        let shared = place.space != Space::Private && self.ordered;
        let order = if shared { NON_PRIVATE } else { 0 };

        if place.space == Space::Global {
            words.extend([ALIGNED | order, elem.bits() / 8]);
        } else if shared {
            words.push(order);
        }
    }

    fn read(&mut self, place: Place, elem: Scalar) -> Id {
        let ty = self.cell_ty(elem, place.cell);
        let mut words = vec![place.ptr];
        self.access(place, elem, &mut words);
        let raw = self.m.op(Spv::Load, ty, &words);

        match place.cell {
            Cell::Same => raw,
            Cell::Bits => self.with_bits(elem, raw),

            Cell::Small(_) => {
                let word = self.uint(32);
                self.m.op(Spv::UConvert, word, &[raw])
            }
        }
    }

    fn write(&mut self, place: Place, elem: Scalar, x: Id) {
        let raw = match place.cell {
            Cell::Same => x,
            Cell::Bits => self.bits_of(elem, x),

            Cell::Small(bits) => {
                let small = self.uint(bits);
                self.m.op(Spv::UConvert, small, &[x])
            }
        };

        let mut words = vec![place.ptr, raw];
        self.access(place, elem, &mut words);

        self.m.plain(Spv::Store, &words);
    }

    /// Returns the index of a lane. A vector with one index lies side by side.
    fn index_of(&mut self, v: Val, ty: Ty, k: u32) -> Index {
        let index = self.f.args(v)[1];
        let from = self.f.ty(index);
        let side = from.lanes() != ty.lanes();
        let bits = from.elem().bits();

        let id = if from.lanes() == ty.lanes() || k == 0 {
            self.lane(index, k)
        } else {
            let first = self.lane(index, 0);
            let (ty, k) = (self.uint(bits), self.int(bits, u64::from(k)));

            self.m.op(Spv::IAdd, ty, &[first, k])
        };

        Index {
            id,
            bits,
            near: self.origins.near.get(&v).map(|&(origin, ahead)| {
                let more = if side { k } else { 0 };

                (origin, ahead + more)
            }),
            is_short: bits == 32 && self.target.short && self.facts.get(index).smin >= 0,
        }
    }

    pub(crate) fn load(&mut self, v: Val) {
        let f = self.f;
        let args = f.args(v);
        let ty = f.ty(v);
        let elem = ty.elem();

        let mut out = Vec::with_capacity(ty.lanes() as usize);
        for k in 0..ty.lanes() {
            let index = self.index_of(v, ty, k);
            let Some(&mask) = args.get(2) else {
                let place = self.place(args[0], index, elem, false);
                out.push(self.read(place, elem));
                continue;
            };

            let mask = self.lane(mask, k);
            let (none, one) = (self.constant(elem, 0), self.ty(elem));

            let before = self.block;
            let mut from = 0;
            let got = self.when(mask, |e| {
                let place = e.place(args[0], index, elem, false);
                let x = e.read(place, elem);
                from = e.block;
                vec![x]
            });

            out.push(self.m.op(Spv::Phi, one, &[none, before, got[0], from]));
        }

        self.set(v, out);
    }

    pub(crate) fn store(&mut self, v: Val) {
        let f = self.f;
        let args = f.args(v);
        let ty = f.ty(args[2]);
        let elem = ty.elem();

        for k in 0..ty.lanes() {
            let index = self.index_of(v, ty, k);
            let x = self.lane(args[2], k);
            let put = |e: &mut Self| {
                let place = e.place(args[0], index, elem, false);
                e.write(place, elem, x);
                Vec::new()
            };

            match args.get(3) {
                Some(&mask) => {
                    let mask = self.lane(mask, k);
                    self.when(mask, put);
                }

                None => {
                    put(self);
                }
            }
        }
    }

    pub(crate) fn atomic(&mut self, v: Val) {
        let f = self.f;
        let inst = f.inst(v);
        let args = f.args(v);
        let ty = f.ty(args[2]);

        if ty.elem().bits() > 32 {
            self.m.require(Capability::Int64Atomics);
        }

        let mut out = Vec::with_capacity(ty.lanes() as usize);
        for k in 0..ty.lanes() {
            let index = self.index_of(v, ty, k);
            let x = self.lane(args[2], k);
            let new = args.get(3).map(|&a| self.lane(a, k));
            out.push(self.replace(inst, args[0], index, ty.elem(), x, new));
        }

        self.set(v, out);
    }

    /// Replaces one element, and returns the old one. The operations are relaxed,
    /// as nothing else in a kernel depends on their order.
    fn replace(
        &mut self,
        inst: &Inst,
        ptr: Val,
        index: Index,
        elem: Scalar,
        x: Id,
        new: Option<Id>,
    ) -> Id {
        let global = self.f.ty(ptr).elem().space() == Some(Space::Global);
        if !global && self.local_space(ptr).0 == Space::Private {
            let place = self.local_place(ptr, index.id, elem);
            let old = self.read(place, elem);
            let next = self.replaced(inst, elem, old, x, new);
            self.write(place, elem, next);

            return old;
        }

        let scope = self.word(if global { QUEUE_FAMILY } else { WORKGROUP });
        let relaxed = self.word(0);
        if inst.op == Op::Atomic
            && inst.monoid() == Op::FAdd
            && elem == Scalar::F32
            && global
            && self.target.caps.atomic_f32
        {
            self.m.require_from(
                "SPV_EXT_shader_atomic_float_add",
                Capability::AtomicFloat32Add,
            );
            let place = self.place(ptr, index, elem, false);
            let ty = self.ty(elem);

            return self
                .m
                .op(Spv::AtomicFAddEXT, ty, &[place.ptr, scope, relaxed, x]);
        }

        if !matches!(elem.bits(), 32 | 64) {
            return self.replace_part(inst, ptr, index, elem, x, new, scope);
        }

        let ty = self.uint(elem.bits());
        let place = self.place(ptr, index, elem, true);
        let bits = self.bits_of(elem, x);

        if let Some(new) = new {
            let new = self.bits_of(elem, new);
            let words = [place.ptr, scope, relaxed, relaxed, new, bits];
            let old = self.m.op(Spv::AtomicCompareExchange, ty, &words);

            return self.with_bits(elem, old);
        }

        let native = match inst.monoid() {
            Op::Select => Spv::AtomicExchange,
            Op::Add => Spv::AtomicIAdd,
            Op::And => Spv::AtomicAnd,
            Op::Or => Spv::AtomicOr,
            Op::Xor => Spv::AtomicXor,
            Op::UMin => Spv::AtomicUMin,
            Op::UMax => Spv::AtomicUMax,
            Op::SMin => Spv::AtomicSMin,
            Op::SMax => Spv::AtomicSMax,

            _ => {
                return self.replace_loop(place.ptr, elem.bits(), scope, |e, word| {
                    let old = e.with_bits(elem, word);
                    let next = e.replaced(inst, elem, old, x, None);
                    (e.bits_of(elem, next), old)
                });
            }
        };

        let old = self.m.op(native, ty, &[place.ptr, scope, relaxed, bits]);

        self.with_bits(elem, old)
    }

    /// Returns what takes the place of an element.
    fn replaced(&mut self, inst: &Inst, elem: Scalar, old: Id, x: Id, new: Option<Id>) -> Id {
        let Some(new) = new else {
            let op = inst.monoid();

            // Single precision has more than twice the digits of the small types, so that
            // rounding its results again gives the right ones.
            return if op == Op::Select {
                x
            } else if elem.is_float() && !self.is_real(elem) {
                let args = [old, x].map(|v| self.single(elem, v));
                let out = self.elem(op, Flags::NONE, Scalar::F32, Scalar::F32, &args);

                self.half(elem, out)
            } else {
                self.elem(op, Flags::NONE, elem, elem, &[old, x])
            };
        };

        let (bool, ty) = (self.bool(), self.ty(elem));
        let [a, b] = [old, x].map(|v| {
            let bits = self.bits_of(elem, v);
            self.widen(elem.bits(), bits)
        });
        let same = self.m.op(Spv::IEqual, bool, &[a, b]);

        self.m.op(Spv::Select, ty, &[same, new, old])
    }

    /// Converts a small float that the device only moves to single precision.
    fn single(&mut self, elem: Scalar, x: Id) -> Id {
        if elem == Scalar::F16 {
            return self.elem(Op::FCast, Flags::NONE, elem, Scalar::F32, &[x]);
        }

        // The bits of bfloat16 are the upper half.
        let (word, sixteen) = (self.uint(32), self.word(16));
        let bits = self.m.op(Spv::ShiftLeftLogical, word, &[x, sixteen]);

        self.with_bits(Scalar::F32, bits)
    }

    /// Rounds a number of single precision to a small float, ties to even.
    fn half(&mut self, elem: Scalar, x: Id) -> Id {
        if elem == Scalar::F16 {
            return self.elem(Op::FCast, Flags::NONE, Scalar::F32, elem, &[x]);
        }

        let word = self.uint(32);
        let [one, sixteen, below, quiet] = [1, 16, 0x7FFF, 0x7FC0].map(|c| self.word(c));
        let bits = self.bits_of(Scalar::F32, x);

        // Adding just below one half rounds up. An odd result makes ties round to even.
        let odd = self.m.op(Spv::ShiftRightLogical, word, &[bits, sixteen]);
        let odd = self.m.op(Spv::BitwiseAnd, word, &[odd, one]);
        let sum = self.m.op(Spv::IAdd, word, &[bits, below]);
        let sum = self.m.op(Spv::IAdd, word, &[sum, odd]);
        let out = self.m.op(Spv::ShiftRightLogical, word, &[sum, sixteen]);

        // The sum could carry a NaN into the sign.
        let nan = self.elem(Op::FNe, Flags::NONE, Scalar::F32, Scalar::BOOL, &[x, x]);

        self.m.op(Spv::Select, word, &[nan, quiet, out])
    }

    /// Replaces an element that is a part of a word, or alone in one.
    #[allow(clippy::too_many_arguments, reason = "all describe one access")]
    fn replace_part(
        &mut self,
        inst: &Inst,
        ptr: Val,
        index: Index,
        elem: Scalar,
        x: Id,
        new: Option<Id>,
        scope: Id,
    ) -> Id {
        let word = self.uint(32);
        let bits = elem.bits();
        let global = self.f.ty(ptr).elem().space() == Some(Space::Global);

        let (place, shift) = if global {
            self.part(ptr, index, bits)
        } else {
            (self.local_place(ptr, index.id, elem).ptr, self.word(0))
        };

        self.replace_loop(place, 32, scope, |e, w| {
            let mask = e.word(elem.mask() as u32);
            let part = e.m.op(Spv::ShiftRightLogical, word, &[w, shift]);
            let part = e.m.op(Spv::BitwiseAnd, word, &[part, mask]);
            let old = e.with_bits(elem, part);
            let next = e.replaced(inst, elem, old, x, new);

            let next = e.bits_of(elem, next);
            let change = e.m.op(Spv::BitwiseXor, word, &[next, part]);
            let change = e.m.op(Spv::ShiftLeftLogical, word, &[change, shift]);
            (e.m.op(Spv::BitwiseXor, word, &[w, change]), old)
        })
    }

    /// Returns the address of the word around an element of a buffer, and the first bit of
    /// the element in it. The heap only gives out whole words.
    fn part(&mut self, ptr: Val, index: Index, bits: u32) -> (Id, Id) {
        let (word, long) = (self.uint(32), self.uint(64));

        let at = if index.bits == 64 {
            index.id
        } else {
            self.m.op(Spv::SConvert, long, &[index.id])
        };

        // The byte, and the place in it of elements that share one.
        let (byte, inner) = if bits < 8 {
            let per = 8 / bits;
            let log = self.word(per.ilog2());
            let byte = self.m.op(Spv::ShiftRightArithmetic, long, &[at, log]);

            let low = self.m.op(Spv::UConvert, word, &[at]);
            let mask = self.word(per - 1);
            let low = self.m.op(Spv::BitwiseAnd, word, &[low, mask]);
            let width = self.word(bits);

            (byte, self.m.op(Spv::IMul, word, &[low, width]))
        } else {
            let size = self.int(64, u64::from(bits / 8));

            (self.m.op(Spv::IMul, long, &[at, size]), self.word(0))
        };

        let start = self.m.op(Spv::Bitcast, long, &[self.params[ptr.idx()]]);
        let addr = self.m.op(Spv::IAdd, long, &[start, byte]);

        let mask = self.int(64, !3);
        let around = self.m.op(Spv::BitwiseAnd, long, &[addr, mask]);

        let low = self.m.op(Spv::UConvert, word, &[addr]);
        let (three, eight) = (self.word(3), self.word(8));
        let low = self.m.op(Spv::BitwiseAnd, word, &[low, three]);
        let shift = self.m.op(Spv::IMul, word, &[low, eight]);
        let shift = self.m.op(Spv::IAdd, word, &[shift, inner]);

        let array = self.array_ptr(ptr.idx(), Scalar::I32, Cell::Bits);
        let base = self.m.op(Spv::Bitcast, array, &[around]);
        let ty = self.m.pointer(Class::Physical, word);
        let zero = self.word(0);

        (self.m.op(Spv::AccessChain, ty, &[base, zero, zero]), shift)
    }

    /// Changes a word until no other thread did so in between. `f` returns the new
    /// word, and what this returns for the last one.
    fn replace_loop(
        &mut self,
        ptr: Id,
        bits: u32,
        scope: Id,
        f: impl FnOnce(&mut Self, Id) -> (Id, Id),
    ) -> Id {
        let ty = self.uint(bits);
        let bool = self.bool();
        let relaxed = self.word(0);
        let first = self.m.op(Spv::AtomicLoad, ty, &[ptr, scope, relaxed]);

        let before = self.block;
        let [header, inner, next, done] = [(); 4].map(|()| self.m.id());
        self.m.plain(Spv::Branch, &[header]);
        self.enter(header);

        let word = self.m.op(Spv::Phi, ty, &[first, before, 0, next]);
        let open = self.m.body.len() - 2;

        self.m.plain(Spv::LoopMerge, &[done, next, 0]);
        self.m.plain(Spv::Branch, &[inner]);

        self.enter(inner);
        let (new, out) = f(self, word);
        let words = [ptr, scope, relaxed, relaxed, new, word];
        let seen = self.m.op(Spv::AtomicCompareExchange, ty, &words);
        let failed = self.m.op(Spv::INotEqual, bool, &[seen, word]);

        self.close(&[open], &[seen]);
        self.m.plain(Spv::Branch, &[next]);

        self.enter(next);
        self.m
            .plain(Spv::BranchConditional, &[failed, header, done]);
        self.enter(done);

        out
    }
}
