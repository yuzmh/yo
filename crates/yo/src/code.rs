//! The kernels that expressions become.
//!
//! A [`Key`] says all that a kernel depends on: the operations as a list of [`Item`]s,
//! how the elements of each tensor lie along the tiles, and what happens with the values.
//! Extents, strides and first positions are arguments of the launch, which
//! [`Key::slots`] lists.
//!
//! Each group unravels its number into an index along each axis, and computes one tile.
//! A mask leaves out what lies outside of the result, for reads as well as writes, so no
//! group touches memory that a tensor does not have.

use yo_lang::emit;
use yo_yl::{Access, Builder, Flags, Func, Inst, Op, Param, ParamKind, Scalar, Ty, Val, word};

use crate::{Arg, DType, Fun};

/// A value of a kernel. Operands are the numbers of values before it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Item {
    /// An element of a leaf.
    Load(DType, u16),

    /// The position in a leaf without memory.
    Line(DType, u16),

    /// The next number among the arguments.
    Num(DType),

    /// A number that is part of the code.
    Const(DType, u64),

    Fun(Fun, DType, [u16; 3]),

    /// A conversion from the first type to the second.
    Cast(DType, DType, u16),

    /// A word of noise for a position of a type, and for both halves of the seed. Without
    /// the number of a word, it is an f32 with the normal distribution.
    Noise(Option<u8>, DType, [u16; 3]),

    /// The element of a leaf at a position that has a type.
    Take(DType, u16, DType, u16),
}

impl Item {
    /// Returns the type of the value.
    pub(crate) fn dtype(self) -> DType {
        match self {
            Self::Load(d, _) | Self::Line(d, _) | Self::Num(d) | Self::Const(d, _) => d,
            Self::Fun(fun, d, _) => fun.result(d),
            Self::Cast(_, d, _) | Self::Take(d, ..) => d,
            Self::Noise(None, ..) => DType::F32,
            Self::Noise(..) => DType::U32,
        }
    }

    /// Returns about how many instructions compute the value.
    pub(crate) fn cost(self) -> u32 {
        use Fun::*;

        match self {
            Self::Noise(None, ..) => 200,
            Self::Noise(..) => 60,
            Self::Fun(Pow, ..) => 45,
            Self::Fun(Exp | Exp2 | Log | Log2 | Sin | Cos | Tanh | FloorDiv | Mod, ..) => 20,
            Self::Fun(Div | Sqrt, ..) => 8,
            _ => 1,
        }
    }
}

/// What a kernel does with the elements.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Job {
    /// Writes them.
    Map,

    /// Combines them along some axes. Divides the result by a number, if the last member
    /// says so.
    Fold(Fun, DType, bool),

    /// Combines each with those before it along one axis.
    Scan(Fun, DType),
}

/// The distance of neighbors along an axis of a tile, as far as the code knows it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Step {
    Zero,
    One,
    Any,
}

/// An axis that is cut into tiles.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Tile {
    pub(crate) axis: u8,
    pub(crate) len: u32,

    /// Whether the last tile is partly outside.
    pub(crate) partial: bool,
}

/// What the code of a kernel depends on.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub(crate) items: Vec<Item>,

    /// For each leaf, then for the result: the steps along the tiles, and whether the
    /// first element has a position other than 0.
    pub(crate) leaves: Vec<([Step; 2], bool)>,

    /// The type of elements in memory of each leaf, which is void for positions.
    pub(crate) elems: Vec<Scalar>,

    /// The leaf whose memory takes the result.
    pub(crate) own: Option<u16>,

    pub(crate) axes: u8,

    /// The set of axes that are combined.
    pub(crate) folded: u32,

    /// One or two tiles, the outer one first.
    pub(crate) tiles: Vec<Tile>,

    /// Indices need 64 bits.
    pub(crate) wide: bool,

    /// Several groups share each result.
    pub(crate) parts: bool,

    pub(crate) job: Job,
}

/// A number that a launch gives to the kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Slot {
    /// The number of tiles or indices along an axis.
    Cells(usize),

    /// The extent of an axis.
    Extent(usize),

    /// The position of the first element of a leaf.
    Offset(usize),

    /// The step of a leaf along an axis.
    Step(usize, usize),

    /// The product of the cells of all axes that are combined.
    Steps,

    /// How many of them each part has.
    Each,

    /// The number of results.
    Total,

    /// The number of elements in the memory of a leaf.
    Size(usize),
}

impl Key {
    /// Returns the tile of an axis.
    fn tile(&self, axis: usize) -> Option<usize> {
        self.tiles.iter().position(|t| t.axis as usize == axis)
    }

    pub(crate) fn is_folded(&self, axis: usize) -> bool {
        self.folded >> axis & 1 == 1
    }

    /// Returns the axes that are combined, or the others, from the innermost one on.
    pub(crate) fn axes(&self, folded: bool) -> Vec<usize> {
        let all = (0..self.axes as usize).rev();

        all.filter(|&axis| self.is_folded(axis) == folded).collect()
    }

    /// Returns what is known about the step of a leaf along an axis.
    fn step(&self, leaf: usize, axis: usize) -> Step {
        let is_result = leaf == self.elems.len();
        let is_gone = matches!(self.job, Job::Fold(..)) && self.is_folded(axis);

        match self.tile(axis) {
            Some(k) => self.leaves[leaf].0[k],
            None if is_result && is_gone => Step::Zero,
            None => Step::Any,
        }
    }

    /// Calls `f` for each number that the kernel takes, in the order of its parameters.
    pub(crate) fn slots(&self, mut f: impl FnMut(Slot)) {
        let axes = self.axes as usize;

        for axis in 0..axes {
            if axes > 1 || self.parts {
                f(Slot::Cells(axis));
            }
            if self.tile(axis).is_some_and(|k| self.tiles[k].partial) {
                f(Slot::Extent(axis));
            }
        }

        // The result lies where a leaf does that gives it its memory.
        let count = self.elems.len() + usize::from(self.own.is_none());

        for (k, (_, has_offset)) in self.leaves[..count].iter().enumerate() {
            if *has_offset {
                f(Slot::Offset(k));
            }
            for axis in 0..axes {
                if self.step(k, axis) == Step::Any {
                    f(Slot::Step(k, axis));
                }
            }
        }

        for item in &self.items {
            if let Item::Take(_, leaf, ..) = item {
                f(Slot::Size(*leaf as usize));
            }
        }

        if self.job != Job::Map {
            f(Slot::Steps);
        }
        if self.parts {
            f(Slot::Each);
            f(Slot::Total);
        }
    }
}

/// Which tiles a value differs along.
type On = [bool; 2];

/// Writes a kernel.
struct Gen<'k> {
    key: &'k Key,
    b: Builder,

    /// The type of indices.
    int: DType,

    /// The memory of each leaf, then of the result.
    ptrs: Vec<Val>,
    carry: Val,
    nums: Vec<Val>,
    slots: Vec<(Slot, Val)>,

    /// The index of the group along each axis, times the extent of the tile if it has
    /// one.
    index: Vec<Val>,
}

impl<'k> Gen<'k> {
    fn new(key: &'k Key) -> Self {
        let mut b = Builder::new("tensor");
        let int = if key.wide { DType::I64 } else { DType::I32 };

        let mut ptrs = Vec::new();
        for (k, &elem) in key.elems.iter().enumerate() {
            let access = if key.own == Some(k as u16) {
                Access::ReadWrite
            } else {
                Access::Read
            };

            ptrs.push(if elem == Scalar::VOID {
                Val::NONE
            } else {
                b.param(pointer(&format!("x{k}"), elem, access))
            });
        }

        let elem = key.result().elem;
        ptrs.push(match key.own {
            Some(k) => ptrs[k as usize],
            None => b.param(pointer("y", elem, Access::Write)),
        });
        let carry = if key.parts && matches!(key.job, Job::Scan(..)) {
            b.param(pointer("carry", elem, Access::Read))
        } else {
            Val::NONE
        };

        let mut nums = Vec::new();
        let mut num = |b: &mut Builder, dtype: DType| {
            let name = format!("n{}", nums.len());
            nums.push(b.param(Param::scalar(&name, dtype.elem)));
        };
        for item in &key.items {
            if let Item::Num(dtype) = item {
                num(&mut b, *dtype);
            }
        }
        if let Job::Fold(_, dtype, true) = key.job {
            num(&mut b, dtype);
        }

        let mut slots = Vec::new();
        let most = greatest(key.wide);
        key.slots(|slot| {
            let name = format!("{slot:?}").to_lowercase();
            let name = name.replace(['(', ')', ','], "").replace(' ', "_");

            // Only the lines of positions may go down.
            let param = match slot {
                Slot::Offset(_) | Slot::Step(..) => Param::scalar(&name, int.elem),
                _ => Param::ranged(&name, int.elem, 1, most),
            };
            slots.push((slot, b.param(param)));
        });

        Self {
            key,
            b,
            int,
            ptrs,
            carry,
            nums,
            slots,
            index: vec![Val::NONE; key.axes as usize],
        }
    }

    fn slot(&self, slot: Slot) -> Val {
        let known = self.slots.iter().find(|(s, _)| *s == slot);

        known.expect("the key lists every slot").1
    }

    // Numbers.

    fn constant(&mut self, v: i64) -> Val {
        self.b.int(Ty::scalar(self.int.elem), v)
    }

    fn add(&mut self, a: Val, b: Val) -> Val {
        self.b.elem(Op::Add, &[a, b], Flags::NSW)
    }

    fn mul(&mut self, a: Val, b: Val) -> Val {
        self.b.elem(Op::Mul, &[a, b], Flags::NSW)
    }

    // Tiles.

    /// Returns the type of a tile that differs along some tiles. A `squeezed` one has no
    /// axis for the others, and is right for what is left of a combination.
    fn tile(&mut self, elem: Scalar, on: On, squeezed: bool) -> Ty {
        let tiles = &self.key.tiles;

        let dims: Vec<u32> = match (tiles.len(), on) {
            (_, [false, false]) => return Ty::scalar(elem),
            (1, _) => vec![tiles[0].len],
            (_, [true, true]) => vec![tiles[0].len, tiles[1].len],
            (_, [true, false]) if squeezed => vec![tiles[0].len],
            (_, [true, false]) => vec![tiles[0].len, 1],
            (_, [false, true]) => vec![tiles[1].len],
        };

        self.b.tile(elem, &dims)
    }

    /// Returns the number of each element of a tile along one of its axes.
    fn lane(&mut self, k: usize, ty: Ty) -> Val {
        let elem = self.int.elem;
        let len = self.key.tiles[k].len;
        let is_outer = k == 0 && self.b.func().shape(ty).dims().len() == 2;

        let v = numbers(&mut self.b, elem, len, is_outer);

        self.b.broadcast(v, ty)
    }

    /// Returns the position of the elements of a tile in the result, without `rest`.
    fn place(&mut self, rest: Option<Val>, squeezed: bool) -> (Val, On) {
        let leaf = self.key.own.map_or(self.key.elems.len(), usize::from);

        self.position(leaf, rest, squeezed)
    }

    /// Returns the position of the elements of a tile in a leaf, without `rest`.
    fn position(&mut self, leaf: usize, rest: Option<Val>, squeezed: bool) -> (Val, On) {
        let key = self.key;
        let (steps, has_offset) = key.leaves[leaf];
        let mut first = rest;

        if has_offset {
            let offset = self.slot(Slot::Offset(leaf));
            first = Some(self.sum(first, offset));
        }

        for axis in 0..key.axes as usize {
            let at = self.index[axis];

            let part = match key.step(leaf, axis) {
                Step::Zero => continue,
                Step::One => at,
                Step::Any => {
                    let step = self.slot(Slot::Step(leaf, axis));
                    self.mul(at, step)
                }
            };
            first = Some(self.sum(first, part));
        }

        let first = first.unwrap_or_else(|| self.constant(0));
        let on = steps.map(|step| step != Step::Zero);
        let ty = self.tile(self.int.elem, on, squeezed);
        let mut out = self.b.splat(first, ty);

        for (k, tile) in key.tiles.iter().enumerate() {
            if !on[k] {
                continue;
            }

            let mut lane = self.lane(k, ty);
            if steps[k] == Step::Any {
                let step = self.slot(Slot::Step(leaf, tile.axis as usize));
                let step = self.b.splat(step, ty);
                lane = self.mul(lane, step);
            }
            out = self.add(out, lane);
        }

        (out, on)
    }

    fn sum(&mut self, a: Option<Val>, b: Val) -> Val {
        match a {
            Some(a) => self.add(a, b),
            None => b,
        }
    }

    /// Returns which elements of a tile exist, unless all do. Only the tiles in `on`
    /// count.
    fn mask(&mut self, on: On, squeezed: bool) -> Option<Val> {
        let key = self.key;
        let ty = self.tile(self.int.elem, on, squeezed);
        let mut out = None;

        for (k, tile) in key.tiles.iter().enumerate() {
            if !on[k] || !tile.partial {
                continue;
            }

            let axis = tile.axis as usize;
            let first = self.b.splat(self.index[axis], ty);
            let lane = self.lane(k, ty);
            let at = self.add(first, lane);
            let extent = self.slot(Slot::Extent(axis));
            let extent = self.b.splat(extent, ty);
            let inside = self.b.binary(Op::Slt, at, extent);

            out = Some(match out {
                Some(old) => self.b.binary(Op::And, old, inside),
                None => inside,
            });
        }

        out
    }

    fn read(&mut self, ptr: Val, dtype: DType, at: Val, mask: Option<Val>) -> Val {
        let ty = self.b.ty(at).with(dtype.elem);

        match mask {
            Some(mask) => self.b.load_mask(ty, ptr, at, mask),
            None => self.b.load(ty, ptr, at),
        }
    }

    fn write(&mut self, at: Val, v: Val, mask: Option<Val>) {
        let ptr = self.ptrs[self.key.elems.len()];

        match mask {
            Some(mask) => self.b.store_mask(ptr, at, v, mask),
            None => self.b.store(ptr, at, v),
        }
    }

    /// Finds the index of the group along each axis of the result, and returns the number of
    /// its part. The two innermost of these have a dimension of the grid each, and all others
    /// share the last one.
    fn locate(&mut self) -> Val {
        let axes = self.key.axes(false);
        let mut ids = [0, 1, 2].map(|k| {
            let id = self.b.group_id(k);
            self.b.resize(id, false, self.int.elem)
        });

        let (near, rest) = axes.split_at(axes.len().min(2));
        for (&axis, id) in near.iter().zip(ids) {
            self.unravel(id, &[axis], false);
        }

        if !rest.is_empty() {
            ids[2] = self.unravel(ids[2], rest, self.key.parts);
        }

        ids[near.len()]
    }

    /// Splits a number into the index along each of some axes, the innermost first. The
    /// last axis takes what is left. Returns that if there is another after it.
    fn unravel(&mut self, mut at: Val, axes: &[usize], more: bool) -> Val {
        for (k, &axis) in axes.iter().enumerate() {
            let is_last = k + 1 == axes.len() && !more;

            let cell = if is_last {
                at
            } else {
                let cells = self.slot(Slot::Cells(axis));
                let cell = self.b.binary(Op::URem, at, cells);
                at = self.b.binary(Op::UDiv, at, cells);
                cell
            };

            self.index[axis] = match self.key.tile(axis) {
                Some(k) => {
                    let len = self.constant(i64::from(self.key.tiles[k].len));
                    self.mul(cell, len)
                }
                None => cell,
            };
        }

        at
    }

    // Values.

    /// Computes the items for the current indices, and returns the last one.
    fn values(&mut self) -> (Val, On) {
        let key = self.key;
        let mut vals: Vec<(Val, On)> = Vec::with_capacity(key.items.len());
        let mut nums = self.nums.clone().into_iter();

        for item in &key.items {
            let new = match *item {
                Item::Load(dtype, leaf) => {
                    let (at, on) = self.position(leaf as usize, None, false);
                    let mask = self.mask(on, false);
                    let ptr = self.ptrs[leaf as usize];

                    (self.read(ptr, dtype, at, mask), on)
                }

                Item::Line(dtype, leaf) => {
                    let (at, on) = self.position(leaf as usize, None, false);

                    (emit::cast(&mut self.b, at, self.int, dtype), on)
                }

                Item::Num(_) => (nums.next().expect("one for each"), [false; 2]),
                Item::Const(dtype, bits) => (self.b.bits(Ty::scalar(dtype.elem), bits), [false; 2]),

                Item::Cast(from, to, x) => {
                    let (v, on) = vals[x as usize];

                    (emit::cast(&mut self.b, v, from, to), on)
                }

                Item::Fun(fun, dtype, ids) => {
                    let ids = &ids[..fun.arity()];
                    let (args, on) = self.fit(&vals, ids);

                    (fun.emit(&mut self.b, dtype, &args), on)
                }

                Item::Noise(word, dtype, ids) => {
                    let (args, on) = self.fit(&vals, &ids);

                    (self.noise(word, dtype, &args), on)
                }

                Item::Take(dtype, leaf, from, at) => {
                    let (at, on) = vals[at as usize];
                    let at = emit::cast(&mut self.b, at, from, self.int);
                    let size = self.slot(Slot::Size(leaf as usize));
                    let size = self.b.splat(size, self.b.ty(at));
                    // Negative positions are large without a sign.
                    let inside = self.b.binary(Op::Ult, at, size);
                    let ptr = self.ptrs[leaf as usize];

                    (self.read(ptr, dtype, at, Some(inside)), on)
                }
            };
            vals.push(new);
        }

        *vals.last().expect("a graph has an item")
    }

    /// Repeats operands so that they have one shape.
    fn fit(&mut self, vals: &[(Val, On)], ids: &[u16]) -> (Vec<Val>, On) {
        let args = || ids.iter().map(|&id| vals[id as usize]);
        let on = args().fold([false; 2], |on, (_, o)| [on[0] | o[0], on[1] | o[1]]);
        let ty = self.tile(Scalar::BOOL, on, false);

        (args().map(|(v, _)| self.b.broadcast(v, ty)).collect(), on)
    }

    fn noise(&mut self, number: Option<u8>, dtype: DType, args: &[Val]) -> Val {
        let &[at, low, high] = args else {
            unreachable!("a position and two numbers")
        };

        let zero = self.b.bits(self.b.ty(low), 0);
        let mut upper = zero;
        if dtype.bits() == 64 {
            let by = self.b.bits(self.b.ty(at), 32);
            let rest = self.b.binary(Op::LShr, at, by);
            upper = self.b.resize(rest, false, Scalar::I32);
        }
        let at = self.b.resize(at, false, Scalar::I32);

        // All threads can compute theirs, as the words follow from the arguments alone.
        let words = word::philox(&mut self.b, [at, upper, zero, zero], [low, high]);

        match number {
            Some(k) => words[usize::from(k)],
            None => word::normal(&mut self.b, [words[0], words[1]])[0],
        }
    }

    // Kernels.

    fn kernel(mut self) -> Func {
        let key = self.key;
        let part = self.locate();

        match key.job {
            Job::Map => {
                let (v, on) = self.values();
                let (at, all) = self.place(None, false);
                debug_assert!(
                    all[0] | !on[0] && all[1] | !on[1],
                    "the result has every axis"
                );

                let v = self.b.broadcast(v, self.b.ty(at));
                let mask = self.mask(all, false);
                self.write(at, v, mask);
            }

            Job::Fold(fun, dtype, mean) => {
                let op = fun.op(dtype).expect("combinations are single operations");
                self.fold(op, dtype, mean, part, &key.axes(true));
            }
            Job::Scan(fun, dtype) => {
                let op = fun.op(dtype).expect("combinations are single operations");
                self.scan(op, dtype, part, &key.axes(true));
            }
        }

        self.b.finish()
    }

    /// Returns the first step of a part and the end of its steps.
    fn steps(&mut self, part: Val) -> [Val; 3] {
        let one = self.constant(1);
        let steps = self.slot(Slot::Steps);
        if !self.key.parts {
            return [self.constant(0), steps, one];
        }

        let each = self.slot(Slot::Each);
        let from = self.mul(part, each);
        let to = self.add(from, each);
        let to = self.b.binary(Op::SMin, to, steps);

        [from, to, one]
    }

    /// Returns the tile along an axis that is combined, if there is one.
    fn folded_tile(&self) -> Option<usize> {
        let axis = |t: &Tile| self.key.is_folded(t.axis as usize);

        self.key.tiles.iter().position(axis)
    }

    fn fold(&mut self, op: Op, dtype: DType, mean: bool, part: Val, axes: &[usize]) {
        let row = self.folded_tile();
        let mut kept = [true; 2];
        if let Some(k) = row {
            kept[k] = false;
        }
        kept[1] &= self.key.tiles.len() == 2;

        let ty = self.tile(dtype.elem, kept, true);
        let start = self.b.bits(ty, op.identity(dtype.elem));

        let bounds = self.steps(part);
        let (open, step, carried) = self.b.open(bounds, &[start]);
        self.unravel(step, axes, false);

        let (v, _) = self.values();
        let on = [true, self.key.tiles.len() == 2];
        let whole = self.tile(dtype.elem, on, false);
        let mut v = self.b.broadcast(v, whole);

        if let Some(k) = row {
            // What lies outside must not count.
            let inner = [k == 0, k == 1];
            if let Some(mask) = self.mask(inner, false) {
                let mask = self.b.broadcast(mask, whole);
                let none = self.b.bits(whole, op.identity(dtype.elem));
                v = self.b.select(mask, v, none);
            }

            v = self.b.reduce(op, v, 1 << k);
        }

        let next = self.b.binary(op, carried[0], v);
        let mut out = self.b.close(open, &[next])[0];

        if mean {
            let n = *self.nums.last().expect("the divisor is the last number");
            let n = self.b.splat(n, ty);
            out = self.b.binary(Op::FDiv, out, n);
        }

        let rest = self.key.parts.then(|| {
            let total = self.slot(Slot::Total);
            self.mul(part, total)
        });
        let (at, on) = self.place(rest, true);
        let mask = self.mask(on, true);

        debug_assert!(on == kept, "results differ along what is kept");
        self.write(at, out, mask);
    }

    fn scan(&mut self, op: Op, dtype: DType, part: Val, axes: &[usize]) {
        let row = self.folded_tile();
        let on = [true, false];
        let whole = self.tile(dtype.elem, on, false);
        let ty = if row.is_some() {
            Ty::scalar(dtype.elem)
        } else {
            whole
        };

        let start = self.before(op, dtype, part, ty, axes);
        let bounds = self.steps(part);
        let (open, step, carried) = self.b.open(bounds, &[start]);
        self.unravel(step, axes, false);

        let (v, _) = self.values();
        let mut v = self.b.broadcast(v, whole);
        let mask = self.mask(on, false);
        let next;

        if row.is_some() {
            if let Some(mask) = mask {
                let none = self.b.bits(whole, op.identity(dtype.elem));
                v = self.b.select(mask, v, none);
            }

            let scan = Inst::new(Op::Scan, whole, &[v]).with_sub(op as u8);
            let sums = self.b.push(scan);
            let sum = self.b.reduce(op, v, 1);
            next = self.b.binary(op, carried[0], sum);
            let before = self.b.splat(carried[0], whole);
            v = self.b.binary(op, before, sums);
        } else {
            next = self.b.binary(op, carried[0], v);
            v = next;
        }

        let (at, _) = self.place(None, false);
        self.write(at, v, mask);
        self.b.close(open, &[next]);
    }

    /// Returns what a scan has before its first step.
    fn before(&mut self, op: Op, dtype: DType, part: Val, ty: Ty, folded: &[usize]) -> Val {
        let none = self.b.bits(ty, op.identity(dtype.elem));
        if !self.key.parts {
            return none;
        }

        // The results of the parts have the kept axes in row-major order.
        let total = self.slot(Slot::Total);
        let one = self.constant(1);
        let zero = self.constant(0);
        let last = self.b.binary(Op::Sub, part, one);
        let last = self.b.binary(Op::SMax, last, zero);
        let mut first = self.mul(last, total);

        let mut stride = one;
        let mut has_tile = false;
        for axis in (0..self.key.axes as usize).rev() {
            if folded.contains(&axis) {
                continue;
            }

            let index = self.index[axis];
            let at = self.mul(index, stride);
            first = self.add(first, at);
            has_tile |= self.key.tile(axis).is_some();

            // Only the innermost axis can be a tile, so all others count indices.
            let extent = match self.key.tile(axis) {
                Some(k) if self.key.tiles[k].partial => self.slot(Slot::Extent(axis)),
                Some(k) => {
                    let cells = self.slot(Slot::Cells(axis));
                    let len = self.constant(i64::from(self.key.tiles[k].len));
                    self.mul(cells, len)
                }
                None => self.slot(Slot::Cells(axis)),
            };
            stride = self.mul(stride, extent);
        }

        let mut at = self.b.splat(first, ty);
        let mut mask = None;
        if has_tile {
            let lane = self.lane(0, ty);
            at = self.add(at, lane);
            mask = self.mask([true, false], false);
        }

        let known = self.read(self.carry, dtype, at, mask);
        let is_first = self.b.binary(Op::Eq, part, zero);
        let is_first = self.b.splat(is_first, ty);

        self.b.select(is_first, none, known)
    }
}

impl Key {
    /// Writes the kernel.
    pub(crate) fn kernel(&self) -> Func {
        Gen::new(self).kernel()
    }

    /// Returns the type of the results.
    fn result(&self) -> DType {
        match self.job {
            Job::Map => self.items.last().expect("a graph has an item").dtype(),
            Job::Fold(_, dtype, _) | Job::Scan(_, dtype) => dtype,
        }
    }
}

/// Returns the parameter for memory. The caller makes sure that no memory overlaps that
/// one of them writes.
pub(crate) fn pointer(name: &str, elem: Scalar, access: Access) -> Param {
    let mut out = Param::ptr(name, elem, access);
    let bits = elem.bits();
    let align = if bits < 8 { 4 } else { bits / 8 };

    out.kind = ParamKind::Ptr {
        access,
        noalias: true,
        align,
    };

    out
}

/// Returns a tile with the numbers of its elements, as a row or as a column.
pub(crate) fn numbers(b: &mut Builder, int: Scalar, len: u32, is_column: bool) -> Val {
    let row = b.tile(int, &[len]);
    let v = b.iota(row);
    if !is_column {
        return v;
    }

    let column = b.tile(int, &[len, 1]);

    b.push(Inst::new(Op::Reshape, column, &[v]))
}

/// Returns the greatest index of a kernel, whose indices are `wide` if they need 64 bits.
pub(crate) fn greatest(wide: bool) -> i64 {
    if wide { i64::MAX } else { i64::from(i32::MAX) }
}

/// Returns the bits of an index that a kernel takes.
pub(crate) fn index(v: isize, wide: bool) -> Arg<'static> {
    Arg::Bits(if wide { v as u64 } else { u64::from(v as u32) })
}
