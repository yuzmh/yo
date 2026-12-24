//! Functions, blocks and instructions.

use rustc_hash::FxHashMap;

use crate::{Class, Flags, Op, Scalar, Shape, Ty};

/// The name of a value, which is the index of the instruction that gives it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[repr(transparent)]
pub struct Val(pub u32);

impl Val {
    /// No value.
    pub const NONE: Self = Self(u32::MAX);

    /// Returns the index of the instruction.
    pub const fn idx(self) -> usize {
        self.0 as usize
    }
}

/// The index of a block.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Blk(pub u32);

impl Blk {
    /// The block that a kernel starts with.
    pub const ENTRY: Self = Self(0);

    /// Returns the index.
    pub const fn idx(self) -> usize {
        self.0 as usize
    }
}

/// Marks that the operands lie in the pool.
const EXT: u8 = 0x80;

/// One instruction in 20 bytes.
///
/// Up to three operands stand in the instruction, longer lists in the pool of the
/// function. Constants, blocks and other immediates take the place of operands.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Inst {
    /// The operation.
    pub op: Op,
    /// What it may assume.
    pub flags: Flags,
    /// The number of operands, and whether they are in the pool.
    len: u8,
    /// A small immediate: a dimension, an index, a monoid or an element type.
    pub sub: u8,
    /// The type of the result.
    pub ty: Ty,
    a: [u32; 3],
}

impl Inst {
    /// Returns an instruction with up to three operands.
    pub fn new(op: Op, ty: Ty, args: &[Val]) -> Self {
        let mut a = [0; 3];
        for (slot, v) in a.iter_mut().zip(args) {
            *slot = v.0;
        }
        assert!(args.len() <= 3, "longer lists go through `Func::inst`");

        Self {
            op,
            flags: Flags::NONE,
            len: args.len() as u8,
            sub: 0,
            ty,
            a,
        }
    }

    /// Returns a constant.
    pub fn constant(ty: Ty, bits: u64) -> Self {
        let mut out = Self::new(Op::Const, ty, &[]);
        out.a = [bits as u32, (bits >> 32) as u32, 0];

        out
    }

    /// Returns this instruction with other flags.
    pub fn with_flags(mut self, flags: Flags) -> Self {
        self.flags = flags;
        self
    }

    /// Returns this instruction with another small immediate.
    pub fn with_sub(mut self, sub: u8) -> Self {
        self.sub = sub;
        self
    }

    /// Returns this instruction with another immediate. It has at most two operands.
    pub fn with_imm(mut self, imm: u32) -> Self {
        assert!(self.len <= 2, "the third operand is in the way");
        self.a[2] = imm;
        self
    }

    /// Returns the immediate.
    pub fn imm(&self) -> u32 {
        self.a[2]
    }

    /// Returns the bits, if this is a constant.
    pub fn bits(&self) -> Option<u64> {
        (self.op == Op::Const).then(|| u64::from(self.a[0]) | u64::from(self.a[1]) << 32)
    }

    /// Returns the operation in the small immediate of a reduction or an atomic.
    pub fn monoid(&self) -> Op {
        Op::from_code(self.sub)
    }

    /// Returns the number of operands.
    pub fn arg_count(&self) -> usize {
        (self.len & !EXT) as usize
    }

    /// Returns whether the operands lie in the pool.
    pub fn is_ext(&self) -> bool {
        self.len & EXT != 0
    }

    /// Returns the body of a loop.
    pub fn body(&self) -> Blk {
        debug_assert!(matches!(self.op, Op::Loop | Op::Repeat));
        Blk(self.a[1])
    }

    /// Returns both blocks of a condition.
    pub fn arms(&self) -> [Blk; 2] {
        debug_assert!(self.op == Op::If);
        [Blk(self.a[1]), Blk(self.a[2])]
    }

    /// Returns the blocks that the instruction owns.
    pub fn blocks(&self) -> impl Iterator<Item = Blk> + use<> {
        let (n, at) = match self.op {
            Op::Loop | Op::Repeat => (1, [self.a[1], 0]),
            Op::If => (2, [self.a[1], self.a[2]]),
            _ => (0, [0, 0]),
        };

        at.into_iter().take(n).map(Blk)
    }
}

/// A list of instructions.
#[derive(Clone, Debug, Default)]
pub struct Block {
    /// The first parameter. The others follow it.
    first: u32,
    count: u32,
    /// The instructions in order. `yield` ends every block but the first.
    pub insts: Vec<Val>,
}

impl Block {
    /// Returns the parameters.
    pub fn params(&self) -> impl ExactSizeIterator<Item = Val> + DoubleEndedIterator + use<> {
        (self.first..self.first + self.count).map(Val)
    }
}

/// How a kernel uses the memory behind a pointer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Access {
    /// Only reads.
    Read,
    /// Only writes.
    Write,
    /// Reads and writes.
    ReadWrite,
}

/// The value of a parameter.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ParamKind {
    /// A pointer to global memory with the properties that the launch guarantees.
    Ptr {
        /// How the kernel uses the memory.
        access: Access,
        /// No other pointer leads to memory that this one leads to, unless both
        /// are only read.
        noalias: bool,
        /// The alignment in bytes.
        align: u32,
    },
    /// A number.
    Scalar {
        /// The least and the greatest value of an integer, if the launch checks it.
        range: Option<(i64, i64)>,
    },
}

/// A parameter of a kernel.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Param {
    /// The name.
    pub name: String,
    /// The type of the number, or of the elements.
    pub elem: Scalar,
    /// What the value is.
    pub kind: ParamKind,
}

impl Param {
    /// Returns a pointer that may alias and is aligned to its elements.
    pub fn ptr(name: &str, elem: Scalar, access: Access) -> Self {
        Self {
            name: name.into(),
            elem,
            kind: ParamKind::Ptr {
                access,
                noalias: false,
                align: (elem.bits() / 8).next_power_of_two(),
            },
        }
    }

    /// Returns a number.
    pub fn scalar(name: &str, elem: Scalar) -> Self {
        Self {
            name: name.into(),
            elem,
            kind: ParamKind::Scalar { range: None },
        }
    }

    /// Returns a number between two values, both possible.
    pub fn ranged(name: &str, elem: Scalar, min: i64, max: i64) -> Self {
        Self {
            name: name.into(),
            elem,
            kind: ParamKind::Scalar {
                range: Some((min, max)),
            },
        }
    }

    /// Returns whether this is a pointer.
    pub fn is_ptr(&self) -> bool {
        matches!(self.kind, ParamKind::Ptr { .. })
    }
}

/// One kernel.
#[derive(Clone, Debug)]
pub struct Func {
    /// The name.
    pub name: String,
    /// The parameters.
    pub params: Vec<Param>,
    /// The number of threads in a group. Only [`Op::LocalId`] tells them apart.
    pub threads: u32,
    /// The subgroup size that the code relies on, or 0.
    pub subgroup: u32,
    insts: Vec<Inst>,
    pool: Vec<u32>,
    blocks: Vec<Block>,
    shapes: Vec<Shape>,
    consts: FxHashMap<(Ty, u64), Val>,
}

impl Func {
    /// Returns a kernel with an empty block. Its parameters are the first values.
    pub fn new(name: &str, params: Vec<Param>) -> Self {
        let mut out = Self {
            name: name.into(),
            params: Vec::new(),
            threads: 1,
            subgroup: 0,
            insts: Vec::with_capacity(64),
            pool: Vec::new(),
            blocks: vec![Block::default()],
            shapes: vec![Shape::default()],
            consts: FxHashMap::default(),
        };
        for param in params {
            out.add_param(param);
        }

        out
    }

    /// Returns a kernel with the same signature and shapes, but no instructions.
    pub fn like(&self) -> Self {
        let mut out = Self::new(&self.name, self.params.clone());
        out.threads = self.threads;
        out.subgroup = self.subgroup;
        out.shapes.clone_from(&self.shapes);
        out.insts.reserve(self.insts.len());

        out
    }

    /// Adds a parameter. No other value may exist yet.
    pub fn add_param(&mut self, param: Param) -> Val {
        assert_eq!(self.insts.len(), self.params.len(), "parameters come first");
        let elem = if param.is_ptr() {
            Scalar::ptr(crate::Space::Global)
        } else {
            param.elem
        };
        let inst = Inst::new(Op::Param, Ty::scalar(elem), &[]).with_imm(self.params.len() as u32);
        self.params.push(param);

        self.detached(inst)
    }

    /// Returns the number of values.
    pub fn len(&self) -> usize {
        self.insts.len()
    }

    /// Returns whether there are no values.
    pub fn is_empty(&self) -> bool {
        self.insts.is_empty()
    }

    /// Returns an instruction.
    #[inline]
    pub fn inst(&self, v: Val) -> &Inst {
        &self.insts[v.idx()]
    }

    /// Returns an instruction to change it in place.
    #[inline]
    pub fn inst_mut(&mut self, v: Val) -> &mut Inst {
        &mut self.insts[v.idx()]
    }

    /// Returns the type of a value.
    #[inline]
    pub fn ty(&self, v: Val) -> Ty {
        self.insts[v.idx()].ty
    }

    /// Returns the bits of a constant.
    #[inline]
    pub fn bits(&self, v: Val) -> Option<u64> {
        self.insts[v.idx()].bits()
    }

    /// Returns the operands of a value.
    #[inline]
    pub fn args(&self, v: Val) -> &[Val] {
        self.inst_args(&self.insts[v.idx()])
    }

    /// Returns the operands of an instruction of this function.
    #[inline]
    pub fn inst_args<'a>(&'a self, inst: &'a Inst) -> &'a [Val] {
        let len = inst.arg_count();
        let raw = if inst.is_ext() {
            &self.pool[inst.a[0] as usize..][..len]
        } else {
            &inst.a[..len]
        };

        // SAFETY: `Val` is a transparent wrapper of `u32`.
        unsafe { std::slice::from_raw_parts(raw.as_ptr().cast(), len) }
    }

    /// Replaces an operand.
    pub fn set_arg(&mut self, v: Val, k: usize, new: Val) {
        let inst = &mut self.insts[v.idx()];
        assert!(k < inst.arg_count(), "no such operand");
        if inst.is_ext() {
            self.pool[inst.a[0] as usize + k] = new.0;
        } else {
            inst.a[k] = new.0;
        }
    }

    /// Returns an instruction with any number of operands.
    pub fn make(&mut self, op: Op, ty: Ty, args: &[Val]) -> Inst {
        if args.len() <= 3 && !matches!(op, Op::Loop | Op::Repeat) {
            return Inst::new(op, ty, args);
        }
        assert!(args.len() < EXT as usize, "too many operands");

        let mut out = Inst::new(op, ty, &[]);
        out.len = args.len() as u8 | EXT;
        out.a[0] = self.pool.len() as u32;
        self.pool.extend(args.iter().map(|v| v.0));

        out
    }

    /// Adds a value that belongs to no block.
    fn detached(&mut self, inst: Inst) -> Val {
        let v = Val(self.insts.len() as u32);
        self.insts.push(inst);

        v
    }

    /// Appends an instruction to a block.
    pub fn push(&mut self, block: Blk, inst: Inst) -> Val {
        let v = self.detached(inst);
        self.blocks[block.idx()].insts.push(v);

        v
    }

    /// Adds a value that belongs to no block yet. [`place`](Self::place) puts it
    /// into one, or [`undo`](Self::undo) removes it.
    pub fn draft(&mut self, inst: Inst) -> Val {
        self.detached(inst)
    }

    /// Appends a value from [`draft`](Self::draft) to a block.
    pub fn place(&mut self, block: Blk, v: Val) {
        self.blocks[block.idx()].insts.push(v);
    }

    /// Removes a value from [`draft`](Self::draft), if no other was added since.
    pub fn undo(&mut self, v: Val) {
        if v.idx() + 1 == self.insts.len() {
            self.insts.pop();
        }
    }

    /// Returns the constant with the given bits in every element.
    pub fn constant(&mut self, ty: Ty, bits: u64) -> Val {
        let bits = bits & ty.elem().mask();
        if let Some(&v) = self.consts.get(&(ty, bits)) {
            return v;
        }
        let v = self.detached(Inst::constant(ty, bits));
        self.consts.insert((ty, bits), v);

        v
    }

    /// Adds a block with parameters of the given types.
    pub fn add_block(&mut self, params: &[Ty]) -> Blk {
        let blk = Blk(self.blocks.len() as u32);
        let first = self.insts.len() as u32;
        for (k, &ty) in params.iter().enumerate() {
            let mut inst = Inst::new(Op::Arg, ty, &[]).with_sub(k as u8);
            inst.a[0] = blk.0;
            self.detached(inst);
        }
        self.blocks.push(Block {
            first,
            count: params.len() as u32,
            insts: Vec::new(),
        });

        blk
    }

    /// Appends a loop or condition that owns `blocks` and gives values of the
    /// types in `results`, which [`results`](Self::results) returns.
    pub fn push_flow(
        &mut self,
        at: Blk,
        op: Op,
        args: &[Val],
        blocks: &[Blk],
        results: &[Ty],
    ) -> Val {
        let mut inst = self.make(op, Ty::VOID, args);
        inst.sub = results.len() as u8;
        for (slot, b) in inst.a[1..].iter_mut().zip(blocks) {
            *slot = b.0;
        }
        let v = self.push(at, inst);
        for (k, &ty) in results.iter().enumerate() {
            let mut inst = Inst::new(Op::Result, ty, &[]).with_sub(k as u8);
            inst.a[0] = v.0;
            self.detached(inst);
        }

        v
    }

    /// Returns the results of a loop or condition.
    pub fn results(&self, v: Val) -> impl ExactSizeIterator<Item = Val> + use<> {
        let n = if self.inst(v).op.has(Class::FLOW) {
            u32::from(self.inst(v).sub)
        } else {
            0
        };

        (v.0 + 1..v.0 + 1 + n).map(Val)
    }

    /// Returns the instruction that gives a result.
    pub fn owner(&self, result: Val) -> Val {
        debug_assert!(self.inst(result).op == Op::Result);
        Val(self.inst(result).a[0])
    }

    /// Returns the block that a parameter belongs to.
    pub fn arg_block(&self, arg: Val) -> Blk {
        debug_assert!(self.inst(arg).op == Op::Arg);
        Blk(self.inst(arg).a[0])
    }

    /// Returns a block.
    pub fn block(&self, b: Blk) -> &Block {
        &self.blocks[b.idx()]
    }

    /// Returns the instructions of a block to change them.
    pub fn block_mut(&mut self, b: Blk) -> &mut Vec<Val> {
        &mut self.blocks[b.idx()].insts
    }

    /// Returns the number of blocks.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns the instruction that ends a block, if that is `yield`.
    pub fn terminator(&self, b: Blk) -> Option<Val> {
        let last = *self.blocks[b.idx()].insts.last()?;
        (self.inst(last).op == Op::Yield).then_some(last)
    }

    /// Returns the index of a shape, for [`Ty::tile`].
    pub fn add_shape(&mut self, shape: Shape) -> u16 {
        let at = self.shapes.iter().position(|s| *s == shape);

        at.unwrap_or_else(|| {
            self.shapes.push(shape);
            self.shapes.len() - 1
        }) as u16
    }

    /// Returns the shape of a tile. Other types have the empty shape.
    pub fn shape(&self, ty: Ty) -> &Shape {
        &self.shapes[ty.shape() as usize]
    }

    /// Returns the number of elements of a type.
    pub fn count(&self, ty: Ty) -> u32 {
        if ty.is_tile() {
            self.shape(ty).len()
        } else {
            ty.lanes()
        }
    }

    /// Calls `f` for every instruction in a block and the blocks inside, each
    /// before what it owns.
    pub fn walk(&self, b: Blk, f: &mut impl FnMut(Val)) {
        for &v in &self.block(b).insts {
            f(v);
            for inner in self.inst(v).blocks() {
                self.walk(inner, f);
            }
        }
    }

    /// Returns the bytes that the function occupies.
    pub fn bytes(&self) -> usize {
        size_of_val(&self.insts[..])
            + size_of_val(&self.pool[..])
            + self
                .blocks
                .iter()
                .map(|b| size_of::<Block>() + size_of_val(&b.insts[..]))
                .sum::<usize>()
    }
}
