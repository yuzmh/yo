//! Functions, blocks and instructions.
//!
//! A [`Func`] owns all instructions in one array, and names them by their index.
//! Blocks list the instructions that run, in order. Constants, parameters and the
//! results of loops and conditions are in the array, but in no block.

use std::slice;

use rustc_hash::FxHashMap;

use crate::{Class, Flags, Op, Scalar, Shape, Space, Ty};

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

/// The bit of [`Inst::len`] that says that the operands lie in the pool.
const EXT: u8 = 0x80;

/// One instruction in 20 bytes.
///
/// Up to three operands stand in the instruction, longer lists in the pool of the
/// function. Constants, blocks and other immediates take the place of operands.
/// `benches/layout.rs` compares this with other layouts.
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

    /// Operands from the first word on. What they leave free holds, by operation:
    ///
    /// - pooled operands: their place in the pool in word 0,
    /// - `const`: the bits in words 0 and 1,
    /// - `arg` and `result`: the block or instruction they belong to in word 0,
    /// - loops and conditions: their blocks from word 1 on,
    /// - others: an immediate in word 2.
    words: [u32; 3],
}

impl Inst {
    /// Returns an instruction with up to three operands.
    pub fn new(op: Op, ty: Ty, args: &[Val]) -> Self {
        assert!(args.len() <= 3, "longer lists go through `Func::make`");

        let mut words = [0; 3];

        for (word, v) in words.iter_mut().zip(args) {
            *word = v.0;
        }

        Self {
            op,
            flags: Flags::NONE,
            len: args.len() as u8,
            sub: 0,
            ty,
            words,
        }
    }

    /// Returns a constant.
    pub fn constant(ty: Ty, bits: u64) -> Self {
        let mut out = Self::new(Op::Const, ty, &[]);
        out.words = [bits as u32, (bits >> 32) as u32, 0];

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

        self.words[2] = imm;
        self
    }

    /// Returns the immediate.
    pub fn imm(&self) -> u32 {
        self.words[2]
    }

    /// Returns the bits, if this is a constant.
    pub fn bits(&self) -> Option<u64> {
        let [low, high, _] = self.words;

        (self.op == Op::Const).then(|| u64::from(low) | u64::from(high) << 32)
    }

    /// Returns the dimension of the operand of a [`Op::Permute`] that becomes dimension
    /// `k` of the result.
    pub fn source(&self, k: usize) -> usize {
        debug_assert!(self.op == Op::Permute);

        (self.words[2] >> (4 * k) & 15) as usize
    }

    /// Returns the operation in the small immediate of a reduction or an atomic.
    pub fn monoid(&self) -> Op {
        Op::from_code(self.sub)
    }

    /// Returns whether the operands lie in the pool.
    pub fn is_ext(&self) -> bool {
        self.len & EXT != 0
    }

    /// Returns the body of a loop.
    pub fn body(&self) -> Blk {
        debug_assert!(matches!(self.op, Op::Loop | Op::Repeat));

        Blk(self.words[1])
    }

    /// Returns both blocks of a condition.
    pub fn arms(&self) -> [Blk; 2] {
        debug_assert!(self.op == Op::If);

        [Blk(self.words[1]), Blk(self.words[2])]
    }

    /// Returns the blocks that the instruction owns.
    pub fn blocks(&self) -> impl Iterator<Item = Blk> + use<> {
        let count = match self.op {
            Op::Loop | Op::Repeat => 1,
            Op::If => 2,
            _ => 0,
        };

        let [_, first, second] = self.words;

        [first, second].into_iter().take(count).map(Blk)
    }
}

/// A list of instructions.
#[derive(Clone, Debug, Default)]
pub struct Block {
    /// The first parameter. The others follow it.
    first: u32,

    /// The number of parameters.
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
        let kind = ParamKind::Ptr {
            access,
            noalias: false,
            align: (elem.bits() / 8).next_power_of_two(),
        };

        Self {
            name: name.into(),
            elem,
            kind,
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
        let range = Some((min, max));

        Self {
            name: name.into(),
            elem,
            kind: ParamKind::Scalar { range },
        }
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

    /// The operand lists that are too long for an instruction.
    pool: Vec<u32>,

    blocks: Vec<Block>,

    /// The shapes of tiles. The first is empty and stands for no tile.
    shapes: Vec<Shape>,

    /// The constants that exist, by type and bits.
    consts: FxHashMap<(Ty, u64), Val>,
}

impl Func {
    /// Returns a kernel with an empty block.
    pub(crate) fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            params: Vec::new(),
            threads: 1,
            subgroup: 0,
            insts: Vec::with_capacity(64),
            pool: Vec::new(),
            blocks: vec![Block::default()],
            shapes: vec![Shape::default()],
            consts: FxHashMap::default(),
        }
    }

    /// Returns a kernel with the same signature and shapes, but no instructions.
    pub fn like(&self) -> Self {
        let mut out = Self::new(&self.name);
        out.threads = self.threads;
        out.subgroup = self.subgroup;
        out.shapes.clone_from(&self.shapes);
        out.insts.reserve(self.insts.len());

        for param in &self.params {
            out.add_param(param.clone());
        }

        out
    }

    /// Adds a parameter. No other value may exist yet.
    pub(crate) fn add_param(&mut self, param: Param) -> Val {
        assert_eq!(self.insts.len(), self.params.len(), "parameters come first");

        let elem = match param.kind {
            ParamKind::Ptr { .. } => Scalar::ptr(Space::Global),
            ParamKind::Scalar { .. } => param.elem,
        };

        let at = self.params.len() as u32;
        self.params.push(param);

        self.draft(Inst::new(Op::Param, Ty::scalar(elem), &[]).with_imm(at))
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
        self.inst(v).ty
    }

    /// Returns the bits of a constant.
    #[inline]
    pub fn bits(&self, v: Val) -> Option<u64> {
        self.inst(v).bits()
    }

    /// Returns the operands of a value.
    #[inline]
    pub fn args(&self, v: Val) -> &[Val] {
        self.inst_args(self.inst(v))
    }

    /// Returns the operands of an instruction of this function.
    #[inline]
    pub fn inst_args<'a>(&'a self, inst: &'a Inst) -> &'a [Val] {
        let len = (inst.len & !EXT) as usize;

        let words = if inst.is_ext() {
            &self.pool[inst.words[0] as usize..][..len]
        } else {
            &inst.words[..len]
        };

        // SAFETY: `Val` is a transparent wrapper of `u32`.
        unsafe { slice::from_raw_parts(words.as_ptr().cast(), len) }
    }

    /// Gives each instruction the operands that `to` returns for its own ones.
    pub fn rename(&mut self, to: impl Fn(Val) -> Val) {
        for inst in &mut self.insts {
            let len = (inst.len & !EXT) as usize;

            let words = if inst.is_ext() {
                &mut self.pool[inst.words[0] as usize..][..len]
            } else {
                &mut inst.words[..len]
            };

            for word in words {
                *word = to(Val(*word)).0;
            }
        }
    }

    /// Returns an instruction with any number of operands.
    pub fn make(&mut self, op: Op, ty: Ty, args: &[Val]) -> Inst {
        // Loops need the words of the instruction for their block.
        if args.len() <= 3 && !matches!(op, Op::Loop | Op::Repeat) {
            return Inst::new(op, ty, args);
        }

        assert!(args.len() < EXT as usize, "too many operands");

        let mut inst = Inst::new(op, ty, &[]);
        inst.len = args.len() as u8 | EXT;
        inst.words[0] = self.pool.len() as u32;

        self.pool.extend(args.iter().map(|v| v.0));

        inst
    }

    /// Appends an instruction to a block.
    pub fn push(&mut self, block: Blk, inst: Inst) -> Val {
        let v = self.draft(inst);
        self.place(block, v);

        v
    }

    /// Adds a value that belongs to no block. [`place`](Self::place) puts it into
    /// one.
    pub fn draft(&mut self, inst: Inst) -> Val {
        let v = Val(self.insts.len() as u32);
        self.insts.push(inst);

        v
    }

    /// Appends a value from [`draft`](Self::draft) to a block.
    pub fn place(&mut self, block: Blk, v: Val) {
        self.blocks[block.idx()].insts.push(v);
    }

    /// Returns the constant with the given bits in every element.
    pub fn constant(&mut self, ty: Ty, bits: u64) -> Val {
        let bits = bits & ty.elem().mask();

        // Most constants exist already, and for them this is faster than `entry`.
        if let Some(&v) = self.consts.get(&(ty, bits)) {
            return v;
        }

        let v = self.draft(Inst::constant(ty, bits));
        self.consts.insert((ty, bits), v);

        v
    }

    /// Adds a block with parameters of the given types.
    pub fn add_block(&mut self, params: &[Ty]) -> Blk {
        let blk = Blk(self.blocks.len() as u32);

        self.blocks.push(Block {
            first: self.insts.len() as u32,
            count: params.len() as u32,
            insts: Vec::new(),
        });

        for (k, &ty) in params.iter().enumerate() {
            let mut inst = Inst::new(Op::Arg, ty, &[]).with_sub(k as u8);
            inst.words[0] = blk.0;

            self.draft(inst);
        }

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

        for (word, b) in inst.words[1..].iter_mut().zip(blocks) {
            *word = b.0;
        }

        let v = self.push(at, inst);

        // The results follow their owner, so that it need not name them.
        for (k, &ty) in results.iter().enumerate() {
            let mut inst = Inst::new(Op::Result, ty, &[]).with_sub(k as u8);
            inst.words[0] = v.0;

            self.draft(inst);
        }

        v
    }

    /// Returns the results of a loop or condition. Others have none.
    pub fn results(&self, v: Val) -> impl ExactSizeIterator<Item = Val> + use<> {
        let inst = self.inst(v);

        let count = if inst.op.has(Class::FLOW) {
            u32::from(inst.sub)
        } else {
            0
        };

        (v.0 + 1..v.0 + 1 + count).map(Val)
    }

    /// Returns the instruction that gives a result.
    pub fn owner(&self, result: Val) -> Val {
        debug_assert!(self.inst(result).op == Op::Result);

        Val(self.inst(result).words[0])
    }

    /// Returns the block that a parameter belongs to.
    pub fn arg_block(&self, arg: Val) -> Blk {
        debug_assert!(self.inst(arg).op == Op::Arg);

        Blk(self.inst(arg).words[0])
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
        let last = *self.block(b).insts.last()?;

        (self.inst(last).op == Op::Yield).then_some(last)
    }

    /// Returns the index of a shape, for [`Ty::tile`].
    pub(crate) fn add_shape(&mut self, shape: Shape) -> u16 {
        let old = self.shapes.iter().position(|s| *s == shape);

        let at = old.unwrap_or_else(|| {
            self.shapes.push(shape);
            self.shapes.len() - 1
        });

        at as u16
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
}
