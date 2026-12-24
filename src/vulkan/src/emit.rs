//! SPIR-V for one kernel.
//!
//! Every value becomes one id for each of its lanes, as the threads of a GPU work on
//! single numbers anyway. The types in registers are few:
//!
//! - A Boolean is a Boolean of SPIR-V.
//! - Any other integer is unsigned, in a word of 32 or 64 bits. The bits above its
//!   width are zero. Operations extend the sign when they need it, and clear what
//!   exceeds the width.
//! - Floating-point numbers have their own type. Those that the device only moves,
//!   like bfloat16, are words with their bits.
//!
//! The kernel reads a [`Head`] from push constants: the extents of the grid, then a
//! word of 64 bits for each argument. If the arguments do not fit, the address of a
//! buffer with them stands in their place.
//!
//! Kernels of one thread share workgroups. The size of these is a specialization
//! constant that the launch chooses, and threads beyond the grid do nothing.

use rustc_hash::FxHashMap;
use yo_ana::Facts;
use yo_device::{Caps, Error, Result};
use yo_yl::{Blk, Class as Kind, Flags, Func, Inst, Op, Param, ParamKind, Scalar, Space, Val};

use crate::{
    mem::{ALIGNED, Cell},
    num::room,
    spv::{Capability, Class, ENTRY, Id, Module, Spv},
};

/// Bytes in front of the arguments in push constants.
pub(crate) const HEAD: u32 = 16;

// Decorations.
const SPEC_ID: u32 = 1;
const BLOCK: u32 = 2;
const BUILT_IN: u32 = 11;
const OFFSET: u32 = 35;
const RESTRICT: u32 = 5355;
const ALIASED: u32 = 5356;

// Values that the device gives to a thread.
const WORKGROUP_ID: u32 = 26;
const GLOBAL_INVOCATION_ID: u32 = 28;
const LOCAL_INVOCATION_INDEX: u32 = 29;
const SUBGROUP_ID: u32 = 40;
const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

// Ways to run.
const LOCAL_SIZE: u32 = 17;
const LOCAL_SIZE_ID: u32 = 38;

// Scopes.
pub(crate) const WORKGROUP: u32 = 2;
const SUBGROUP: u32 = 3;

/// How numbers of 16, 32 and 64 bits behave.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct FloatControls {
    /// Numbers below the normal range stay.
    pub denorm: [bool; 3],
    /// Infinities, NaN and the sign of zero stay.
    pub special: [bool; 3],
    /// Rounds to nearest, ties to even.
    pub nearest: [bool; 3],
}

/// What a module may use.
#[derive(Clone, Debug)]
pub(crate) struct Target {
    pub caps: Caps,
    /// Products and sums that round once are an instruction.
    pub fma: bool,
    /// Atomics on integers of 64 bits, in buffers and shared memory.
    pub atomic_i64: bool,
    pub controls: FloatControls,
    /// Bytes of push constants.
    pub push_bytes: u32,
    /// Whether words of 32 bits count the bytes of any buffer, and those of 64 bits
    /// exist.
    pub short: bool,
}

/// The module of a kernel.
pub(crate) struct Shader {
    pub words: Vec<u32>,
    /// Whether grid points share workgroups.
    pub packed: bool,
    /// Whether the arguments come from a buffer.
    pub indirect: bool,
}

pub(crate) struct Emitter<'a> {
    pub f: &'a Func,
    pub target: &'a Target,
    pub m: Module,
    /// The ids of all lanes, and where those of each value start.
    lanes: Vec<Id>,
    starts: Vec<u32>,
    /// The block that instructions go to.
    pub block: Id,
    /// The addresses in the parameters, for each type of element.
    pub bases: FxHashMap<(u32, Scalar, Cell), Id>,
    pub params: Vec<Id>,
    /// What is known about each value.
    pub facts: Facts,
    /// Memory of the group or thread.
    pub allocs: FxHashMap<Val, Id>,
    /// Memory that atomics change.
    pub atomics: Vec<Val>,
    /// Whether threads of a group see the writes of each other.
    pub ordered: bool,
}

/// Translates a kernel without tiles.
pub(crate) fn emit(f: &Func, target: &Target) -> Result<Shader> {
    check(f, target)?;

    let mut atomics = Vec::new();
    let mut ordered = false;
    f.walk(Blk::ENTRY, &mut |v| {
        let op = f.inst(v).op;
        ordered |= op == Op::Barrier && f.threads > 1;
        if matches!(op, Op::Atomic | Op::Cas) {
            atomics.push(f.args(v)[0]);
        }
    });

    let mut e = Emitter {
        f,
        target,
        m: Module::new(),
        lanes: Vec::with_capacity(f.len()),
        starts: vec![0; f.len()],
        block: ENTRY,
        bases: FxHashMap::default(),
        params: Vec::new(),
        facts: Facts::new(f),
        allocs: FxHashMap::default(),
        atomics,
        ordered,
    };
    for c in [
        Capability::Shader,
        Capability::PhysicalStorageBufferAddresses,
        Capability::VulkanMemoryModel,
    ] {
        e.m.require(c);
    }

    let grid = e.head();
    e.kernel(grid);
    e.modes();

    Ok(Shader {
        words: e.m.finish(),
        packed: f.threads == 1,
        indirect: is_indirect(f, target),
    })
}

fn is_indirect(f: &Func, target: &Target) -> bool {
    HEAD as usize + f.params.len() * 8 > target.push_bytes as usize
}

fn is_ptr(p: &Param) -> bool {
    matches!(p.kind, ParamKind::Ptr { .. })
}

/// Returns an error for anything that the device or this backend lacks.
fn check(f: &Func, target: &Target) -> Result<()> {
    let caps = &target.caps;
    let lacks = |what: &str| Err(Error::new(format!("{}: unsupported: {what}", f.name)));
    let known = |elem: Scalar| match elem {
        Scalar::F64 => caps.f64,
        _ if elem.is_int() => elem.bits() <= 32 || caps.i64,
        _ => true,
    };

    if f.threads > caps.max_threads {
        return lacks(&format!("{} threads in a group", f.threads));
    }
    if f.subgroup != 0 && !f.threads.is_multiple_of(f.subgroup) {
        return lacks("groups that do not consist of whole subgroups");
    }
    if let Some(p) = f.params.iter().find(|p| !is_ptr(p) && !known(p.elem)) {
        return lacks(&format!("{} numbers", p.elem));
    }

    let mut out = Ok(());
    let mut shared = 0u64;
    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        let args = f.args(v);
        if inst.op == Op::Alloc && inst.ty.elem().space() == Some(Space::Shared) {
            let bits = Scalar::from_code(inst.sub).bits().max(8);
            shared += u64::from(inst.imm()) * u64::from(bits.next_power_of_two() / 8);
        }
        if out.is_ok() {
            out = check_inst(f, target, inst, args, &known)
                .map_err(|e| Error::new(format!("{}: unsupported: {e}", f.name)));
        }
    });
    out?;

    if f.threads > 1 && shared > u64::from(caps.shared_bytes) {
        return lacks(&format!("{shared} bytes of shared memory"));
    }

    Ok(())
}

fn check_inst(
    f: &Func,
    target: &Target,
    inst: &Inst,
    args: &[Val],
    known: &dyn Fn(Scalar) -> bool,
) -> Result<(), String> {
    let caps = &target.caps;
    let op = inst.op;
    let types = args.iter().map(|&a| f.ty(a)).chain([inst.ty]);
    for ty in types {
        if ty.is_tile() || ty.is_scalable() {
            return Err(format!("{op:?} of {ty:?}"));
        }
        if !known(ty.elem()) {
            return Err(format!("{} numbers", ty.elem()));
        }
        let moves = ty.elem() == Scalar::BF16 || ty.elem() == Scalar::F16 && !caps.f16;
        let half = op == Op::FCast && ty.elem() == Scalar::F16;
        let computes = op.has(Kind::ELEM) && !matches!(op, Op::Select | Op::Bitcast);
        if moves && computes && !half {
            return Err(format!("{op:?} of {}", ty.elem()));
        }
    }

    let function = matches!(
        op,
        Op::Exp | Op::Exp2 | Op::Log | Op::Log2 | Op::Sin | Op::Cos | Op::Tanh | Op::Pow
    );
    if function && inst.ty.elem() == Scalar::F64 {
        return Err(format!("{op:?} in double precision"));
    }
    if matches!(op, Op::SubReduce | Op::SubScan | Op::SubId) && f.subgroup == 0 {
        return Err("subgroups of an unknown size".into());
    }
    if matches!(op, Op::Scan | Op::Reshape | Op::Broadcast | Op::Permute) {
        return Err(format!("{op:?} of {:?}", inst.ty));
    }

    let data = match op {
        Op::Load | Op::LoadMask => inst.ty.elem(),
        Op::Store | Op::StoreMask | Op::Atomic | Op::Cas => f.ty(args[2]).elem(),
        _ => return Ok(()),
    };
    let base = f.inst(args[0]).op;
    if !matches!(base, Op::Param | Op::Alloc) {
        return Err(format!("addresses that {base:?} gives"));
    }
    if base == Op::Param && !matches!(data.bits(), 8 | 16 | 32 | 64) {
        return Err(format!("{data} in buffers"));
    }
    let small = matches!(data.bits(), 8 | 16);
    if base == Op::Param && small && !caps.small_ints {
        return Err(format!("{data} in memory"));
    }
    let atomic = matches!(op, Op::Atomic | Op::Cas);
    if atomic && data.bits() > 32 && !(data.bits() == 64 && target.atomic_i64) {
        return Err(format!("atomics on {data}"));
    }
    if atomic && base == Op::Param && small {
        // The word around the element has to lie within the buffer.
        let ParamKind::Ptr { align, .. } = f.params[args[0].idx()].kind else {
            return Err("an address that is a number".into());
        };
        if align < 4 {
            return Err(format!("atomics on {data} that is not aligned to 4 bytes"));
        }
    }

    Ok(())
}

/// Names of values.
impl Emitter<'_> {
    /// Returns one lane of a value.
    pub fn lane(&mut self, v: Val, k: u32) -> Id {
        if let Some(bits) = self.f.bits(v) {
            return self.constant(self.f.ty(v).elem(), bits);
        }

        self.lanes[(self.starts[v.idx()] + k) as usize]
    }

    /// Returns all lanes of some values, one after another.
    pub fn all(&mut self, vals: &[Val]) -> Vec<Id> {
        let f = self.f;

        vals.iter()
            .flat_map(|&v| (0..f.ty(v).lanes()).map(move |k| (v, k)))
            .map(|(v, k)| self.lane(v, k))
            .collect()
    }

    pub fn set(&mut self, v: Val, ids: impl IntoIterator<Item = Id>) {
        self.starts[v.idx()] = self.lanes.len() as u32;
        self.lanes.extend(ids);
    }

    /// Names the values that a block takes, or an instruction gives.
    fn set_all(&mut self, vals: impl Iterator<Item = Val>, ids: &[Id]) {
        let mut at = 0;
        for v in vals {
            let n = self.f.ty(v).lanes() as usize;
            self.set(v, ids[at..at + n].iter().copied());
            at += n;
        }
    }
}

/// The start of a kernel, and what holds for all of it.
impl Emitter<'_> {
    /// Reads the parameters, and returns the extents of the grid.
    fn head(&mut self) -> Id {
        let f = self.f;
        let word = self.uint(32);
        let triple = self.m.ty(Spv::TypeVector, &[word, 3]);

        let types: Vec<Id> = (0..f.params.len()).map(|k| self.param_ty(k)).collect();
        let indirect = is_indirect(f, self.target);
        let mut members = vec![triple];
        if indirect {
            let args = self.record(&types, 0);
            members.push(self.m.pointer(Class::Physical, args));
        } else {
            members.extend(&types);
        }

        let head = self.m.new_ty(Spv::TypeStruct, &members);
        self.m.decorate(&[head, BLOCK]);
        self.m.decorate_member(&[head, 0, OFFSET, 0]);
        for k in 1..members.len() as u32 {
            let offset = HEAD + (k - 1) * 8;
            self.m.decorate_member(&[head, k, OFFSET, offset]);
        }
        let push = self.m.variable(Class::PushConstant, head);

        let read = |e: &mut Self, ptr: Id, class: Class, k: u32, ty: Id| {
            let to = e.m.pointer(class, ty);
            let k = e.word(k);
            let at = e.m.early(Spv::AccessChain, to, &[ptr, k]);
            let aligned = [at, ALIGNED, 8];
            let words = if class == Class::Physical { 3 } else { 1 };
            e.m.early(Spv::Load, ty, &aligned[..words])
        };

        let grid = read(self, push, Class::PushConstant, 0, triple);
        let (from, class, first) = if indirect {
            let args = read(self, push, Class::PushConstant, 1, members[1]);
            (args, Class::Physical, 0)
        } else {
            (push, Class::PushConstant, 1)
        };

        for (k, &ty) in types.iter().enumerate() {
            let id = read(self, from, class, first + k as u32, ty);
            let id = self.param(k, id, ty);
            self.params.push(id);
            self.set(Val(k as u32), [id]);
        }

        grid
    }

    /// Returns a structure with a member every 8 bytes.
    pub fn record(&mut self, members: &[Id], start: u32) -> Id {
        let out = self.m.new_ty(Spv::TypeStruct, members);
        self.m.decorate(&[out, BLOCK]);
        for k in 0..members.len() as u32 {
            self.m.decorate_member(&[out, k, OFFSET, start + k * 8]);
        }

        out
    }

    /// Returns the type of a parameter in the arguments.
    fn param_ty(&mut self, k: usize) -> Id {
        let p = &self.f.params[k];
        if is_ptr(p) {
            let (elem, cell) = self.natural(k);
            return self.array_ptr(k, elem, cell);
        }

        match p.elem.bits() {
            32 | 64 => self.ty(p.elem),
            _ => self.uint(32),
        }
    }

    /// Returns the type of elements that a parameter most likely leads to.
    fn natural(&self, k: usize) -> (Scalar, Cell) {
        let elem = self.f.params[k].elem;
        let small = matches!(elem.bits(), 8 | 16) && self.target.caps.small_ints;
        let known = elem.bits() == 32
            || small
            || elem == Scalar::F64 && self.target.caps.f64
            || elem == Scalar::I64 && self.target.caps.i64;

        let elem = if known { elem } else { Scalar::I32 };

        (elem, self.cell(elem, Space::Global, false))
    }

    /// Turns the word of an argument into the value of the parameter.
    fn param(&mut self, k: usize, id: Id, ty: Id) -> Id {
        let p = &self.f.params[k];
        let ParamKind::Ptr { noalias, .. } = p.kind else {
            return self.narrow_param(p.elem, id);
        };

        // Only a variable can state whether what an address leads to has others.
        let var = self.m.local(ty);
        let alias = if noalias { RESTRICT } else { ALIASED };
        self.m.decorate(&[var, alias]);
        self.m.early_store(var, id);
        let id = self.m.early(Spv::Load, ty, &[var]);

        let (elem, cell) = self.natural(k);
        self.bases.insert((k as u32, elem, cell), id);

        id
    }

    /// Returns a number that is narrower than the word it came in.
    fn narrow_param(&mut self, elem: Scalar, id: Id) -> Id {
        if matches!(elem.bits(), 32 | 64) {
            return id;
        }

        let word = self.uint(room(elem.bits()));
        let id = if elem.bits() > 32 {
            id
        } else {
            let mask = self.word(elem.mask() as u32);
            self.m.early(Spv::BitwiseAnd, word, &[id, mask])
        };

        if elem == Scalar::BOOL {
            let (ty, zero) = (self.bool(), self.word(0));
            self.m.early(Spv::INotEqual, ty, &[id, zero])
        } else if self.is_real(elem) {
            let half = self.float(16);
            let pair = self.m.ty(Spv::TypeVector, &[half, 2]);
            let both = self.m.early(Spv::Bitcast, pair, &[id]);
            self.m.early(Spv::CompositeExtract, half, &[both, 0])
        } else {
            id
        }
    }

    /// Emits all blocks. Kernels of one thread run only within the grid.
    fn kernel(&mut self, grid: Id) {
        let word = self.uint(32);
        let packed = self.f.threads == 1;
        let place = if packed {
            GLOBAL_INVOCATION_ID
        } else {
            WORKGROUP_ID
        };
        let id = self.builtin(place, true);

        let mut parts = [[0; 3]; 2];
        for (out, from) in parts.iter_mut().zip([id, grid]) {
            for (k, slot) in out.iter_mut().enumerate() {
                let words = [from, k as u32];
                *slot = self.m.early(Spv::CompositeExtract, word, &words);
            }
        }
        self.index(parts);

        if !packed {
            self.m
                .mode(Spv::ExecutionMode, &[LOCAL_SIZE, self.f.threads, 1, 1]);
            self.insts(Blk::ENTRY);
            return;
        }

        let sizes = [0, 1, 2].map(|k| {
            let id = self.m.global(Spv::SpecConstant, word, &[1]);
            self.m.decorate(&[id, SPEC_ID, k]);
            id
        });
        self.m.mode(
            Spv::ExecutionModeId,
            &[&[LOCAL_SIZE_ID], &sizes[..]].concat(),
        );

        let bool = self.bool();
        let [id, grid] = parts;
        let inside = [0, 1, 2].map(|k| self.m.op(Spv::ULessThan, bool, &[id[k], grid[k]]));
        let both = self.m.op(Spv::LogicalAnd, bool, &inside[..2]);
        let all = self.m.op(Spv::LogicalAnd, bool, &[both, inside[2]]);
        self.when(all, |e| e.insts(Blk::ENTRY));
    }

    /// Names the values that follow from the place in the grid and the group.
    fn index(&mut self, [id, grid]: [[Id; 3]; 2]) {
        let f = self.f;
        let mut thread = None;

        let mut found = Vec::new();
        f.walk(Blk::ENTRY, &mut |v| {
            if matches!(
                f.inst(v).op,
                Op::GroupId | Op::Grid | Op::LocalId | Op::SubId
            ) {
                found.push(v);
            }
        });

        for v in found {
            let inst = f.inst(v);
            let value = match inst.op {
                Op::GroupId => id[inst.sub as usize],
                Op::Grid => grid[inst.sub as usize],
                Op::SubId => self.builtin(SUBGROUP_ID, false),
                _ if f.threads == 1 => self.word(0),
                _ => *thread.get_or_insert_with(|| self.thread()),
            };
            self.set(v, [value]);
        }
    }

    /// Returns the number of the thread in its group. Its order is that of the
    /// subgroups, if the kernel relies on them, which `LocalInvocationIndex` does
    /// not promise.
    fn thread(&mut self) -> Id {
        if self.f.subgroup == 0 {
            return self.builtin(LOCAL_INVOCATION_INDEX, false);
        }

        let word = self.uint(32);
        let group = self.builtin(SUBGROUP_ID, false);
        let lane = self.builtin(SUBGROUP_LOCAL_INVOCATION_ID, false);
        let size = self.word(self.f.subgroup);
        let first = self.m.early(Spv::IMul, word, &[group, size]);

        self.m.early(Spv::IAdd, word, &[first, lane])
    }

    /// Reads a value that the device gives to each thread.
    fn builtin(&mut self, what: u32, triple: bool) -> Id {
        let mut ty = self.uint(32);
        if triple {
            ty = self.m.ty(Spv::TypeVector, &[ty, 3]);
        }
        if matches!(what, SUBGROUP_ID | SUBGROUP_LOCAL_INVOCATION_ID) {
            self.m.require(Capability::GroupNonUniform);
        }
        let var = self.m.variable(Class::Input, ty);
        self.m.decorate(&[var, BUILT_IN, what]);

        self.m.early(Spv::Load, ty, &[var])
    }

    /// States how floating-point numbers behave.
    fn modes(&mut self) {
        let f = self.f;
        let mut strict = false;
        f.walk(Blk::ENTRY, &mut |v| {
            let inst = f.inst(v);
            strict |= inst.op.has(Kind::FLOAT) && !is_fast(inst.flags)
                || matches!(inst.op, Op::SubReduce | Op::SubScan | Op::Reduce);
        });

        let controls = self.target.controls;
        for k in 0..3 {
            let modes = [
                (controls.denorm[k], Capability::DenormPreserve, 4459),
                (
                    controls.special[k] && strict,
                    Capability::SignedZeroInfNanPreserve,
                    4461,
                ),
                (controls.nearest[k], Capability::RoundingModeRte, 4462),
            ];

            for (_, capability, mode) in modes.into_iter().filter(|m| m.0) {
                self.m.require(capability);
                self.m.mode(Spv::ExecutionMode, &[mode, 16 << k]);
            }
        }
    }
}

/// Whether special numbers do not matter.
fn is_fast(flags: Flags) -> bool {
    flags.has(Flags::NNAN | Flags::NINF | Flags::NSZ)
}

/// Blocks, loops and conditions.
impl Emitter<'_> {
    pub fn enter(&mut self, label: Id) {
        self.m.plain(Spv::Label, &[label]);
        self.block = label;
    }

    /// Emits a block, and returns the lanes of what it gives.
    pub fn insts(&mut self, b: Blk) -> Vec<Id> {
        let f = self.f;
        for &v in &f.block(b).insts {
            match f.inst(v).op {
                Op::Yield => return self.all(f.args(v)),
                Op::Loop => self.counted(v),
                Op::Repeat => self.repeat(v),
                Op::If => self.branch(v),
                _ => self.inst(v),
            }
        }

        Vec::new()
    }

    /// Adds a phi for each carried lane, whose value from the end of the loop is
    /// still open. Returns the ids, and where the open words are.
    fn carry(&mut self, vals: &[Val], init: &[Id], before: Id, next: Id) -> (Vec<Id>, Vec<usize>) {
        let f = self.f;
        let types: Vec<Id> = (vals.iter())
            .flat_map(|&v| vec![self.ty(f.ty(v).elem()); f.ty(v).lanes() as usize])
            .collect();

        let mut open = Vec::with_capacity(init.len());
        let mut ids = Vec::with_capacity(init.len());
        for (&x, ty) in init.iter().zip(types) {
            ids.push(self.m.op(Spv::Phi, ty, &[x, before, 0, next]));
            open.push(self.m.body.len() - 2);
        }

        (ids, open)
    }

    pub fn close(&mut self, open: &[usize], ends: &[Id]) {
        for (&at, &id) in open.iter().zip(ends) {
            self.m.body[at] = id;
        }
    }

    fn counted(&mut self, v: Val) {
        let f = self.f;
        let args = f.args(v);
        let body = f.inst(v).body();
        let elem = f.ty(args[0]).elem();
        let bits = elem.bits();
        let ty = self.ty(elem);
        let bool = self.bool();
        let [lo, hi, step] = [0, 1, 2].map(|k| self.lane(args[k], 0));

        // The counter may pass the greatest number if the step is not 1. Then the
        // distance to the end decides whether another iteration follows.
        let unit = f.bits(args[2]) == Some(1);
        let some = (!unit).then(|| self.elem(Op::Slt, Flags::NONE, elem, Scalar::BOOL, &[lo, hi]));

        let init = self.all(&args[3..]);
        let before = self.block;
        let [header, inner, next, done] = [(); 4].map(|()| self.m.id());
        self.m.plain(Spv::Branch, &[header]);
        self.enter(header);

        let i = self.m.op(Spv::Phi, ty, &[lo, before, 0, next]);
        let i_open = self.m.body.len() - 2;
        let mut go_open = 0;
        let mut go = some.map(|some| {
            let go = self.m.op(Spv::Phi, bool, &[some, before, 0, next]);
            go_open = self.m.body.len() - 2;
            go
        });
        let (carried, open) = self.carry(&args[3..], &init, before, next);
        let go = *go
            .get_or_insert_with(|| self.elem(Op::Slt, Flags::NONE, elem, Scalar::BOOL, &[i, hi]));

        self.m.plain(Spv::LoopMerge, &[done, next, 0]);
        self.m.plain(Spv::BranchConditional, &[go, inner, done]);
        self.enter(inner);
        let params: Vec<Val> = f.block(body).params().collect();
        self.set(params[0], [i]);
        self.set_all(params[1..].iter().copied(), &carried);
        let ends = self.insts(body);
        self.m.plain(Spv::Branch, &[next]);

        self.enter(next);
        let after = self.m.op(Spv::IAdd, ty, &[i, step]);
        let after = self.trim(bits, after);
        self.close(&[i_open], &[after]);
        if !unit {
            let left = self.m.op(Spv::ISub, ty, &[hi, i]);
            let left = self.trim(bits, left);
            let more = self.m.op(Spv::ULessThan, bool, &[step, left]);
            self.close(&[go_open], &[more]);
        }
        self.close(&open, &ends);
        self.m.plain(Spv::Branch, &[header]);

        self.enter(done);
        self.set_all(f.results(v), &carried);
    }

    fn repeat(&mut self, v: Val) {
        let f = self.f;
        let args = f.args(v);
        let body = f.inst(v).body();

        let init = self.all(args);
        let before = self.block;
        let [header, inner, next, done] = [(); 4].map(|()| self.m.id());
        self.m.plain(Spv::Branch, &[header]);
        self.enter(header);
        let (carried, open) = self.carry(args, &init, before, next);
        self.m.plain(Spv::LoopMerge, &[done, next, 0]);
        self.m.plain(Spv::Branch, &[inner]);

        self.enter(inner);
        self.set_all(f.block(body).params(), &carried);
        let ends = self.insts(body);
        self.m.plain(Spv::Branch, &[next]);

        self.enter(next);
        self.close(&open, &ends[1..]);
        self.m
            .plain(Spv::BranchConditional, &[ends[0], header, done]);

        self.enter(done);
        self.set_all(f.results(v), &ends[1..]);
    }

    fn branch(&mut self, v: Val) {
        let f = self.f;
        let cond = self.lane(f.args(v)[0], 0);
        let labels = [(); 2].map(|()| self.m.id());
        let done = self.m.id();
        self.m.plain(Spv::SelectionMerge, &[done, 0]);
        self.m
            .plain(Spv::BranchConditional, &[cond, labels[0], labels[1]]);

        let arms = f.inst(v).arms();
        let ends = [0, 1].map(|k| {
            self.enter(labels[k]);
            let out = self.insts(arms[k]);
            self.m.plain(Spv::Branch, &[done]);
            (out, self.block)
        });

        self.enter(done);
        let types: Vec<Scalar> = (f.results(v))
            .flat_map(|r| vec![f.ty(r).elem(); f.ty(r).lanes() as usize])
            .collect();
        let [(a, from_a), (b, from_b)] = ends;
        let mut out = Vec::with_capacity(types.len());
        for (k, elem) in types.into_iter().enumerate() {
            let ty = self.ty(elem);
            out.push(self.m.op(Spv::Phi, ty, &[a[k], from_a, b[k], from_b]));
        }
        self.set_all(f.results(v), &out);
    }

    /// Emits code that only runs if a condition is true.
    pub fn when(&mut self, cond: Id, f: impl FnOnce(&mut Self) -> Vec<Id>) -> Vec<Id> {
        let [inner, done] = [(); 2].map(|()| self.m.id());
        self.m.plain(Spv::SelectionMerge, &[done, 0]);
        self.m.plain(Spv::BranchConditional, &[cond, inner, done]);

        self.enter(inner);
        let out = f(self);
        self.m.plain(Spv::Branch, &[done]);
        self.enter(done);

        out
    }
}

/// Instructions other than loops and conditions.
impl Emitter<'_> {
    fn inst(&mut self, v: Val) {
        let f = self.f;
        let inst = f.inst(v);
        let args = f.args(v);
        let elem = inst.ty.elem();
        let lanes = inst.ty.lanes();

        if inst.op.has(Kind::ELEM) {
            let from = f.ty(args[usize::from(inst.op == Op::Select)]).elem();
            let mut out = Vec::with_capacity(lanes as usize);
            for k in 0..lanes {
                let mut ids = [0; 3];
                for (slot, &a) in ids.iter_mut().zip(args) {
                    *slot = self.lane(a, k);
                }
                out.push(self.elem(inst.op, inst.flags, from, elem, &ids[..args.len()]));
            }
            self.set(v, out);
            return;
        }

        match inst.op {
            Op::Splat => {
                let one = self.lane(args[0], 0);
                self.set(v, vec![one; lanes as usize]);
            }

            Op::Iota => {
                let ids: Vec<Id> = (0..lanes)
                    .map(|k| self.constant(elem, u64::from(k) & elem.mask()))
                    .collect();
                self.set(v, ids);
            }

            Op::Extract => {
                let one = self.lane(args[0], inst.imm());
                self.set(v, [one]);
            }

            Op::Insert => {
                let mut ids = self.all(&args[..1]);
                ids[inst.imm() as usize] = self.lane(args[1], 0);
                self.set(v, ids);
            }

            Op::Reduce => {
                let ids = self.all(args);
                let one = (ids.into_iter())
                    .reduce(|a, b| self.elem(inst.monoid(), inst.flags, elem, elem, &[a, b]));
                self.set(v, [one.expect("a vector has lanes")]);
            }

            Op::SubReduce | Op::SubScan => {
                let ids: Vec<Id> = (0..lanes)
                    .map(|k| {
                        let x = self.lane(args[0], k);
                        self.over_subgroup(inst, elem, x)
                    })
                    .collect();
                self.set(v, ids);
            }

            Op::Barrier => self.barrier(),
            Op::Alloc => self.alloc(v),
            Op::Load | Op::LoadMask => self.load(v),
            Op::Store | Op::StoreMask => self.store(v),
            Op::Atomic | Op::Cas => self.atomic(v),

            // The start of the kernel reads these, and nothing uses what is assumed.
            Op::GroupId | Op::Grid | Op::LocalId | Op::SubId | Op::Assume => {}

            op => unreachable!("{op:?} was rejected before"),
        }
    }

    fn barrier(&mut self) {
        if self.f.threads == 1 {
            return;
        }

        // Acquire and release of buffers and shared memory, with their effects made
        // available and visible.
        let group = self.word(WORKGROUP);
        let order = self.word(0x8 | 0x40 | 0x100 | 0x2000 | 0x4000);
        self.m.plain(Spv::ControlBarrier, &[group, group, order]);
    }

    /// Combines a value over the subgroup, or the threads up to this one.
    fn over_subgroup(&mut self, inst: &Inst, elem: Scalar, x: Id) -> Id {
        self.m.require(Capability::GroupNonUniformArithmetic);
        let op = inst.monoid();
        let bits = elem.bits();
        let signed = matches!(op, Op::SMin | Op::SMax);
        let order = matches!(op, Op::FMin | Op::FMax);
        // The operations of SPIR-V leave open what they do with a NaN. Integers can
        // have the order that is needed.
        let keyed = order && !inst.flags.has(Flags::NNAN);

        let x = match elem {
            _ if keyed => {
                let x = self.sort_key(elem, x, op == Op::FMin);
                self.group(
                    inst,
                    if op == Op::FMin { Op::SMin } else { Op::SMax },
                    bits,
                    x,
                )
            }
            _ if elem.is_float() => {
                let (scope, ty) = (self.word(SUBGROUP), self.ty(elem));
                let how = u32::from(inst.op == Op::SubScan);
                return self.m.op(group_op(op), ty, &[scope, how, x]);
            }
            _ => {
                let x = self.widen(bits, x);
                let x = if signed { self.sign(bits, x) } else { x };
                self.group(inst, op, bits, x)
            }
        };

        if keyed {
            return self.from_sort_key(elem, x);
        }
        let x = self.trim(bits, x);

        self.narrow(bits, x)
    }

    fn group(&mut self, inst: &Inst, op: Op, bits: u32, x: Id) -> Id {
        let (scope, ty) = (self.word(SUBGROUP), self.uint(room(bits)));
        let how = u32::from(inst.op == Op::SubScan);

        self.m.op(group_op(op), ty, &[scope, how, x])
    }

    /// Returns a signed integer that orders like a floating-point number, with -0
    /// before +0. A NaN becomes the last integer that a minimum or maximum takes.
    fn sort_key(&mut self, elem: Scalar, x: Id, least: bool) -> Id {
        let bits = elem.bits();
        let ty = self.uint(room(bits));
        let bool = self.bool();

        let raw = self.to_bits(elem, x);
        let raw = self.sign(bits, raw);
        let key = self.flip(bits, raw);

        let none = if least {
            elem.mask() >> 1
        } else {
            !(elem.mask() >> 1)
        };
        let none = self.int(room(bits), none);
        let number = self.m.op(Spv::FOrdEqual, bool, &[x, x]);

        self.m.op(Spv::Select, ty, &[number, key, none])
    }

    fn from_sort_key(&mut self, elem: Scalar, key: Id) -> Id {
        let bits = elem.bits();
        let raw = self.flip(bits, key);
        let raw = self.trim(bits, raw);

        self.from_bits(elem, raw)
    }

    /// Inverts all bits but the sign of negative numbers.
    fn flip(&mut self, bits: u32, x: Id) -> Id {
        let ty = self.uint(room(bits));
        let last = self.int(room(bits), u64::from(room(bits) - 1));
        let rest = self.int(room(bits), u64::MAX >> (65 - bits));
        let sign = self.m.op(Spv::ShiftRightArithmetic, ty, &[x, last]);
        let sign = self.m.op(Spv::BitwiseAnd, ty, &[sign, rest]);

        self.m.op(Spv::BitwiseXor, ty, &[x, sign])
    }
}

fn group_op(op: Op) -> Spv {
    match op {
        Op::Add => Spv::GroupIAdd,
        Op::Mul => Spv::GroupIMul,
        Op::And => Spv::GroupAnd,
        Op::Or => Spv::GroupOr,
        Op::Xor => Spv::GroupXor,
        Op::UMin => Spv::GroupUMin,
        Op::UMax => Spv::GroupUMax,
        Op::SMin => Spv::GroupSMin,
        Op::SMax => Spv::GroupSMax,
        Op::FAdd => Spv::GroupFAdd,
        Op::FMul => Spv::GroupFMul,
        Op::FMin => Spv::GroupFMin,
        _ => Spv::GroupFMax,
    }
}
