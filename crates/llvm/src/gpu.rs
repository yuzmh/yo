//! The module of a kernel for a graphics processor of AMD.
//!
//! One function, [`ENTRY`], is the whole kernel, and every thread runs it. LLVM keeps the
//! threads of a subgroup in one vector register, so a value of Yolang stays a scalar.
//!
//! The threads of a group share memory, which is a variable in a space of its own, and
//! subgroups combine values by moving them between lanes. A kernel whose groups have one
//! thread would leave all other lanes empty. Its grid points become threads of larger
//! groups, whose extents are chosen for each launch.

use llvr::{
    Attr, Builder, Context, FlagBehavior, Instruction, Linkage, Metadata, Module, Ordering,
    SyncScope, TargetMachine, Type, Value,
};
use yo_ana::Facts;
use yo_device::{Error, Result};
use yo_yl::{Access, Blk, Func, Inst, Op, ParamKind, Scalar, Space, Ty, Val};

use crate::{
    body::Body,
    emit::failed,
    mem::{Place, cell},
    unit::{ENTRY, accesses, pointer, supported, with_groups},
};

/// The number that LLVM gives to the calling convention of kernels.
const KERNEL: u32 = 91;

/// The space of constants.
const CONSTANTS: u32 = 4;

/// The version of the code objects, which ROCm knows since version 5.
const VERSION: u64 = 500;

/// The lanes that instructions move values between: a subgroup has several such rows.
const ROW: u32 = 16;

/// The most threads that take part in a group where each is a grid point.
const POINTS: u32 = 64;

/// The most bytes of memory that one thread has.
const STACK: u64 = 64 << 10;

/// How moves between the lanes of a row name what they do: shift up, or rotate.
const SHIFT: u32 = 0x110;
const ROTATE: u32 = 0x120;

/// Chooses the blocks of a launch of a kernel with `threads` threads in each group: how
/// many there are, and the extents of each. `None` if the grid is too large.
///
/// A grid point of several threads is a block. Those of one thread share blocks, which are
/// as large as they may be, but as equal as possible, so that few threads are past the
/// grid. Rows that need several blocks fill whole subgroups of `wave` threads.
pub fn divide(threads: u32, grid: [u32; 3], wave: u32) -> Option<([u32; 3], [u32; 3])> {
    // Kernels count grid points in numbers with a sign.
    if grid.iter().any(|&n| i32::try_from(n).is_err()) {
        return None;
    }

    if threads > 1 {
        grid[0].checked_mul(threads)?;
        return Some((grid, [threads, 1, 1]));
    }

    let mut room = POINTS;

    let block = grid.map(|n| {
        let count = n.div_ceil(room).max(1);
        let mut size = n.div_ceil(count).max(1);

        if count > 1 && room == POINTS {
            size = size.next_multiple_of(wave).min(room);
        }

        room /= size;

        size
    });

    Some(([0, 1, 2].map(|k| grid[k].div_ceil(block[k])), block))
}

/// Returns what [`ENTRY`] of [`gpu`] takes after the words of the parameters: the grid, and
/// the extents of a block.
pub fn tail(grid: [u32; 3], block: [u32; 3]) -> [u64; 3] {
    let half = |k: usize| if k < 3 { grid[k] } else { block[k - 3] };

    // The lower half of a word comes first in memory.
    [0, 2, 4].map(|k| u64::from(half(k)) | u64::from(half(k + 1)) << 32)
}

/// Returns the number of a space in LLVM.
pub(crate) fn number(space: Space) -> u32 {
    match space {
        Space::Global => 1,
        Space::Shared => 3,
        Space::Private => 5,
    }
}

/// Translates a kernel without tiles for a graphics processor of AMD, which `machine`
/// describes.
///
/// The arguments of [`ENTRY`] are a word of 64 bits for each parameter of the kernel, and
/// then those of [`tail`]. Blocks are what [`divide`] tells. The kernel leaves out points
/// past the grid.
///
/// `fast` lets LLVM use more registers to wait less.
pub fn gpu<'c>(
    ctx: &'c Context,
    f: &Func,
    machine: &TargetMachine,
    fast: bool,
) -> Result<Module<'c>> {
    supported(f)?;

    if f.subgroup > 1 && (!f.subgroup.is_multiple_of(ROW) || !f.threads.is_multiple_of(f.subgroup))
    {
        return Err(Error::new(format!(
            "groups of {} threads have no whole subgroups of {}",
            f.threads, f.subgroup
        )));
    }

    let feature = format!("+wavefrontsize{}", f.subgroup);
    if f.subgroup > 1 && !machine.features().split(',').any(|name| name == feature) {
        return Err(Error::new(format!(
            "this GPU does not run subgroups of {}",
            f.subgroup
        )));
    }

    let facts = Facts::new(f);
    let mut module = with_groups(ctx, f)?;
    module.set_triple(&machine.triple());
    // Memory of a thread gets its space from the layout.
    machine.layout().apply(&mut module);

    let version = ctx.i32().val(VERSION).md();
    module.add_flag(FlagBehavior::Error, "amdhsa_code_object_version", version);

    let (i32, i64) = (ctx.i32(), ctx.i64());
    let mut types: Vec<Type> = (f.params.iter())
        .map(|p| match p.kind {
            ParamKind::Ptr { .. } => ctx.ptr(number(Space::Global)),
            ParamKind::Scalar { .. } => i64,
        })
        .collect();
    types.extend([i32; 6]);

    let kernel = module.add_func(ENTRY, ctx.void().func(&types, false));
    kernel.set_call_conv(KERNEL);
    kernel.set_flag("nounwind").map_err(failed)?;

    let sizes = if f.threads > 1 {
        format!("{0},{0}", f.threads)
    } else {
        format!("1,{POINTS}")
    };
    kernel.set_attr("amdgpu-flat-work-group-size", &sizes);
    kernel.set_attr("uniform-work-group-size", "true");
    // Minima and maxima need no extra instruction for signaling NaNs.
    kernel.set_attr("amdgpu-ieee", "false");
    if fast {
        // Else LLVM saves registers, and waits for each load before the next one: sums over
        // two arrays took 3.4 times as long.
        kernel.set_attr("amdgpu-sched-strategy", "max-ilp");
    }

    let used = accesses(f);
    let mut waits = false;
    f.walk(Blk::ENTRY, &mut |v| waits |= f.inst(v).op == Op::Barrier);

    for (k, param) in f.params.iter().enumerate() {
        let mut attrs = vec![Attr::flag(ctx, "noundef")];

        if let ParamKind::Ptr {
            noalias,
            align,
            access,
        } = param.kind
        {
            // LLVM takes memory without aliases for that of one thread, and moves accesses
            // to it across barriers.
            let noalias = noalias && (!waits || access == Access::Read);

            attrs.extend(pointer(ctx, noalias, align, used[k]));
        }

        for attr in attrs {
            kernel.add_attr(llvr::At::Param(k as u32), attr.map_err(failed)?);
        }
    }

    Body::new(ctx, &module, "", f, &facts, kernel).run_thread()?;

    Ok(module)
}

impl<'m> Body<'m, '_> {
    /// Generates the code of one thread.
    fn run_thread(mut self) -> Result<()> {
        self.gpu = true;

        let entry = self.kernel.append_block("");
        self.b.at_end(entry);

        for (k, param) in self.f.params.iter().enumerate() {
            if matches!(param.kind, ParamKind::Scalar { .. }) {
                let word = self.kernel.param(k as u32).expect("the function has it");
                let bits = self.ctx.int(param.elem.bits());
                let bits = self.b.int_cast(word, bits, false, "");

                self.vals[k] = Some(self.b.bitcast(bits, self.ty(Ty::scalar(param.elem)), ""));
            }
        }

        self.grid = [0, 1, 2].map(|k| self.extra(k));
        self.allocate()?;

        let group = self.next_group();
        self.around.push(group);

        let names = ["x", "y", "z"];
        let ids: Result<Vec<Value>> = (names.iter())
            .map(|d| self.call(&format!("llvm.amdgcn.workgroup.id.{d}"), &[], &[]))
            .collect();
        self.point.copy_from_slice(&ids?);

        let exit = self.kernel.append_block("");

        if self.f.threads == 1 {
            self.find_point(&names)?;

            let body = self.kernel.append_block("");
            let within = |k: usize| {
                let (point, end) = (self.point[k], self.grid[k]);
                self.b.icmp(llvr::IntPred::Ult, point, end, "")
            };
            let all = self
                .b
                .and(self.b.and(within(0), within(1), ""), within(2), "");
            self.b.cond_br(all, body, exit);

            self.b.at_end(body);
        }

        self.block(Blk::ENTRY)?;
        self.b.br(exit);

        self.b.at_end(exit);
        self.b.ret_void();

        Ok(())
    }

    /// Finds the grid point of a thread from that of its group, whose extents follow those
    /// of the grid.
    fn find_point(&mut self, names: &[&str; 3]) -> Result<()> {
        for (k, d) in names.iter().enumerate() {
            let own = self.call(&format!("llvm.amdgcn.workitem.id.{d}"), &[], &[])?;
            let first = self.b.mul(self.point[k], self.extra(3 + k as u32), "");
            let point = self.b.add(first, own, "");

            // Threads past a large grid may have numbers above those with a sign.
            for v in [first, point] {
                if let Some(new) = v.as_inst() {
                    new.set_nuw(true);
                }
            }

            self.point[k] = point;
        }

        Ok(())
    }

    /// Finds a place for each `alloc`.
    pub(crate) fn spread(&self) -> Result<Vec<(Val, Place)>> {
        let mut out = Vec::new();
        let mut stack = 0;

        self.f.walk(Blk::ENTRY, &mut |v| {
            let inst = self.f.inst(v);
            if inst.op != Op::Alloc {
                return;
            }

            let is_shared = inst.ty.elem().space() == Some(Space::Shared);
            if is_shared && self.f.threads > 1 {
                out.push((v, Place::Shared));
                return;
            }

            stack += u64::from(inst.imm()) * u64::from(cell(Scalar::from_code(inst.sub)));
            out.push((v, Place::Stack));
        });

        if stack > STACK {
            return Err(Error::new(format!(
                "a thread has at most {STACK} bytes of memory, not {stack}"
            )));
        }

        Ok(out)
    }

    /// Reserves memory of the group.
    pub(crate) fn share(&self, ty: Type<'m>, align: u32) -> Value<'m> {
        let space = number(Space::Shared);
        let out = self.module.add_global("yo.shared", ty, space);
        out.set_init(Some(ty.poison()));
        out.set_linkage(Linkage::Internal);
        out.set_align(align);

        *out
    }

    /// Returns the space of constants.
    pub(crate) fn constants(&self) -> u32 {
        if self.gpu { CONSTANTS } else { 0 }
    }

    /// Returns the threads that an atomic operation on a buffer, or on other memory,
    /// synchronizes with.
    pub(crate) fn scope(&self, buffer: bool) -> SyncScope<'m> {
        match (self.gpu, buffer) {
            (false, _) => SyncScope::SYSTEM,
            (true, true) => self.ctx.sync_scope("agent-one-as"),
            (true, false) => self.ctx.sync_scope("workgroup-one-as"),
        }
    }

    /// States that an atomic operation is on memory of this device, which has no fine grain.
    /// LLVM then takes an instruction where the chip has one that is exact, and a loop
    /// elsewhere.
    pub(crate) fn simple(&self, rmw: Instruction<'m>) {
        let empty = Metadata::node(self.ctx, &[]);

        for name in ["amdgpu.no.fine.grained.memory", "amdgpu.no.remote.memory"] {
            rmw.set_meta(self.ctx.meta_kind(name), Some(empty));
        }
    }

    /// Generates an operation on the threads of a group.
    pub(crate) fn group_op(&mut self, inst: &Inst, args: &[Val]) -> Result<Option<Value<'m>>> {
        let alone = self.f.subgroup <= 1;

        let out = match inst.op {
            Op::LocalId | Op::SubId if self.f.threads == 1 => self.ctx.i32().val(0),
            Op::LocalId => self.thread()?,
            Op::SubId => {
                let size = self.f.subgroup.max(1);
                self.b
                    .udiv(self.thread()?, self.ctx.i32().val(size.into()), "")
            }

            Op::SubReduce | Op::SubScan if alone => self.get(args[0]),
            Op::SubReduce => self.over_lanes(inst, self.get(args[0]), Self::reduce_lanes)?,
            Op::SubScan => self.over_lanes(inst, self.get(args[0]), Self::scan_lanes)?,

            _ => {
                if self.f.threads > 1 {
                    self.barrier()?;
                }
                return Ok(None);
            }
        };

        Ok(Some(out))
    }

    fn thread(&self) -> Result<Value<'m>> {
        self.call("llvm.amdgcn.workitem.id.x", &[], &[])
    }

    /// Waits for the group. The fences keep LLVM and the processor from moving accesses to
    /// memory across the barrier.
    fn barrier(&self) -> Result<()> {
        let scope = self.ctx.sync_scope("workgroup");

        self.b.fence(Ordering::Release, scope);
        self.call("llvm.amdgcn.s.barrier", &[], &[])?;
        self.b.fence(Ordering::Acquire, scope);

        Ok(())
    }

    /// Applies a function that combines the lanes of a subgroup to each lane of a vector.
    fn over_lanes(
        &self,
        inst: &Inst,
        v: Value<'m>,
        each: fn(&Self, &Inst, Value<'m>) -> Result<Value<'m>>,
    ) -> Result<Value<'m>> {
        if !v.ty().is_vector() {
            return each(self, inst, v);
        }

        let mut out = v.ty().poison();

        for k in 0..v.ty().len() as u32 {
            let one = each(self, inst, self.lane(v, k))?;
            out = self.b.insert_elem(out, one, self.index(k), "");
        }

        Ok(out)
    }

    /// Combines the values of a subgroup, and gives the result to all of its threads.
    fn reduce_lanes(&self, inst: &Inst, v: Value<'m>) -> Result<Value<'m>> {
        let mut out = v;

        // Each lane combines itself with those before it in a circle. Every step doubles
        // their number, until each has the whole row.
        for step in [1, 2, 4, 8] {
            let other = self.move_lanes(out, out.ty().poison(), ROTATE + step)?;
            out = self.monoid(inst, other, out)?;
        }

        let mut all = self.read_lane(out, 0)?;

        for row in 1..self.f.subgroup / ROW {
            let next = self.read_lane(out, row * ROW)?;
            all = self.monoid(inst, all, next)?;
        }

        Ok(all)
    }

    /// Combines each value with those of the lanes before it, in their order.
    fn scan_lanes(&self, inst: &Inst, v: Value<'m>) -> Result<Value<'m>> {
        let b = &self.b;
        let i32 = self.ctx.i32();
        let elem = inst.ty.elem();
        let bits = self.ctx.int(elem.bits()).val(inst.monoid().identity(elem));
        let none = b.bitcast(bits, v.ty(), "");

        let mut out = v;

        for step in [1, 2, 4, 8] {
            let before = self.move_lanes(out, none, SHIFT + step)?;
            out = self.monoid(inst, before, out)?;
        }

        let lane = b.and(self.thread()?, i32.val(u64::from(self.f.subgroup) - 1), "");
        let own = b.lshr(lane, i32.val(ROW.ilog2().into()), "");
        let rows = out;
        let mut before = None;

        for row in 1..self.f.subgroup / ROW {
            // The last lane of a row has all of it.
            let last = self.read_lane(rows, row * ROW - 1)?;
            let all = match before {
                Some(before) => self.monoid(inst, before, last)?,
                None => last,
            };
            before = Some(all);

            let here = b.icmp(llvr::IntPred::Eq, own, i32.val(row.into()), "");
            let sum = self.monoid(inst, all, rows)?;
            out = b.select(here, sum, out, "");
        }

        Ok(out)
    }

    /// Applies the operation of a reduction.
    fn monoid(&self, inst: &Inst, x: Value<'m>, y: Value<'m>) -> Result<Value<'m>> {
        if x.ty().is_int() {
            let one = Inst::new(inst.monoid(), Ty::VOID, &[]);
            return self.integer(&one, &[x, y]);
        }

        let one = Inst::new(inst.monoid(), Ty::VOID, &[]).with_flags(inst.flags);

        self.float(&one, &[x, y])
    }

    /// Reads the values of other lanes in the same row, or `none` where there is no lane.
    fn move_lanes(&self, v: Value<'m>, none: Value<'m>, how: u32) -> Result<Value<'m>> {
        let (i1, i32) = (self.ctx.i1(), self.ctx.i32());
        let all = i32.val(15);

        // Rotations always find a lane. If LLVM knows, one instruction moves and combines.
        let any = i1.val(u64::from(how > ROTATE));

        self.wide_lanes(&[none, v], |b, ty, args| {
            let args = [args[0], args[1], i32.val(how.into()), all, all, any];
            b.intrinsic("llvm.amdgcn.update.dpp", &[ty], &args, "")
        })
    }

    /// Gives the value of one lane to all.
    fn read_lane(&self, v: Value<'m>, lane: u32) -> Result<Value<'m>> {
        let lane = self.ctx.i32().val(lane.into());

        self.wide_lanes(&[v], |b, ty, args| {
            b.intrinsic("llvm.amdgcn.readlane", &[ty], &[args[0], lane], "")
        })
    }

    /// Applies an operation that moves lanes, and needs at least 32 bits, to values of any
    /// type.
    fn wide_lanes(
        &self,
        vals: &[Value<'m>],
        apply: impl Fn(&Builder<'m>, Type<'m>, &[Value<'m>]) -> llvr::Result<Value<'m>>,
    ) -> Result<Value<'m>> {
        let b = &self.b;
        let ty = vals[0].ty();
        let bits = self.width(ty);

        if bits >= 32 && bits.is_power_of_two() {
            return apply(b, ty, vals).map_err(failed);
        }

        let wide = self.ctx.int(bits.next_power_of_two().max(32));
        let own = self.ctx.int(bits);
        let args: Vec<Value> = (vals.iter())
            .map(|&v| b.zext(b.bitcast(v, own, ""), wide, ""))
            .collect();
        let out = apply(b, wide, &args).map_err(failed)?;

        Ok(b.bitcast(b.trunc(out, own, ""), ty, ""))
    }
}
