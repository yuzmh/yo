//! Memory: private memory, loads, stores and atomic operations.
//!
//! Elements of a buffer are packed, while each element of private memory has whole bytes.
//! Every access has the alignment that the index and the pointer guarantee, and names the
//! loops that may run it independently.

use llvr::{
    At, Attr, Block, GepFlags, Instruction, Metadata, Ordering, RmwOp, Type, TypeKind, Value,
    intrinsic as intr,
};
use yo_device::{Error, Result};
use yo_yl::{Blk, Flags, Func, Inst, Op, ParamKind, Scalar, Ty, Val};

use crate::{
    body::{Body, repeat},
    emit::failed,
};

/// The most bytes of private memory that a kernel has on its stack.
const STACK: usize = 16 << 10;

/// Where the memory of an `alloc` is.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    Stack,
    /// At a byte offset in the scratch memory.
    Scratch(usize),
    /// In the memory of a group of threads.
    Shared,
}

/// Returns the bytes that one element of private memory takes. Nothing else sees this
/// memory, so narrow elements are not packed.
pub(crate) fn cell(elem: Scalar) -> u32 {
    elem.bits().next_power_of_two().max(8) / 8
}

/// Returns the alignment in bytes of the memory of an `alloc`: that of its size, up to a
/// line of the cache.
fn align(alloc: &Inst) -> u32 {
    let size = cell(Scalar::from_code(alloc.sub));

    (alloc.imm().saturating_mul(size))
        .clamp(1, 64)
        .next_power_of_two()
}

/// Finds a place for each `alloc`, and returns the size of the scratch memory.
fn places(f: &Func) -> (Vec<(Val, Place)>, usize) {
    let mut out = Vec::new();
    let (mut stack, mut heap) = (0, 0);
    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        if inst.op != Op::Alloc {
            return;
        }

        let bytes = inst.imm() as usize * cell(Scalar::from_code(inst.sub)) as usize;
        let bytes = bytes.next_multiple_of(64);
        if stack + bytes <= STACK {
            stack += bytes;
            out.push((v, Place::Stack));
        } else {
            out.push((v, Place::Scratch(heap)));
            heap += bytes;
        }
    });

    (out, heap)
}

/// Returns the bytes of scratch memory that [`ENTRY`](crate::ENTRY) needs for a kernel.
pub fn scratch(f: &Func) -> usize {
    places(f).1
}

/// Memory that elements of one type are read from or written to.
struct Cells<'m> {
    ptr: Value<'m>,
    /// The type of an element in memory, which is wider than that of the value if narrow
    /// elements are not packed.
    ty: Type<'m>,
    /// The distance of elements in bits.
    bits: u32,
    /// The alignment of the first element in bytes.
    align: u32,
    /// Whether this is a buffer, and not the memory of one grid point.
    shared: bool,
}

impl<'m> Body<'m, '_> {
    /// Reserves the memory of every `alloc`, which each grid point uses anew.
    pub(crate) fn allocate(&mut self) -> Result<()> {
        let i8 = self.ctx.i8();
        let places = if self.gpu {
            self.spread()?
        } else {
            places(self.f).0
        };

        for &(v, place) in &places {
            let inst = self.f.inst(v);
            let size = cell(Scalar::from_code(inst.sub));

            let ptr = match place {
                Place::Stack => {
                    let ty = self.ctx.int(size * 8).array(inst.imm().into());
                    let ptr = self.b.alloca(ty, "");
                    ptr.as_inst().expect("an alloca").set_align(align(inst));
                    ptr
                }

                Place::Shared => {
                    let ty = self.ctx.int(size * 8).array(inst.imm().into());
                    self.share(ty, align(inst))
                }

                Place::Scratch(at) => {
                    let at = self.ctx.i64().val(at as u64);
                    self.b.inbounds_gep(i8, self.extra(7), &[at], "")
                }
            };
            self.vals[v.idx()] = Some(ptr);
        }
        self.places = places;

        let mut most = 0;
        self.f.walk(Blk::ENTRY, &mut |v| {
            let inst = self.f.inst(v);
            if inst.op == Op::Compress {
                most = most.max(self.compress_bytes(inst.ty));
            }
        });

        if most > 0 {
            let room = self.b.alloca(i8.array(most.into()), "");
            room.as_inst().expect("an alloca").set_align(64);
            self.room = Some(room);
        }

        Ok(())
    }

    /// Returns the memory of an `alloc`. What an earlier grid point left there is
    /// undefined, which allows LLVM to forget it.
    pub(crate) fn alloc(&self, v: Val) -> Result<Value<'m>> {
        let ptr = self.get(v);
        let place = self.places.iter().find(|(a, _)| *a == v);
        if matches!(place, Some((_, Place::Stack))) {
            self.call(intr::LIFETIME_START, &[ptr.ty()], &[ptr])?;
        }

        Ok(ptr)
    }

    /// Returns the memory that a pointer leads to, seen as elements of a type.
    fn cells(&self, ptr: Val, elem: Scalar) -> Result<Cells<'m>> {
        let from = self.f.inst(ptr);

        if from.op == Op::Alloc {
            let bits = cell(elem) * 8;
            let ty = if bits == elem.bits() {
                self.ty(Ty::scalar(elem))
            } else {
                self.ctx.int(bits)
            };

            return Ok(Cells {
                ptr: self.get(ptr),
                ty,
                bits,
                align: align(from),
                shared: false,
            });
        }

        if !elem.bits().is_power_of_two() {
            return Err(Error::new(format!("buffers cannot hold {elem}")));
        }
        let align = match from.op {
            Op::Param => match self.f.params[from.imm() as usize].kind {
                ParamKind::Ptr { align, .. } => align,
                ParamKind::Scalar { .. } => 1,
            },
            _ => 1,
        };

        Ok(Cells {
            ptr: self.get(ptr),
            ty: self.ty(Ty::scalar(elem)),
            bits: elem.bits(),
            align,
            shared: true,
        })
    }

    /// Returns the address of an element, and its alignment. `always` tells that memory
    /// is accessed there for sure.
    fn address(&self, cells: &Cells<'m>, index: Val, always: bool) -> (Value<'m>, u32) {
        let b = &self.b;
        let fact = self.facts.get(index);
        let mut at = if self.gpu && !cells.shared {
            // The memory of threads and groups has addresses of 32 bits.
            let i32 = self.like(self.get(index).ty(), self.ctx.i32());
            b.int_cast(self.get(index), i32, true, "")
        } else {
            self.wide(index)
        };
        let mut ty = cells.ty;

        if cells.bits < 8 {
            let shift = repeat(at.ty(), (8 / cells.bits).ilog2().into());
            let byte = b.lshr(at, shift, "");
            if let Some(new) = self.fresh(byte, &[at]) {
                new.set_exact(true);
            }
            at = byte;
            ty = self.ctx.i8();
        }

        // A pointer into a buffer has elements on both sides.
        let flags = match (always, fact.smin >= 0) {
            (true, true) => GepFlags::INBOUNDS | GepFlags::NUW,
            (true, false) => GepFlags::INBOUNDS,
            _ => GepFlags::NONE,
        };

        let ptr = b.gep(ty, cells.ptr, &[at], flags, "");
        let align = (cells.bits << fact.trailing().min(16)) / 8;

        (ptr, align.max(1).min(cells.align))
    }

    /// Returns an index with 64 bits.
    fn wide(&self, index: Val) -> Value<'m> {
        let at = self.get(index);
        let i64 = self.ctx.i64();
        if at.ty().scalar() == i64 {
            return at;
        }
        if at.ty().is_vector() {
            // Gathers look for a sign extension.
            return self.b.sext(at, self.like(at.ty(), i64), "");
        }
        if self.facts.get(index).smin < 0 {
            return self.b.sext(at, i64, "");
        }

        let out = self.b.zext(at, i64, "");
        if let Some(new) = self.fresh(out, &[at]) {
            new.set_nneg(true);
        }

        out
    }

    /// Tells LLVM which loops run an access to a buffer independently.
    fn mark(&self, access: Instruction<'m>, cells: &Cells<'m>) {
        if !cells.shared {
            return;
        }

        let groups = match self.around[..] {
            [one] => one,
            _ => {
                let all: Vec<_> = self.around.iter().map(|&g| Some(g)).collect();
                Metadata::node(self.ctx, &all)
            }
        };

        access.set_meta(self.ctx.meta_kind("llvm.access.group"), Some(groups));
    }

    /// Calls an intrinsic that accesses the memory in one of its arguments.
    fn masked(
        &self,
        name: &str,
        types: &[Type<'m>],
        args: &[Value<'m>],
        (at, align): (u32, u32),
        cells: &Cells<'m>,
    ) -> Result<Value<'m>> {
        let out = self.call(name, types, args)?;
        let new = out.as_inst().expect("a call");
        let align = Attr::int(self.ctx, "align", align.into()).map_err(failed)?;
        new.add_attr(At::Param(at), align);
        self.mark(new, cells);

        Ok(out)
    }

    /// Returns the type of a value in memory.
    ///
    /// Vectors of narrow elements are whole bytes in a buffer. An integer has the same
    /// layout as their lanes, which LLVM would read and write one by one.
    fn stored(&self, cells: &Cells<'m>, ty: Ty, plain: bool) -> Result<Type<'m>> {
        if cells.bits >= 8 {
            return Ok(if ty.is_vector() {
                cells.ty.vector(ty.lanes())
            } else {
                cells.ty
            });
        }

        let all = cells.bits * ty.lanes();
        if !plain || !all.is_multiple_of(8) {
            return Err(Error::new("accesses to parts of bytes have to be lowered"));
        }

        Ok(self.ctx.int(all))
    }

    /// Converts between the type of a value and the one that it has in memory.
    fn convert(&self, v: Value<'m>, to: Type<'m>) -> Value<'m> {
        let from = v.ty();
        let ints = from.scalar().is_int() && to.scalar().is_int();

        if ints && from.is_vector() == to.is_vector() {
            self.b.int_cast(v, to, false, "")
        } else {
            self.b.bitcast(v, to, "")
        }
    }

    /// Reads from an address.
    fn read(
        &self,
        cells: &Cells<'m>,
        ty: Type<'m>,
        (ptr, align): (Value<'m>, u32),
    ) -> Instruction<'m> {
        let out = self.b.load(ty, ptr, "").as_inst().expect("a load");
        out.set_align(align);
        self.mark(out, cells);

        out
    }

    pub(crate) fn load(&mut self, inst: &Inst, args: &[Val]) -> Result<Value<'m>> {
        let to = self.ty(inst.ty);
        let lanes = inst.ty.lanes();
        let cells = self.cells(args[0], inst.ty.elem())?;
        let near = self.f.ty(args[1]).is_scalar();
        let mask = args.get(2).map(|&m| self.get(m));
        let from = self.stored(&cells, inst.ty, near && mask.is_none())?;
        let (ptr, align) = self.address(&cells, args[1], near && mask.is_none());

        let out = match mask {
            None if near => {
                let new = self.read(&cells, from, (ptr, align));
                if cells.shared {
                    self.promise(new, inst.flags);
                }

                *new
            }

            Some(mask) if !inst.ty.is_vector() => {
                let before = self.here();
                let exit = self.guard(mask);
                let new = *self.read(&cells, from, (ptr, align));
                let then = self.here();
                self.b.br(exit);

                self.b.at_end(exit);
                let phi = self.b.phi(from, "");
                phi.add_incoming(&[(from.null(), before), (new, then)]);

                *phi
            }

            _ => {
                let mask = mask.unwrap_or_else(|| self.ctx.i1().vector(lanes).ones());
                let name = if near {
                    intr::MASKED_LOAD
                } else {
                    intr::MASKED_GATHER
                };
                let args = [ptr, mask, from.null()];
                self.masked(name, &[from, ptr.ty()], &args, (0, align), &cells)?
            }
        };

        Ok(self.convert(out, to))
    }

    /// Tells LLVM what holds for each number in a buffer.
    fn promise(&self, load: Instruction<'m>, flags: Flags) {
        let empty = Some(Metadata::node(self.ctx, &[]));
        load.set_meta(self.ctx.meta_kind("noundef"), empty);
        if flags.has(Flags::INVARIANT) {
            load.set_meta(self.ctx.meta_kind("invariant.load"), empty);
        }
    }

    /// Goes on in a block that runs only if a condition holds. Returns the one after it.
    fn guard(&mut self, cond: Value<'m>) -> Block<'m> {
        let then = self.kernel.append_block("");
        let exit = self.kernel.append_block("");
        self.b.cond_br(cond, then, exit);
        self.b.at_end(then);

        exit
    }

    pub(crate) fn store(&mut self, inst: &Inst, args: &[Val]) -> Result<()> {
        let ty = self.f.ty(args[2]);
        let cells = self.cells(args[0], ty.elem())?;
        let near = self.f.ty(args[1]).is_scalar();
        let mask = (inst.op == Op::StoreMask).then(|| self.get(args[3]));
        let to = self.stored(&cells, ty, near && mask.is_none())?;
        let (ptr, align) = self.address(&cells, args[1], near && mask.is_none());
        let v = self.convert(self.get(args[2]), to);

        if near && (mask.is_none() || !ty.is_vector()) {
            let exit = mask.map(|mask| self.guard(mask));
            let new = self.b.store(v, ptr);
            new.set_align(align);
            self.mark(new, &cells);

            if let Some(exit) = exit {
                self.b.br(exit);
                self.b.at_end(exit);
            }
            return Ok(());
        }

        let mask = mask.unwrap_or_else(|| self.ctx.i1().vector(ty.lanes()).ones());
        let name = if near {
            intr::MASKED_STORE
        } else {
            intr::MASKED_SCATTER
        };
        self.masked(name, &[to, ptr.ty()], &[v, ptr, mask], (1, align), &cells)?;

        Ok(())
    }

    /// Changes elements atomically, one after another.
    ///
    /// Nothing else is ordered by it, since grid points share only what atomics change.
    pub(crate) fn atomic(&mut self, inst: &Inst, args: &[Val]) -> Result<Value<'m>> {
        let elem = inst.ty.elem();
        let cells = self.cells(args[0], elem)?;
        if cells.bits != elem.bits() || cells.bits < 8 || elem == Scalar::BF16 {
            return Err(Error::new(format!("no atomic operation on {elem}")));
        }
        if cells.align < cells.bits / 8 {
            return Err(Error::new("atomic operations need aligned elements"));
        }

        let near = self.f.ty(args[1]).is_scalar();
        let (first, _) = self.address(&cells, args[1], true);
        let vals: Vec<Value> = args[2..].iter().map(|&a| self.get(a)).collect();
        let mut out = self.ty(inst.ty).poison();

        for k in 0..inst.ty.lanes() {
            let ptr = if near {
                self.b.inbounds_gep(cells.ty, first, &[self.index(k)], "")
            } else {
                self.lane(first, k)
            };
            let one: Vec<Value> = vals.iter().map(|&v| self.lane(v, k)).collect();

            let old = if inst.op == Op::Cas {
                self.exchange(cells.shared, ptr, one[0], one[1]).0
            } else {
                self.combine(inst, cells.shared, ptr, one[0])?
            };
            out = if inst.ty.is_vector() {
                self.b.insert_elem(out, old, self.index(k), "")
            } else {
                old
            };
        }

        Ok(out)
    }

    /// Replaces an element that has the bits of `old`. Returns the bits that it had, and
    /// whether it was replaced.
    fn exchange(
        &self,
        shared: bool,
        ptr: Value<'m>,
        old: Value<'m>,
        new: Value<'m>,
    ) -> (Value<'m>, Value<'m>) {
        let ty = old.ty();
        let bits = match ty.kind() {
            TypeKind::Half => self.ctx.i16(),
            TypeKind::Float => self.ctx.i32(),
            TypeKind::Double => self.ctx.i64(),
            _ => ty,
        };

        let [old, new] = [old, new].map(|v| self.convert(v, bits));
        let order = (Ordering::Monotonic, Ordering::Monotonic);
        let pair = self.b.cmpxchg(ptr, old, new, order, self.scope(shared));
        let was = self.b.extract(*pair, 0, "");

        (self.convert(was, ty), self.b.extract(*pair, 1, ""))
    }

    /// Combines one element with a value, and returns the old one.
    fn combine(
        &mut self,
        inst: &Inst,
        shared: bool,
        ptr: Value<'m>,
        v: Value<'m>,
    ) -> Result<Value<'m>> {
        let op = match inst.monoid() {
            Op::Select => RmwOp::Xchg,
            Op::Add => RmwOp::Add,
            Op::And => RmwOp::And,
            Op::Or => RmwOp::Or,
            Op::Xor => RmwOp::Xor,
            Op::UMin => RmwOp::UMin,
            Op::UMax => RmwOp::UMax,
            Op::SMin => RmwOp::Min,
            Op::SMax => RmwOp::Max,
            Op::FAdd => RmwOp::FAdd,
            Op::FMin => RmwOp::FMinimumNum,
            Op::FMax => RmwOp::FMaximumNum,
            _ => return self.combine_loop(inst, shared, ptr, v),
        };
        let scope = self.scope(shared);
        let out = (self.b).atomic_rmw(op, ptr, v, Ordering::Monotonic, scope);
        if self.gpu {
            self.simple(out);
        }

        Ok(*out)
    }

    /// Combines through an operation that has no atomic form, until nothing else changed
    /// the element in between.
    fn combine_loop(
        &mut self,
        inst: &Inst,
        shared: bool,
        ptr: Value<'m>,
        v: Value<'m>,
    ) -> Result<Value<'m>> {
        let ty = v.ty();
        let first = self.b.load(ty, ptr, "");
        let load = first.as_inst().expect("a load");
        load.set_ordering(Ordering::Monotonic);
        load.set_sync_scope(self.scope(shared));
        load.set_align(inst.ty.elem().bits() / 8);

        let before = self.here();
        let body = self.kernel.append_block("");
        let exit = self.kernel.append_block("");
        self.b.br(body);

        self.b.at_end(body);
        let old = self.b.phi(ty, "");
        let one = Inst::new(inst.monoid(), Ty::VOID, &[]);
        let new = if ty.is_int() {
            self.integer(&one, &[*old, v])?
        } else {
            self.float(&one, &[*old, v])?
        };
        let (was, done) = self.exchange(shared, ptr, *old, new);
        old.add_incoming(&[(first, before), (was, body)]);
        self.b.cond_br(done, exit, body);

        self.b.at_end(exit);

        Ok(was)
    }
}
