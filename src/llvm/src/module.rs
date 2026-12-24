//! The module around the body of a kernel.
//!
//! A kernel becomes two functions. The first has a real parameter for each one of the
//! kernel, since only parameters can tell LLVM that memory does not overlap, is aligned
//! or is only read. It loops over a part of a row of the grid, so that LLVM can compute
//! several points at once if the kernel has no vectors of its own. The second, [`ENTRY`],
//! has the same signature for every kernel and unpacks the arguments.

use llvr::{At, Attr, Builder, Context, Function, Linkage, Module, Type, Value, ir};
use yo_ana::Facts;
use yo_device::{Error, Result};
use yo_yl::{Blk, Class, Flags, Func, Op, ParamKind, Scalar, Ty, Val};

use crate::body::Body;

/// The name of the public function of every module.
pub const ENTRY: &str = "yo_entry";

/// The type of [`ENTRY`]: the word of each argument, the grid, the first `x` and the
/// one after the last, `y`, `z`, and the scratch memory.
///
/// # Contract
///
/// The first `x` is below the last. The grid has at least one point, and at most
/// `i32::MAX` in each dimension. Scratch memory has [`scratch`] bytes, is aligned to
/// 64 bytes, and nothing else uses it during the call.
pub type Entry = unsafe extern "C" fn(*const u64, *const [u32; 3], u32, u32, u32, u32, *mut u8);

/// Changes with the source of this crate, so that stored code is not used with another
/// version of the translation.
pub const VERSION: u64 = hash(
    include_bytes!("body.rs"),
    hash(include_bytes!("module.rs"), 0),
);

/// The most bytes of private memory that a kernel has on its stack.
const STACK: usize = 16 << 10;

const fn hash(bytes: &[u8], seed: u64) -> u64 {
    let mut out = seed ^ 0xCBF2_9CE4_8422_2325;
    let mut k = 0;
    while k < bytes.len() {
        out = (out ^ bytes[k] as u64).wrapping_mul(0x100_0000_01B3);
        k += 1;
    }

    out
}

/// Where the memory of an `alloc` is.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    Stack,
    /// At a byte offset in the scratch memory.
    Scratch(usize),
}

/// Returns the bytes that one element of private memory takes. Nothing else sees this
/// memory, so narrow elements are not packed.
pub(crate) fn cell(elem: Scalar) -> u32 {
    elem.bits().next_power_of_two().max(8) / 8
}

/// Finds a place for each `alloc`, and returns the size of the scratch memory.
pub(crate) fn places(f: &Func) -> (Vec<(Val, Place)>, usize) {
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

/// Returns the bytes of scratch memory that [`ENTRY`] needs for a kernel.
pub fn scratch(f: &Func) -> usize {
    places(f).1
}

pub(crate) fn failed(e: llvr::Error) -> Error {
    Error::new(format!("LLVM: {e}"))
}

/// Translates a kernel without tiles, for groups of one thread.
///
/// The module has neither a triple nor a data layout. The result is only correct for
/// targets that put the lowest byte first.
pub fn translate<'c>(ctx: &'c Context, f: &Func) -> Result<Module<'c>> {
    supported(f)?;

    let facts = Facts::new(f);
    let module = with_groups(ctx, f)?;
    let kernel = declare(ctx, &module, f, &facts)?;

    Body::new(ctx, &module, f, &facts, kernel)?.run()?;
    entry(ctx, &module, f, kernel)?;

    Ok(module)
}

/// Checks what the types and the head of a kernel ask for.
fn supported(f: &Func) -> Result<()> {
    if f.threads != 1 || f.subgroup > 1 {
        return Err(Error::new("a group on a CPU has one thread"));
    }

    let mut wrong = None;
    f.walk(Blk::ENTRY, &mut |v| {
        let mut types = (f.args(v).iter().map(|&a| f.ty(a))).chain([f.ty(v)]);
        if types.any(|t| t.is_tile() || t.is_scalable()) {
            wrong = Some(v);
        }
    });

    match wrong {
        Some(v) => Err(Error::new(format!(
            "%{}: LLVM code has only vectors of fixed length",
            v.0
        ))),
        None => Ok(()),
    }
}

/// Returns a module with an access group for the grid and one for each parallel loop,
/// in the metadata `yo.groups`.
///
/// Groups have to be distinct nodes, which only the textual form can create.
fn with_groups<'c>(ctx: &'c Context, f: &Func) -> Result<Module<'c>> {
    let mut count = 1;
    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        count += usize::from(inst.op == Op::Loop && inst.flags.has(Flags::PARALLEL));
    });

    let names: Vec<String> = (0..count).map(|k| format!("!{k}")).collect();
    let mut text = format!("!yo.groups = !{{{}}}\n", names.join(", "));
    for name in names {
        text += &format!("{name} = distinct !{{}}\n");
    }

    ir::parse(ctx, &text).map_err(failed)
}

/// Returns the LLVM type of a value. The arithmetic of bfloat16 is lowered, and what
/// remains is 16 bits that move.
pub(crate) fn type_of<'c>(ctx: &'c Context, ty: Ty) -> Type<'c> {
    let elem = match ty.elem() {
        Scalar::VOID => return ctx.void(),
        Scalar::F16 => ctx.f16(),
        Scalar::BF16 => ctx.i16(),
        Scalar::F32 => ctx.f32(),
        Scalar::F64 => ctx.f64(),
        e if e.is_int() => ctx.int(e.bits()),
        _ => ctx.ptr(0),
    };

    if ty.is_vector() {
        elem.vector(ty.lanes())
    } else {
        elem
    }
}

/// Declares the function with the parameters of the kernel. After them come the first
/// `x` and the one after the last, `y`, `z`, the extents of the grid, and scratch memory.
fn declare<'m>(
    ctx: &'m Context,
    module: &'m Module<'_>,
    f: &Func,
    facts: &Facts,
) -> Result<Function<'m>> {
    let i32 = ctx.i32();
    let mut types: Vec<Type> = (0..f.params.len() as u32)
        .map(|k| type_of(ctx, f.ty(Val(k))))
        .collect();
    types.extend([i32; 7]);
    types.push(ctx.ptr(0));

    let out = module.add_func("kernel", ctx.void().func(&types, false));
    out.set_linkage(Linkage::Internal);
    // Inlined into the entry, parameters would lose what their attributes say.
    let mut flags = vec!["noinline", "nounwind", "nofree", "norecurse"];
    if (0..f.len() as u32).all(|v| f.inst(Val(v)).op != Op::Repeat) {
        flags.extend(["willreturn", "mustprogress"]);
    }
    for flag in flags {
        out.set_flag(flag).map_err(failed)?;
    }

    let used = accesses(f);
    for (k, param) in f.params.iter().enumerate() {
        let mut attrs = vec![Attr::flag(ctx, "noundef")];

        match param.kind {
            ParamKind::Ptr { noalias, align, .. } => {
                attrs.push(Attr::flag(ctx, "nonnull"));
                attrs.push(Attr::int(ctx, "align", align.into()));
                if noalias {
                    attrs.push(Attr::flag(ctx, "noalias"));
                }
                let how = match used[k] {
                    (false, false) => Some("readnone"),
                    (true, false) => Some("readonly"),
                    (false, true) => Some("writeonly"),
                    (true, true) => None,
                };
                attrs.extend(how.map(|how| Attr::flag(ctx, how)));
            }

            ParamKind::Scalar { .. } if param.elem.is_int() => {
                let fact = facts.get(Val(k as u32));
                attrs.extend(range(ctx, param.elem, fact.smin, fact.smax));
            }

            ParamKind::Scalar { .. } => {}
        }

        for attr in attrs {
            out.add_attr(At::Param(k as u32), attr.map_err(failed)?);
        }
    }

    let first = f.params.len() as u32;
    for k in 0..7 {
        let min = i64::from(k == 1 || k >= 4);
        let attrs = [
            Some(Attr::flag(ctx, "noundef")),
            range(ctx, Scalar::I32, min, i32::MAX.into()),
        ];
        for attr in attrs.into_iter().flatten() {
            out.add_attr(At::Param(first + k), attr.map_err(failed)?);
        }
    }
    for attr in [
        Attr::flag(ctx, "noundef"),
        Attr::flag(ctx, "noalias"),
        Attr::int(ctx, "align", 64),
    ] {
        out.add_attr(At::Param(first + 7), attr.map_err(failed)?);
    }

    Ok(out)
}

/// Returns for each parameter whether the kernel reads and writes the memory behind it.
fn accesses(f: &Func) -> Vec<(bool, bool)> {
    let mut out = vec![(false, false); f.params.len()];
    f.walk(Blk::ENTRY, &mut |v| {
        let op = f.inst(v).op;
        let Some(&ptr) = f.args(v).first() else {
            return;
        };

        let base = f.inst(ptr);
        if base.op == Op::Param {
            let (read, write) = &mut out[base.imm() as usize];
            *read |= op.has(Class::READ);
            *write |= op.has(Class::WRITE);
        }
    });

    out
}

/// Returns the attribute for integers between two values with sign, unless that is all
/// of them.
fn range<'c>(ctx: &'c Context, elem: Scalar, min: i64, max: i64) -> Option<llvr::Result<Attr<'c>>> {
    let lower = min as u64 & elem.mask();
    let upper = (max as u64).wrapping_add(1) & elem.mask();

    (lower != upper).then(|| Attr::range(ctx, elem.bits(), &[lower], &[upper]))
}

/// Defines [`ENTRY`].
fn entry<'m>(
    ctx: &'m Context,
    module: &'m Module<'_>,
    f: &Func,
    kernel: Function<'m>,
) -> Result<()> {
    let (i32, i64, ptr) = (ctx.i32(), ctx.i64(), ctx.ptr(0));
    let ty = ctx.void().func(&[ptr, ptr, i32, i32, i32, i32, ptr], false);
    let func = module.add_func(ENTRY, ty);
    func.set_flag("nounwind").map_err(failed)?;

    let mut b = Builder::new(module);
    b.at_end(func.append_block(""));
    let given: Vec<Value> = func.params().collect();
    let mut args = Vec::new();

    for (k, param) in f.params.iter().enumerate() {
        let slot = b.inbounds_gep(i64, given[0], &[i64.val(k as u64)], "");
        if matches!(param.kind, ParamKind::Ptr { .. }) {
            args.push(b.load(ptr, slot, ""));
            continue;
        }

        let to = type_of(ctx, Ty::scalar(param.elem));
        let word = b.load(i64, slot, "");
        word.as_inst().expect("a load").set_align(8);
        let bits = match param.elem.bits() {
            64 => word,
            n => b.trunc(word, ctx.int(n), ""),
        };
        args.push(if to.is_int() {
            bits
        } else {
            b.bitcast(bits, to, "")
        });
    }

    args.extend(&given[2..6]);
    for k in 0..3 {
        let slot = b.inbounds_gep(i32, given[1], &[i64.val(k)], "");
        args.push(b.load(i32, slot, ""));
    }
    args.push(given[6]);

    b.call(kernel, &args, "");
    b.ret_void();

    Ok(())
}
