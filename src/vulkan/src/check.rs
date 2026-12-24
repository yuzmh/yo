//! What a kernel must not contain.
//!
//! A module with something that the device lacks has undefined behavior, so that a
//! kernel is compared with the capabilities before any of it is translated.

use yo_device::{Error, Result};
use yo_yl::{Blk, Class as Kind, Func, Inst, Op, Scalar, Val};

use crate::emit::{Target, is_ptr};

/// Returns an error for anything that the device or this backend lacks.
pub(crate) fn check(f: &Func, target: &Target) -> Result<()> {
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

    let (least, most) = caps.subgroups;
    let exists = f.subgroup.is_power_of_two() && (least..=most).contains(&f.subgroup);

    if f.subgroup != 0 && !exists {
        return lacks(&format!("subgroups of {} threads", f.subgroup));
    }

    if let Some(p) = f.params.iter().find(|p| !is_ptr(p) && !known(p.elem)) {
        return lacks(&format!("{} numbers", p.elem));
    }

    let mut out = Ok(());

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        let args = f.args(v);

        if out.is_ok() {
            out = check_inst(f, target, inst, args, &known)
                .map_err(|e| Error::new(format!("{}: unsupported: {e}", f.name)));
        }
    });
    out?;

    Ok(())
}

/// Returns an error for one instruction. `known` tells whether registers hold a type.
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

    let lowered = matches!(
        op,
        Op::Pdep | Op::Pext | Op::ClMul | Op::ClMulHi | Op::SDot2 | Op::Lookup | Op::Compress
    );

    if lowered {
        return Err(format!("{op:?}, which has to be lowered"));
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

    let atomic = matches!(op, Op::Atomic | Op::Cas);
    let bits = data.bits();

    if base == Op::Param {
        // Atomics replace the word around a small element, other accesses do not.
        let fits = if atomic {
            bits.is_power_of_two()
        } else {
            matches!(bits, 8 | 16 | 32 | 64)
        };

        if !fits {
            return Err(format!("{data} in buffers"));
        }

        let lacking = if atomic { !caps.i64 } else { !caps.small_ints };

        if bits < 32 && lacking {
            return Err(format!("{data} in memory"));
        }
    }

    if atomic && bits > 32 && !(bits == 64 && target.atomic_i64) {
        return Err(format!("atomics on {data}"));
    }

    Ok(())
}
