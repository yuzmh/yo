//! How a kernel uses memory.

use yo_yl::{Access, Blk, Class, Func, Op, ParamKind, Val};

/// How two pointers relate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Alias {
    /// They are the same.
    Must,
    /// They may lead to the same memory.
    May,
    /// They never lead to the same memory.
    No,
}

/// Relates two pointers. Accesses that only read do not matter here.
pub fn alias(f: &Func, p: Val, q: Val) -> Alias {
    if p == q {
        return Alias::Must;
    }
    let unique = |v: Val| match f.inst(v).op {
        Op::Alloc => true,
        Op::Param => matches!(
            f.params[f.inst(v).imm() as usize].kind,
            ParamKind::Ptr { noalias: true, .. }
        ),
        _ => false,
    };

    // Two allocations differ, and nothing else leads to one.
    if unique(p) || unique(q) {
        Alias::No
    } else {
        Alias::May
    }
}

/// Returns how the kernel really uses each parameter. Numbers and unused pointers
/// have `None`.
pub fn access(f: &Func) -> Vec<Option<Access>> {
    let mut out = vec![None; f.params.len()];
    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        if inst.op == Op::Barrier || !inst.op.has(Class::READ) && !inst.op.has(Class::WRITE) {
            return;
        }
        let Some(&ptr) = f.args(v).first() else {
            return;
        };
        if f.inst(ptr).op != Op::Param {
            return;
        }
        let slot = &mut out[f.inst(ptr).imm() as usize];
        let new = match (inst.op.has(Class::READ), inst.op.has(Class::WRITE)) {
            (true, false) => Access::Read,
            (false, _) => Access::Write,
            _ => Access::ReadWrite,
        };
        *slot = match *slot {
            None => Some(new),
            Some(old) if old == new => Some(old),
            _ => Some(Access::ReadWrite),
        };
    });

    out
}
