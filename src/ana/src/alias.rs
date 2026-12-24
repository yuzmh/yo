//! Whether two pointers lead to the same memory.

use yo_yl::{Func, Op, ParamKind, Val};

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

    // Two allocations differ, and nothing else leads to one.
    if is_unique(f, p) || is_unique(f, q) {
        Alias::No
    } else {
        Alias::May
    }
}

/// Returns whether no other pointer leads to the same memory.
fn is_unique(f: &Func, ptr: Val) -> bool {
    let inst = f.inst(ptr);

    match inst.op {
        Op::Alloc => true,
        Op::Param => matches!(
            f.params[inst.imm() as usize].kind,
            ParamKind::Ptr { noalias: true, .. }
        ),
        _ => false,
    }
}
