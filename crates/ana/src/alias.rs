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

    // Nothing else leads to an allocation. A pointer to memory of the kernel that is chosen
    // while it runs may be any parameter.
    let is_alloc = |v: Val| f.inst(v).op == Op::Alloc;
    let is_param = |v: Val| f.inst(v).op == Op::Param;
    let differ = is_param(p) && is_param(q) && (is_noalias(f, p) || is_noalias(f, q));

    if is_alloc(p) || is_alloc(q) || differ {
        Alias::No
    } else {
        Alias::May
    }
}

/// Returns whether no other parameter leads to the same memory.
fn is_noalias(f: &Func, param: Val) -> bool {
    matches!(
        f.params[f.inst(param).imm() as usize].kind,
        ParamKind::Ptr { noalias: true, .. }
    )
}
