//! What operations cost.

use yo_yl::{Class, Op};

/// Returns the relative cost of an operation on each element, where an addition
/// costs 1. The numbers follow throughput on recent CPUs and GPUs.
pub fn cost(op: Op) -> u32 {
    match op {
        op if op.has(Class::FREE) => 0,
        Op::Splat | Op::Reshape | Op::Broadcast | Op::Bitcast | Op::GroupId | Op::Grid => 0,
        Op::Mul | Op::MulHiU | Op::MulHiS => 3,
        Op::UDiv | Op::SDiv | Op::URem | Op::SRem => 24,
        Op::FDiv | Op::Sqrt => 8,
        Op::Exp | Op::Exp2 | Op::Log | Op::Log2 | Op::Sin | Op::Cos | Op::Tanh => 20,
        Op::Pow => 45,
        Op::SAddSat | Op::SSubSat | Op::UAddSat | Op::USubSat => 2,
        Op::Pdep | Op::Pext | Op::ClMul | Op::ClMulHi => 4,
        Op::UDot4 | Op::SDot4 | Op::USDot4 | Op::SDot2 => 3,
        Op::Lookup => 2,
        Op::Compress => 6,
        Op::Popcnt | Op::Clz | Op::Ctz | Op::BitRev | Op::Fshl => 2,
        Op::FToS | Op::FToU => 2,
        op if op.has(Class::READ) => 4,
        _ => 1,
    }
}
