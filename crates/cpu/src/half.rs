//! Conversions of half precision for processors without instructions for them.
//!
//! LLVM calls functions of the library of the C compiler for them, which many systems do
//! not have where a program could find it. So kernels get these.

use llvr::{
    LLJIT,
    orc::{SymbolFlags, Unit},
};
use yo_yl::Scalar;

/// How a function takes and returns a half: in the low bits of a register for numbers.
#[cfg(not(target_arch = "powerpc64"))]
type Half = f32;

/// How a function takes and returns a half: as an integer.
#[cfg(target_arch = "powerpc64")]
type Half = u64;

fn pack(bits: u16) -> Half {
    // A number in a longer register of RISC-V has ones above it. Others ignore them.
    #[cfg(not(target_arch = "powerpc64"))]
    return f32::from_bits(0xFFFF_0000 | u32::from(bits));

    #[cfg(target_arch = "powerpc64")]
    return bits.into();
}

fn unpack(v: Half) -> u16 {
    #[cfg(not(target_arch = "powerpc64"))]
    return v.to_bits() as u16;

    #[cfg(target_arch = "powerpc64")]
    return v as u16;
}

extern "C" fn extend(v: Half) -> f32 {
    Scalar::F16.real(unpack(v).into()) as f32
}

extern "C" fn round(v: f32) -> Half {
    round_double(v.into())
}

extern "C" fn round_double(v: f64) -> Half {
    pack(Scalar::F16.round(v) as u16)
}

/// Defines the functions under the names that LLVM calls.
pub(crate) fn unit(jit: &LLJIT) -> Unit<'_> {
    let all = [
        ("__extendhfsf2", extend as *const ()),
        ("__truncsfhf2", round as *const ()),
        ("__truncdfhf2", round_double as *const ()),
    ];
    let flags = SymbolFlags::EXPORTED | SymbolFlags::CALLABLE;
    let symbols = all
        .map(|(name, f)| (jit.mangle(name), f.expose_provenance() as u64, flags))
        .into();

    Unit::absolute(jit, symbols)
}
