//! The Python interface of Yo.
//!
//! It converts objects and errors. The language is in `yo-lang`, and all else in `yo`.
//!
//! This is the module `yothon._yo`. The package `yothon` next to it, in `python/yothon`, gives
//! its parts their public names: `yothon` has devices, arrays and tuning, and `yothon.lang`
//! the language of kernels.
//!
//! - A `Kernel` runs its Python function to compile it. The function gets `Value`s and
//!   `Pointer`s, and each operation on them adds to the `Trace` of the thread.
//! - Yolang has no signs, so `DType` has them.
//! - An `Array` holds memory of a device.

mod array;
mod dev;
mod dtype;
mod elem;
mod flow;
mod fun;
mod generic;
mod host;
mod kernel;
mod lang;
mod launch;
mod math;
mod mem;
mod param;
mod trace;
mod tune;
mod val;
mod variant;

#[cfg(panic = "abort")]
compile_error!("a panic would end Python: build with the profile `python`, not with `release`");

#[pyo3::pymodule]
mod _yo {
    use pyo3::{prelude::*, types::PyTuple};
    use yo_lang::Kind;

    #[pymodule_export]
    use crate::{
        array::Array,
        dev::{Device, Error, device},
        dtype::DType,
        elem::Vector,
        flow::{Loop, Undefined, and_, choose_, for_, get_, if_, not_, or_, while_},
        fun::{
            abs, abs_diff, acos, add_carry, add_sat, asin, atan, atan2, avg_ceil, avg_floor,
            bitrev, bswap, cbrt, ceil, clmul, clz, compress, copysign, cos, cosh, cospi, ctz, dot2,
            dot4, erf, exp, exp2, expand, expm1, floor, fma, fshl, gelu, hypot, log, log1p, log2,
            lookup, max, min, mix, mul_wide, mulhi, normal, pdep, pext, philox, popcnt, pow, quot,
            rem, rotl, round, round_shift, rsqrt, select, shuffle, sigmoid, sin, sinh, sinpi,
            softplus, sort, sqrt, sub_borrow, sub_sat, tan, tanh, trunc, uniform,
        },
        generic::_helper,
        kernel::{Kernel, kernel},
        lang::{
            assume, atomic_add, atomic_and, atomic_cas, atomic_exchange, atomic_max, atomic_min,
            atomic_or, atomic_xor, barrier, bitcast, broadcast_to, cast, grid, group, group_id,
            iota, load, loop_, private, range, reduce, scan, shared, splat, store, sub_id,
            sub_reduce, sub_scan, thread_id, thread_range, vec,
        },
        launch::Launcher,
        math::{_pick, choose, concatenate, split, stack},
        mem::Pointer,
        param::{Contract, ptr, scalar},
        trace::Untraceable,
        tune::{Tuned, tune},
        val::Value,
        variant::{Compiled, Stats},
    };

    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add("const", Contract(Kind::Const))?;
        for (name, dtype) in yo::DType::ALL {
            module.add(name, DType::from(dtype))?;
        }

        for (name, dtypes) in yo::DType::GROUPS {
            module.add(
                name,
                PyTuple::new(module.py(), dtypes.iter().map(|&t| DType::from(t)))?,
            )?;
        }

        Ok(())
    }
}
