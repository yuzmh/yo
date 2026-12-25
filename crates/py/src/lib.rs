//! The Python interface of Yo.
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

    use crate::param::Kind;
    #[pymodule_export]
    use crate::{
        array::Array,
        dev::{Device, Error, device},
        dtype::DType,
        elem::Vector,
        flow::{Loop, Undefined, and_, choose_, for_, get_, if_, not_, or_, while_},
        fun::{
            abs_diff, acos, add_carry, asin, atan, atan2, avg_ceil, avg_floor, bswap, cbrt, clmul,
            compress, cosh, cospi, dot2, dot4, erf, expand, expm1, gelu, hypot, log1p, lookup, mix,
            mul_wide, normal, pdep, pext, philox, round_shift, rsqrt, shuffle, sigmoid, sinh,
            sinpi, softplus, sort, sub_borrow, tan, uniform,
        },
        generic::_helper,
        kernel::{Kernel, kernel},
        lang::{
            abs, add_sat, assume, atomic_add, atomic_and, atomic_cas, atomic_exchange, atomic_max,
            atomic_min, atomic_or, atomic_xor, barrier, bitcast, bitreverse, broadcast_to, cast,
            ceil, clz, copysign, cos, ctz, exp, exp2, floor, fma, fshl, grid, group, group_id,
            iota, load, log, log2, loop_, maximum, minimum, mulhi, popcount, pow, private, quot,
            range, reduce, rem, rotl, round, scan, select, shared, sin, splat, sqrt, store, sub_id,
            sub_reduce, sub_sat, sub_scan, tanh, thread_id, thread_range, trunc, vector,
        },
        launch::Launcher,
        math::{_concatenate, _stack},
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
        for (name, dtype) in DType::ALL {
            module.add(name, dtype)?;
        }

        for (name, dtypes) in DType::groups() {
            module.add(name, PyTuple::new(module.py(), dtypes)?)?;
        }

        Ok(())
    }
}
