//! The native CPU backend of Yo.
//!
//! [`Cpu`] compiles kernels with LLVM for the processor that it runs on, and spreads the
//! points of a grid over threads.
//!
//! ```
//! use yo_cpu::Cpu;
//! use yo_device::{Device, Level};
//! use yo_yl::{Access, Builder, Op, Param, Scalar, Ty};
//!
//! let mut b = Builder::new("double");
//! let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
//! let i = b.group_id(0);
//! let v = b.load(Ty::I32, x, i);
//! let w = b.binary(Op::Add, v, v);
//! b.store(x, i, w);
//!
//! let cpu = Cpu::with_cache(None, Level::Balanced)?;
//! let code = cpu.compile(&b.finish())?;
//! let mem = cpu.alloc(4)?;
//! cpu.write(mem, 0, &21i32.to_ne_bytes())?;
//! cpu.launch(&*code, [1, 1, 1], &[mem.addr])?;
//!
//! let mut out = [0; 4];
//! cpu.read(mem, 0, &mut out)?;
//! assert_eq!(i32::from_ne_bytes(out), 42);
//! cpu.free(mem);
//! # Ok::<_, yo_device::Error>(())
//! ```

mod cache;
mod cpu;
mod half;
mod jit;
mod pool;

pub use cpu::Cpu;
