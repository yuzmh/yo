//! Runs translated kernels, with and without the passes of LLVM.

#![allow(dead_code, reason = "each test uses a part of this")]

use llvr::{
    Context, LLJIT, PassOpts, Pipeline, SafeModule, Target, TargetMachine, Verify,
};
use yo_llvm::{ENTRY, Entry, scratch, translate};
use yo_yl::{Arg, Func, Machine, verify};

/// Pipelines that every kernel goes through.
pub const LEVELS: [&str; 2] = ["default<O0>", "default<O3>"];

/// Returns the LLVM code of a kernel, which is verified.
pub fn text(f: &Func) -> String {
    let ctx = Context::new();
    let module = translate(&ctx, f, "").unwrap_or_else(|e| panic!("{e}\n{f}"));
    module
        .verify()
        .unwrap_or_else(|e| panic!("{e}\n{f}\n{module}"));

    module.to_string()
}

/// Memory with the alignment that devices give.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

/// Runs a kernel on copies of buffers, and returns what they hold after it. Numbers come
/// after the buffers.
pub fn run(f: &Func, passes: &str, grid: [u32; 3], mem: &[Vec<u8>], rest: &[u64]) -> Vec<Vec<u8>> {
    verify(f).unwrap_or_else(|e| panic!("{e}\n{f}"));
    text(f);

    let module = SafeModule::new(Context::new(), |ctx| {
        let machine = TargetMachine::host()?;
        let features = &Target::host_features();
        let mut module = translate(ctx, f, features).unwrap();
        module.set_triple(&machine.triple());
        machine.layout().apply(&mut module);
        Pipeline::from(passes).run(&mut module, Some(&machine), &PassOpts::new())?;
        module.verify()?;

        Ok(module)
    });
    let jit = LLJIT::new().unwrap();
    jit.main().add_module(module.unwrap()).unwrap();
    let entry = jit.get::<Entry>(ENTRY).unwrap();

    let lines = |bytes: usize| vec![Line([0; 64]); bytes.div_ceil(64) + 1];
    let mut bufs: Vec<Vec<Line>> = mem.iter().map(|m| lines(m.len())).collect();
    let mut args = Vec::new();
    for (buf, m) in bufs.iter_mut().zip(mem) {
        let ptr = buf.as_mut_ptr().cast::<u8>();
        // SAFETY: the buffer has at least as many bytes.
        unsafe { ptr.copy_from_nonoverlapping(m.as_ptr(), m.len()) };
        args.push(ptr.expose_provenance() as u64);
    }
    args.extend(rest);

    let mut own = lines(scratch(f));
    for z in 0..grid[2] {
        for y in 0..grid[1] {
            // SAFETY: the arguments fit the kernel, which the tests keep within bounds.
            unsafe {
                entry(
                    args.as_ptr(),
                    &grid,
                    0,
                    grid[0],
                    y,
                    z,
                    own.as_mut_ptr().cast(),
                )
            };
        }
    }

    (bufs.iter().zip(mem))
        .map(|(buf, m)| {
            let bytes: Vec<u8> = buf.iter().flat_map(|l| l.0).collect();
            bytes[..m.len()].to_vec()
        })
        .collect()
}

/// Checks a kernel against the interpreter.
pub fn compare(f: &Func, grid: [u32; 3], mem: &[Vec<u8>], rest: &[u64]) {
    let mut args: Vec<Arg> = (0..mem.len()).map(|k| Arg::Mem(k, 0)).collect();
    args.extend(rest.iter().map(|&bits| Arg::Bits(bits)));
    let mut machine = Machine::new(mem.to_vec());
    machine
        .run(f, grid, &args)
        .unwrap_or_else(|e| panic!("{e}\n{f}"));

    for passes in LEVELS {
        let got = run(f, passes, grid, mem, rest);
        assert!(got == machine.mem, "{passes}\n{f}\n{}", text(f));
    }
}

/// Returns bytes that look random.
pub fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;

    (0..n)
        .map(|_| {
            x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(99);
            (x >> 33) as u8
        })
        .collect()
}
