//! Runs kernels on the device and in the interpreter.

use std::{
    any::Any,
    env,
    io::Write,
    process::{Command, Stdio},
    sync::LazyLock,
};

use yo_device::{Code, Device, Mem};
use yo_opt::{Level, optimize};
use yo_vulkan::{Kernel, Vulkan, devices};
use yo_yl::{Arg, Func, Machine, Scalar, verify};

/// Returns the place of the device for tests, or `None` if there is none.
///
/// Shaders use plain addresses. A wrong one resets a real GPU, which ends the desktop, but
/// a driver in software only ends the test. So a real GPU takes part only if `YO_GPU` is
/// set.
pub fn place() -> Option<usize> {
    if env::var_os("YO_GPU").is_some() {
        return Some(0);
    }

    let names = devices().unwrap_or_default();

    names.iter().position(|name| name.contains("llvmpipe"))
}

/// Returns the device of all tests, or tells that there is none.
pub fn device() -> Option<&'static Vulkan> {
    static DEVICE: LazyLock<Option<Vulkan>> = LazyLock::new(|| {
        let Some(place) = place() else {
            println!("skipped, as there is no driver in software, and YO_GPU is not set");
            return None;
        };

        Some(Vulkan::open(place).expect("the device is listed"))
    });

    DEVICE.as_ref()
}

/// How kernels are compiled for a comparison.
pub const LEVELS: [Level; 2] = [Level::None, Level::Balanced];

/// Whether the groups of the device are too small for the tiles of a kernel. Subgroups of
/// 32 threads hold all tiles of these tests.
#[allow(dead_code, reason = "not every test file uses it")]
pub fn is_too_large(device: &Vulkan, f: &Func) -> bool {
    let caps = device.caps();
    let lacks = |e: yo_device::Error| e.0.contains("too large for a group");

    caps.subgroups.1 < 32
        && LEVELS
            .iter()
            .any(|&l| optimize(f, caps, l).is_err_and(lacks))
}

/// Returns a number with zero in place of one below the normal range, as devices compute
/// that do not keep those.
#[allow(dead_code, reason = "not every test file uses it")]
pub fn flushed(elem: Scalar, bits: u64) -> u64 {
    let digits = match elem {
        Scalar::F16 => 10,
        Scalar::F32 => 23,
        Scalar::F64 => 52,
        _ => return bits,
    };

    let sign = 1 << (elem.bits() - 1);
    let is_small = bits & (sign - 1) < 1 << digits;

    if is_small { bits & sign } else { bits }
}

/// Compiles a kernel, and lets the validator of Khronos check the module.
pub fn compile(device: &Vulkan, f: &Func) -> Box<dyn Code> {
    let code = device.compile(f).unwrap_or_else(|e| panic!("{e}\n{f}"));
    validate(&*code, f);

    code
}

fn validate(code: &dyn Code, f: &Func) {
    let kernel = (code as &dyn Any).downcast_ref::<Kernel>().expect("ours");
    let bytes: Vec<u8> = (kernel.words().iter())
        .flat_map(|w| w.to_le_bytes())
        .collect();

    let child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn();

    let Ok(mut child) = child else {
        println!("not validated, as spirv-val is not installed");
        return;
    };

    let mut input = child.stdin.take().expect("it is a pipe");
    input.write_all(&bytes).expect("the validator reads all");
    drop(input);

    let out = child.wait_with_output().expect("the validator ends");
    let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    assert!(out.status.success(), "{text}\n{f}\n{}", code.text());
}

/// Runs a compiled kernel on copies of `mem`, and returns what they hold then. The
/// buffers are the first arguments.
pub fn launch(
    device: &Vulkan,
    code: &dyn Code,
    grid: [u32; 3],
    mem: &[Vec<u8>],
    rest: &[u64],
) -> Vec<Vec<u8>> {
    let bufs: Vec<Mem> = (mem.iter())
        .map(|m| {
            let buf = device.alloc(m.len()).unwrap();
            device.write(buf, 0, m).unwrap();
            buf
        })
        .collect();
    let mut args: Vec<u64> = bufs.iter().map(|b| b.addr).collect();
    args.extend_from_slice(rest);

    device
        .launch(code, grid, &args)
        .unwrap_or_else(|e| panic!("{e}"));

    bufs.into_iter()
        .map(|b| {
            let mut out = vec![0; b.bytes];
            device.read(b, 0, &mut out).unwrap();
            device.free(b);
            out
        })
        .collect()
}

/// Runs a kernel in the interpreter.
#[allow(dead_code, reason = "not every test file uses it")]
pub fn interpret(f: &Func, grid: [u32; 3], mem: &[Vec<u8>], rest: &[u64]) -> Vec<Vec<u8>> {
    verify(f).unwrap_or_else(|e| panic!("{e}\n{f}"));
    let mut args: Vec<Arg> = (0..mem.len()).map(|k| Arg::Mem(k, 0)).collect();
    args.extend(rest.iter().map(|&bits| Arg::Bits(bits)));

    let mut machine = Machine::new(mem.to_vec());
    machine
        .run(f, grid, &args)
        .unwrap_or_else(|e| panic!("{e}\n{f}"));

    machine.mem
}

/// Compares what a kernel does on the device, at both levels, with the interpreter.
#[allow(dead_code, reason = "not every test file uses it")]
pub fn compare(device: &Vulkan, f: &Func, grid: [u32; 3], mem: &[Vec<u8>], rest: &[u64]) {
    let want = interpret(f, grid, mem, rest);

    for level in LEVELS {
        let (g, _) = optimize(f, device.caps(), level).unwrap_or_else(|e| panic!("{e}\n{f}"));
        verify(&g).unwrap_or_else(|e| panic!("{e}\n{f}\n{g}"));

        let code = compile(device, &g);
        let got = launch(device, &*code, grid, mem, rest);

        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let at = got.iter().zip(want).position(|(a, b)| a != b);
            assert!(at.is_none(), "{level:?}: buffer {k}, byte {at:?}\n{f}\n{g}");
        }
    }
}

/// Numbers that look random.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;

        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[allow(dead_code, reason = "not every test file uses it")]
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() >> 32) as usize % n
    }

    #[allow(dead_code, reason = "not every test file uses it")]
    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    #[allow(dead_code, reason = "not every test file uses it")]
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 40) as u8).collect()
    }
}
