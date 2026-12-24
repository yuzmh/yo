//! The contract between Yo and its devices.
//!
//! [`Caps`] tells the compiler what a device can do. [`Device`] manages memory and
//! runs kernels that were lowered for these capabilities.
//!
//! A kernel gets one word for each parameter: the address of a buffer, or the bits
//! of a number, widened with zeros. This holds for kernels that Yo compiles, and for
//! those that somebody wrote by hand as a [`Source`].

use std::{any::Any, fmt};

use yo_yl::{Func, Param};

/// What kind of device runs a kernel.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// Vector registers. A group is one thread.
    Cpu,

    /// Many threads in each group.
    Gpu,
}

/// How much work goes into fast code.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Level {
    /// Yo does only what the backend needs. This helps to find out whether its optimizer
    /// breaks a kernel, and what it is worth.
    None,

    /// Everything that pays for most kernels. LLVM runs its pipeline O2.
    #[default]
    Balanced,

    /// As `Balanced`, but LLVM runs O3 and tries harder to choose instructions. Kernels
    /// take longer to compile, and only some are faster. A GPU knows no difference.
    Max,
}

/// What a device can do.
#[derive(Clone, Debug)]
pub struct Caps {
    /// The name for people.
    pub name: String,

    /// The kind.
    pub kind: Kind,

    /// Bits of a vector register.
    pub vector_bits: u32,

    /// The most threads of a group.
    pub max_threads: u32,

    /// The subgroup sizes that a kernel may ask for. Both are 1 without subgroups.
    pub subgroups: (u32, u32),

    /// Bytes of shared memory in each group.
    pub shared_bytes: u32,

    /// Half precision arithmetic.
    pub f16: bool,

    /// Double precision arithmetic.
    pub f64: bool,

    /// Integers of 8 and 16 bits, in registers and buffers.
    pub small_ints: bool,

    /// Integers of 64 bits.
    pub i64: bool,

    /// Atomic sums of single precision.
    pub atomic_f32: bool,

    /// Functions such as `exp` exist, though with few correct digits.
    pub native_math: bool,

    /// Changes whenever code for this device has to be compiled again.
    pub tag: String,
}

/// Why a device failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl Error {
    /// Returns an error with a message.
    pub fn new(text: impl fmt::Display) -> Self {
        Self(text.to_string())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// The result of a device.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Memory of a device.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Mem {
    /// The address that kernels see.
    pub addr: u64,

    /// The size in bytes.
    pub bytes: usize,

    /// What the device uses to find the memory.
    pub key: u64,
}

/// Code that a device can run.
pub trait Code: Any + Send + Sync {
    /// Returns the code as text: assembly, or the intermediate form of the driver.
    fn text(&self) -> String;

    /// Returns the size of the machine code or binary in bytes.
    fn bytes(&self) -> usize;
}

/// The language of a [`Source`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Lang {
    /// A module of SPIR-V in words of the host.
    Spirv,

    /// Text for `dxc`, or for `glslc` if that is missing.
    Hlsl,

    /// Text for `glslc`.
    Glsl,
}

/// A kernel that somebody wrote by hand.
///
/// The device documents how the code gets its arguments, and what it must not do.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    /// The name in messages.
    pub name: &'a str,

    /// The language of the code.
    pub lang: Lang,

    /// The code.
    pub code: &'a [u8],

    /// What a launch takes. The access of a pointer tells which launches have to wait
    /// for each other, so it must not claim less than the code does.
    pub params: &'a [Param],

    /// The subgroup size that the code relies on, or 0.
    pub subgroup: u32,
}

/// A device that runs kernels.
///
/// Launches may return before the kernel ends. They take effect in order, and
/// [`read`](Self::read) and [`sync`](Self::sync) wait for them.
pub trait Device: Send + Sync {
    /// Returns what the device can do.
    fn caps(&self) -> &Caps;

    /// Reserves memory, aligned to 64 bytes. Its contents are undefined.
    fn alloc(&self, bytes: usize) -> Result<Mem>;

    /// Gives memory back, once the kernels that use it have ended.
    fn free(&self, mem: Mem);

    /// Copies bytes to the device.
    fn write(&self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()>;

    /// Copies bytes from the device, after all launches so far.
    fn read(&self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()>;

    /// Compiles a lowered kernel.
    fn compile(&self, func: &Func) -> Result<Box<dyn Code>>;

    /// Makes a kernel from code that somebody wrote by hand.
    fn load(&self, source: &Source<'_>) -> Result<Box<dyn Code>> {
        let (name, lang, device) = (source.name, source.lang, &self.caps().name);

        Err(Error::new(format!(
            "{name}: unsupported: {lang:?} on {device}"
        )))
    }

    /// Runs a kernel for every point of a grid.
    ///
    /// # Contract
    ///
    /// `args` has a word for each parameter of the kernel, and the kernel touches
    /// memory only within the buffers that they lead to.
    fn launch(&self, code: &dyn Code, grid: [u32; 3], args: &[u64]) -> Result<()>;

    /// Waits for all launches.
    fn sync(&self) -> Result<()>;
}
