//! Compiled kernels, and the checks of a launch.

use std::sync::Arc;

use yo_device::{Caps, Code, Device, Error, Result};
use yo_opt::{Level, Report, optimize};
use yo_yl::{Access, Blk, Class, Func, Op, Param, ParamKind, Scalar, Space, verify};

use crate::Array;

/// An argument of a launch.
#[derive(Clone, Copy)]
pub enum Arg<'a> {
    /// Memory for a pointer.
    Array(&'a Array),
    /// The bits of a number, widened with zeros.
    Bits(u64),
}

/// An array of a launch.
struct Used<'a> {
    param: &'a Param,
    array: &'a Array,
    writes: bool,
}

/// The most pointers whose overlaps are told apart.
const POINTERS: usize = 11;

/// Returns a set of the pairs of arrays that overlap.
///
/// The arrays `i < j`, counted without the numbers, have the bit
/// `j * (j - 1) / 2 + i`. If there are too many of them to count, all bits are set
/// as soon as two overlap.
pub fn overlaps<'a>(arrays: impl Iterator<Item = &'a Array> + Clone) -> u64 {
    let mut out = 0;

    for (j, b) in arrays.clone().enumerate() {
        for (i, a) in arrays.clone().take(j).enumerate() {
            if !a.overlaps(b) {
                continue;
            }
            if j >= POINTERS {
                return u64::MAX;
            }

            out |= 1 << (j * (j - 1) / 2 + i);
        }
    }

    out
}

/// A kernel that was optimized and compiled for a device.
pub struct Kernel {
    /// Dropped before the device that made it.
    code: Box<dyn Code>,
    device: Arc<dyn Device>,

    source: Func,
    func: Func,
    report: Report,
    /// How the source uses each pointer.
    access: Vec<Option<Access>>,
}

impl Kernel {
    pub(crate) fn new(device: Arc<dyn Device>, source: &Func, level: Level) -> Result<Self> {
        verify(source).map_err(|e| Error::new(format!("`{}` is invalid: {e}", source.name)))?;

        let caps = device.caps();
        if source.threads > caps.max_threads {
            return Err(Error::new(format!(
                "{} runs groups of at most {} threads, not {}",
                caps.name, caps.max_threads, source.threads
            )));
        }

        let (func, report) = optimize(source, caps, level)?;
        supported(&func, caps)?;

        Ok(Self {
            code: device.compile(&func)?,
            device,
            access: access(source),
            source: source.clone(),
            func,
            report,
        })
    }

    /// Returns the kernel as it was given.
    pub fn source(&self) -> &Func {
        &self.source
    }

    /// Returns the kernel after optimization.
    pub fn func(&self) -> &Func {
        &self.func
    }

    /// Returns what the optimizer did.
    pub fn report(&self) -> &Report {
        &self.report
    }

    /// Returns the assembly, or what the device has in its place.
    pub fn text(&self) -> String {
        self.code.text()
    }

    /// Returns the size of the code in bytes.
    pub fn bytes(&self) -> usize {
        self.code.bytes()
    }

    /// Runs the kernel for every point of a grid.
    ///
    /// The arguments are checked against the parameters: their number and types, the
    /// device, the alignment, ranges, and that memory overlaps only where the kernel
    /// allows it. A grid without points does nothing else.
    ///
    /// # Contract
    ///
    /// The kernel touches elements only within the arrays, which it can ensure
    /// with masked accesses.
    pub fn launch(&self, grid: [u32; 3], args: &[Arg<'_>]) -> Result<()> {
        let params = &self.source.params;
        if args.len() != params.len() {
            return Err(self.error(format_args!(
                "takes {} arguments, not {}",
                params.len(),
                args.len()
            )));
        }

        let words: Result<Vec<u64>> = (0..).zip(args).map(|(k, arg)| self.word(k, arg)).collect();
        let arrays = args.iter().filter_map(|arg| match arg {
            Arg::Array(array) => Some(*array),
            Arg::Bits(_) => None,
        });

        self.start(grid, arrays, &words?)
    }

    /// Runs the kernel with the [`word`](Self::word) of each argument. `arrays` are those
    /// among them.
    pub(crate) fn start<'a>(
        &self,
        grid: [u32; 3],
        arrays: impl Iterator<Item = &'a Array> + Clone,
        words: &[u64],
    ) -> Result<()> {
        if grid.iter().any(|&n| n > i32::MAX as u32) {
            return Err(self.error(format_args!("the grid {grid:?} is too large")));
        }

        let params = self.source.params.iter().zip(&self.access);
        let pointers = params.filter(|(p, _)| matches!(p.kind, ParamKind::Ptr { .. }));
        let arrays = (pointers.zip(arrays)).map(|((param, access), array)| Used {
            param,
            array,
            writes: matches!(access, Some(Access::Write | Access::ReadWrite)),
        });
        self.check_overlap(arrays.clone())?;

        if grid.contains(&0) {
            return Ok(());
        }

        // Expressions keep the values that they were made of.
        for used in arrays.filter(|used| used.writes) {
            used.array.flush()?;
        }

        self.device.launch(&*self.code, grid, words)
    }

    /// Runs a kernel that this crate wrote, whose arguments are right.
    pub(crate) fn run(&self, grid: [usize; 3], args: &[Arg<'_>]) -> Result<()> {
        if grid.iter().any(|&n| n > i32::MAX as usize) {
            return Err(self.error(format_args!("too many groups")));
        }

        let word = |arg: &Arg<'_>| match arg {
            Arg::Array(array) => array.addr(),
            Arg::Bits(bits) => *bits,
        };
        let words: Vec<u64> = args.iter().map(word).collect();

        self.device
            .launch(&*self.code, grid.map(|n| n as u32), &words)
    }

    /// Returns how the kernel uses the memory of each parameter. Numbers and unused
    /// pointers have `None`.
    pub fn access(&self) -> &[Option<Access>] {
        &self.access
    }

    /// Checks the argument for the parameter with the number `k`, and returns the word that
    /// the device takes for it.
    pub(crate) fn word(&self, k: usize, arg: &Arg<'_>) -> Result<u64> {
        let param = &self.source.params[k];
        let name = &param.name;

        match (param.kind, arg) {
            (ParamKind::Ptr { align, .. }, Arg::Array(array)) => {
                if array.elem() != param.elem {
                    return Err(self.error(format_args!(
                        "`{name}` holds {}, not {}",
                        param.elem,
                        array.elem()
                    )));
                }
                if !array.is_on(&self.device) {
                    return Err(self.error(format_args!("`{name}` is on another device")));
                }
                if !array.addr().is_multiple_of(u64::from(align)) {
                    return Err(
                        self.error(format_args!("`{name}` is not aligned to {align} bytes"))
                    );
                }

                Ok(array.addr())
            }

            (ParamKind::Scalar { range }, &Arg::Bits(bits)) => {
                if bits & !param.elem.mask() != 0 {
                    return Err(self.error(format_args!("`{name}` is wider than {}", param.elem)));
                }

                let number = param.elem.signed(bits);
                if let Some((min, max)) = range
                    && !(min..=max).contains(&number)
                {
                    return Err(self.error(format_args!(
                        "`{name}` is {number}, which is not in {min}..={max}"
                    )));
                }

                Ok(bits)
            }

            (ParamKind::Ptr { .. }, _) => Err(self.error(format_args!("`{name}` takes an array"))),
            _ => Err(self.error(format_args!("`{name}` takes a number"))),
        }
    }

    /// Checks that arrays overlap only if the kernel expects it, or reads both.
    fn check_overlap<'a>(&self, arrays: impl Iterator<Item = Used<'a>> + Clone) -> Result<()> {
        let unique = |p: &Param| matches!(p.kind, ParamKind::Ptr { noalias: true, .. });

        for (j, b) in arrays.clone().enumerate() {
            for a in arrays.clone().take(j) {
                let checked = (unique(a.param) || unique(b.param)) && (a.writes || b.writes);

                if checked && a.array.overlaps(b.array) {
                    return Err(self.error(format_args!(
                        "`{}` and `{}` overlap, which the kernel excludes",
                        a.param.name, b.param.name
                    )));
                }
            }
        }

        Ok(())
    }

    #[cold]
    fn error(&self, text: std::fmt::Arguments<'_>) -> Error {
        Error::new(format!("`{}`: {text}", self.source.name))
    }
}

/// Returns how a kernel uses the memory of each parameter. Numbers and unused
/// pointers have `None`.
pub fn access(f: &Func) -> Vec<Option<Access>> {
    let mut out = vec![None; f.params.len()];

    f.walk(Blk::ENTRY, &mut |v| {
        let op = f.inst(v).op;
        let new = match (op.has(Class::READ), op.has(Class::WRITE)) {
            (true, true) => Access::ReadWrite,
            (true, false) => Access::Read,
            (false, true) => Access::Write,
            (false, false) => return,
        };

        // Barriers take nothing, and local memory comes from no parameter.
        let Some(&ptr) = f.args(v).first() else {
            return;
        };
        if f.inst(ptr).op != Op::Param || f.ty(ptr).elem().space().is_none() {
            return;
        }

        let slot = &mut out[f.inst(ptr).imm() as usize];
        *slot = match *slot {
            Some(old) if old != new => Some(Access::ReadWrite),
            _ => Some(new),
        };
    });

    out
}

/// Checks that a device has the types and memory that a kernel uses.
fn supported(f: &Func, caps: &Caps) -> Result<()> {
    let lacks = |what: &str| Err(Error::new(format!("{} has no {what}", caps.name)));
    let mut types: Vec<Scalar> = f.params.iter().map(|p| p.elem).collect();
    let mut shared = 0;
    let mut sums = false;

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        let elem = inst.ty.elem();

        if !types.contains(&elem) {
            types.push(elem);
        }
        if inst.op == Op::Atomic && inst.monoid() == Op::FAdd {
            sums |= elem == Scalar::F32;
        }
        if inst.op == Op::Alloc && elem.space() == Some(Space::Shared) {
            let bits = u64::from(Scalar::from_code(inst.sub).bits());
            shared += (u64::from(inst.imm()) * bits).div_ceil(8);
        }
    });

    let small = [Scalar::I8, Scalar::I16, Scalar::F16, Scalar::BF16];

    if !caps.f64 && types.contains(&Scalar::F64) {
        return lacks("f64");
    }
    if !caps.i64 && types.contains(&Scalar::I64) {
        return lacks("integers of 64 bits");
    }
    if !caps.small_ints && small.iter().any(|t| types.contains(t)) {
        return lacks("elements of 8 and 16 bits");
    }
    if !caps.atomic_f32 && sums {
        return lacks("atomic sums of f32");
    }

    if shared > u64::from(caps.shared_bytes) {
        return Err(Error::new(format!(
            "{} has {} bytes of shared memory, not {shared}",
            caps.name, caps.shared_bytes
        )));
    }

    Ok(())
}
