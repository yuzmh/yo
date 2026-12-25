//! Kernels whose body is a function of Rust.

use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

use rustc_hash::FxHasher;
use yo_device::{Error, Result};
use yo_lang::{
    Argument, DType, Fault, Generic, Generics, Kind, Num, Param, Pick, Pointer, Res, Trace, Value,
};
use yo_yl::Flags;

use crate::{
    Device, Launch,
    spec::{Given, Key, Spec, Variant},
};

/// What the body of a [`Program`] gets: its parameters by name.
pub struct Args<'a> {
    spec: &'a Spec<Num>,
    args: Vec<Argument>,
    constants: &'a [Num],
    types: &'a [Pick],
}

impl Args<'_> {
    fn find(&self, name: &str) -> Option<Argument> {
        let k = self.spec.params.iter().position(|p| p.name == name)?;

        Some(self.args[k])
    }

    /// Returns an array.
    pub fn ptr(&self, name: &str) -> Res<Pointer> {
        match self.find(name) {
            Some(Argument::Pointer(p)) => Ok(p),
            _ => Err(Fault::Type(format!("there is no array `{name}`"))),
        }
    }

    /// Returns a number or vector that each launch gives.
    pub fn value(&self, name: &str) -> Res<Value> {
        match self.find(name) {
            Some(Argument::Value(v)) => Ok(v),
            _ => Err(Fault::Type(format!("there is no number `{name}`"))),
        }
    }

    /// Returns a constant, or a type parameter that stands for a number.
    pub fn num(&self, name: &str) -> Res<Num> {
        let constants = (self.spec.params.iter()).filter(|p| matches!(p.kind, Kind::Const));
        let known = constants.zip(self.constants).find(|(p, _)| p.name == name);
        if let Some((_, num)) = known {
            return Ok(*num);
        }

        match self.spec.generics.find(name).map(|k| self.types[k]) {
            Some(Pick::Int(n)) => Ok(n.into()),
            _ => Err(Fault::Type(format!("there is no constant `{name}`"))),
        }
    }

    /// Returns a constant as an integer.
    pub fn int<T: TryFrom<i128>>(&self, name: &str) -> Res<T> {
        let num = self.num(name)?;
        let int = match num {
            Num::Int(n) => T::try_from(n).ok(),
            _ => None,
        };

        int.ok_or_else(|| Fault::Value(format!("the constant `{name}` cannot be {num}")))
    }

    /// Returns the type that a type parameter stands for.
    pub fn dtype(&self, name: &str) -> Res<DType> {
        match self.spec.generics.find(name).map(|k| self.types[k]) {
            Some(Pick::Type(dtype)) => Ok(dtype),
            _ => Err(Fault::Type(format!("there is no type `{name}`"))),
        }
    }
}

type Body = dyn Fn(&Trace, &Args<'_>) -> Res<()> + Send + Sync;

/// A kernel whose body is a function of Rust.
///
/// The body runs once for each combination of types, constants, device and layout of the
/// arrays, and the result is kept.
///
/// ```
/// use yo::{DType, Level, Program, Tensor, open};
/// use yo_lang::{Elem, Generic, Param};
///
/// // y[i] = a * x[i] + 1, for f32 and f64.
/// let axpy = Program::new(
///     "axpy",
///     vec![Generic::of("T", &[DType::F32, DType::F64])],
///     vec![
///         Param::ptr("x", Elem::var(0)),
///         Param::ptr("y", Elem::var(0)),
///         Param::scalar("a", Elem::var(0)),
///         Param::constant("B"),
///     ],
///     |t, args| {
///         let (x, y) = (args.ptr("x")?, args.ptr("y")?);
///         let i = t.range(args.int("B")?, 0)?;
///         let v = t.mul(t.load(x, i)?, args.value("a")?)?;
///
///         t.store(y, i, t.add(v, 1)?)
///     },
/// )?;
///
/// let device = open("ref", Level::Balanced)?;
/// let x = Tensor::new(&device, &[1.0f64, 2.0, 3.0, 4.0], &[4])?;
/// let y = Tensor::empty(&device, &[4], DType::F64)?;
/// axpy.launch([2, 1, 1], &[(&x).into(), (&y).into(), 10.into(), 2.into()], &[])?;
///
/// assert_eq!(y.to_vec::<f64>()?, [11.0, 21.0, 31.0, 41.0]);
/// # Ok::<_, yo::Error>(())
/// ```
pub struct Program {
    spec: Spec<Num>,
    body: Box<Body>,
}

impl Program {
    /// Returns a kernel, or fails if its parameters make no sense.
    pub fn new(
        name: &str,
        generics: Vec<Generic>,
        params: Vec<Param>,
        body: impl Fn(&Trace, &Args<'_>) -> Res<()> + Send + Sync + 'static,
    ) -> Result<Self> {
        let title = format!("kernel `{name}`");
        let spec = Spec::new(name, title, params, Generics(generics), Flags::NONE);

        for p in &spec.params {
            if let Some(elem) = p.kind.elem() {
                let done = spec.generics.check(&p.name, elem);
                done.map_err(|text| Error(spec.error(text)))?;
            }

            let done = p.kind.check();
            done.map_err(|e| Error(spec.error(format_args!("`{}`: {e}", p.name))))?;
        }

        Ok(Self {
            spec,
            body: Box::new(body),
        })
    }

    /// Relaxes operations on floats, as [`yo_lang::FAST`] does.
    pub fn math(mut self, math: Flags) -> Self {
        self.spec.math = math;
        self
    }

    /// Sets whether sizes that come back get kernels of their own, which they do otherwise.
    pub fn sized(mut self, on: bool) -> Self {
        self.spec.sized = on;
        self
    }

    /// Returns the parameters and variants.
    pub fn spec(&self) -> &Spec<Num> {
        &self.spec
    }

    /// Runs the kernel for every point of a grid, and compiles it first if there is no
    /// variant for the arguments. `args` are those of the parameters in order, and `types`
    /// what type parameters stand for that no argument tells.
    ///
    /// # Contract
    ///
    /// The kernel touches elements only within the arrays, as for
    /// [`Kernel::launch`](crate::Kernel::launch).
    pub fn launch(&self, grid: [u32; 3], args: &[Given], types: &[(&str, Given)]) -> Result<()> {
        let launch = self.prepare(grid, args, types)?;

        launch.run().map_err(|e| self.fail(e))
    }

    /// Checks the arguments as [`launch`](Self::launch) does, and compiles the variant for them.
    /// [`Launch::compile`] then compiles the kernel for these sizes as well.
    pub fn prepare(
        &self,
        grid: [u32; 3],
        args: &[Given],
        types: &[(&str, Given)],
    ) -> Result<Launch<Num>> {
        let types = self.types(types, |_| false)?;
        let constants = self.constants(args)?;
        let (hash, same) = (hash(&constants), |known: &[Num]| {
            Ok(equal(known, &constants))
        });
        let build = |key: &Key| self.build(key, &constants);

        let launch = (self.spec).prepare(grid, args, types, hash, same, build);

        launch.map_err(|e: Fault| Error::new(e))
    }

    /// Compiles the kernel before its first launch. `named` has the constants, and the types
    /// that the parameters leave open, by the name of an array or type parameter. This is
    /// the variant for arrays that do not overlap, and that are aligned to
    /// [`yo_lang::ALIGN`].
    pub fn compile(&self, device: &Device, named: &[(&str, Given)]) -> Result<Arc<Variant<Num>>> {
        let params = &self.spec.params;
        let args = params.iter().map(|p| {
            let given = named.iter().find(|(name, _)| *name == p.name);
            given.map_or(Given::Open, |(_, given)| given.clone())
        });
        let args: Vec<Given> = args.collect();

        let types = self.types(named, |name| params.iter().any(|p| p.name == name))?;
        let constants = self.constants(&args)?;
        let (hash, same) = (hash(&constants), |known: &[Num]| {
            Ok(equal(known, &constants))
        });
        let build = |key: &Key| self.build(key, &constants);

        let variant = (self.spec).compile(device, &args, types, hash, same, build);

        variant.map_err(|e: Fault| Error::new(e))
    }

    /// Returns the constants among the arguments.
    fn constants(&self, args: &[Given]) -> Result<Vec<Num>> {
        let pairs = self.spec.params.iter().zip(args);

        pairs
            .filter(|(p, _)| matches!(p.kind, Kind::Const))
            .map(|(Param { name, .. }, arg)| match arg {
                Given::Num(num) => Ok(*num),
                Given::Open => Err(self.fail(format_args!("the constant `{name}` is missing"))),
                _ => Err(self.fail(format_args!("`{name}`: a constant is a number"))),
            })
            .collect()
    }

    /// Returns the picks that are given by name. Others may name what `skip` knows.
    fn types(
        &self,
        named: &[(&str, Given)],
        skip: impl Fn(&str) -> bool,
    ) -> Result<Vec<Option<Pick>>> {
        let generics = &self.spec.generics;
        let mut out = generics.unknown();

        for (name, given) in named {
            let Some(k) = generics.find(name) else {
                if skip(name) {
                    continue;
                }
                return Err(self.fail(format_args!("there is no parameter `{name}`")));
            };

            let pick = match given {
                Given::Type(dtype) => Some(Pick::Type(*dtype)),
                Given::Num(Num::Int(n)) => i64::try_from(*n).ok().map(Pick::Int),
                _ => None,
            };
            let g = &generics.0[k];
            let pick = pick.filter(|p| p.is_int() == g.is_int);

            out[k] = Some(pick.ok_or_else(|| self.fail(g.refuse("something else")))?);
        }

        Ok(out)
    }

    fn build(&self, key: &Key, constants: &[Num]) -> Res<Variant<Num>> {
        let body = |t: &Trace, args| {
            let args = Args {
                spec: &self.spec,
                args,
                constants,
                types: &key.types,
            };

            (self.body)(t, &args).map_err(|e| e.map(|text| self.spec.error(text)))
        };

        (self.spec).build(key, constants.to_vec(), body, |func| {
            key.device.compile(func)
        })
    }

    fn fail(&self, text: impl fmt::Display) -> Error {
        Error(self.spec.error(text))
    }
}

/// Returns whether constants are the same. An integer is no float with the same value.
fn equal(a: &[Num], b: &[Num]) -> bool {
    a.iter().zip(b).all(|(a, b)| a.same(*b))
}

fn hash(nums: &[Num]) -> u64 {
    let mut hasher = FxHasher::default();

    for num in nums {
        match num {
            Num::Bool(v) => v.hash(&mut hasher),
            Num::Int(v) => v.hash(&mut hasher),
            Num::Real(v) => v.to_bits().hash(&mut hasher),
        }
    }

    hasher.finish()
}
