//! Kernels that are compiled for each combination of types, constants and properties of
//! their arrays.
//!
//! A [`Spec`] has the parameters of such a kernel, and its [`Variant`]s. A launch goes
//! through these steps:
//!
//! 1. A [`Reader`] takes what the launch gives for each parameter, checks it, and builds a
//!    [`Key`].
//! 2. [`Spec::variant`] finds the variant for the key, or has it built: [`Spec::trace`] runs
//!    the body, and writes into the parameters what the key promises about the arrays.
//! 3. [`Variant::check`] compares the grid, and [`Kernel::launch`] the arguments.
//!
//! The host decides what constants are and how they compare. [`Program`] is the host for
//! kernels in Rust, whose constants are numbers.

use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Instant,
};

use rustc_hash::{FxHashMap, FxHasher};
use yo_device::{Error, Result};
use yo_lang::{
    ALIGN, Argument, DType, Elem, Fault, Generic, Generics, Kind, Num, Param, Pick, Pointer, Range,
    Res, Trace, Value, literal,
};
use yo_yl::{Access, Flags, Func, ParamKind};

use crate::{Arg, Array, Device, Kernel, Tensor, access, overlaps};

/// What a variant is compiled for, apart from the device and constants.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    /// The types of the arrays.
    pub dtypes: Vec<DType>,
    /// What the type parameters stand for.
    pub types: Vec<Pick>,
    /// Pairs of arrays that overlap, as [`overlaps`] gives them.
    pub overlap: u64,
    /// All arrays are aligned to [`ALIGN`].
    pub aligned: bool,
}

/// What a launch looks for among the variants, next to its constants.
pub struct Asked {
    /// The types and properties of the arrays.
    pub key: Key,
    /// The device of the arrays.
    pub device: Device,
    /// The hash of the key and constants.
    hash: u64,
}

/// A kernel that was compiled for one key. `C` are the constants of the host.
pub struct Variant<C> {
    /// What it is compiled for.
    pub key: Key,
    /// The constants in the order of the parameters.
    pub constants: Vec<C>,
    /// The device.
    pub device: Device,
    /// The kernel, which takes a number for each lane of a vector, and nothing for constants.
    /// [`sizes`](Self::sizes) come last.
    pub kernel: Arc<Kernel>,

    /// The greatest number of indices that a group owns along each axis.
    spans: [u32; 3],

    /// The arrays whose extents follow the arguments, by their position among them.
    extents: Vec<usize>,
}

impl<C> Variant<C> {
    /// Fails if the groups of a grid own more indices than an i32 can count.
    #[inline]
    pub fn check(&self, grid: [u32; 3]) -> Res<()> {
        for (n, span) in grid.into_iter().zip(self.spans) {
            if u64::from(n) * u64::from(span) > i32::MAX as u64 {
                return Err(Fault::Value(format!(
                    "{n} groups with {span} indices each have more than 2^31 - 1"
                )));
            }
        }

        Ok(())
    }

    /// Returns the last arguments, which are the extents that the kernel asks for.
    pub fn sizes<'a>(&self, arrays: &'a [Array]) -> impl Iterator<Item = Arg<'a>> {
        (self.extents.iter()).map(|&k| Arg::Bits(arrays[k].len() as u64))
    }
}

/// What the cache of a kernel did.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Stats {
    /// Launches that found their variant.
    pub hits: u64,
    /// Variants that had to be compiled.
    pub misses: u64,
    /// Variants that exist.
    pub variants: usize,
    /// The time spent on compilation.
    pub seconds: f64,
}

struct Cache<C> {
    /// Variants by the hash of the key and constants.
    variants: FxHashMap<u64, Vec<Arc<Variant<C>>>>,
    hits: u64,
    misses: u64,
    seconds: f64,
}

impl<C> Default for Cache<C> {
    fn default() -> Self {
        Self {
            variants: FxHashMap::default(),
            hits: 0,
            misses: 0,
            seconds: 0.0,
        }
    }
}

/// The parameters of a kernel, and its variants. `C` are the constants of the host.
pub struct Spec<C> {
    /// The name of the kernel.
    pub name: String,
    /// What tells the kernel from others in errors, such as its place in the source.
    pub title: String,
    /// The parameters.
    pub params: Vec<Param>,
    /// The type parameters, to which the parameters refer by position.
    pub generics: Generics,
    /// Relaxations of floating-point operations.
    pub math: Flags,

    cache: Mutex<Cache<C>>,
}

/// The body of a kernel for one key, as it was traced.
pub struct Draft {
    /// The kernel, with what the key promises about its parameters.
    pub func: Func,
    spans: [u32; 3],
    extents: Vec<usize>,
}

impl Draft {
    /// Returns the variant that consists of the compiled kernel.
    pub fn done<C>(self, asked: &Asked, constants: Vec<C>, kernel: Arc<Kernel>) -> Variant<C> {
        Variant {
            key: asked.key.clone(),
            constants,
            device: asked.device.clone(),
            kernel,
            spans: self.spans,
            extents: self.extents,
        }
    }
}

impl<C> Spec<C> {
    /// Returns a kernel without variants.
    pub fn new(
        name: &str,
        title: String,
        params: Vec<Param>,
        generics: Generics,
        math: Flags,
    ) -> Self {
        Self {
            name: name.into(),
            title,
            params,
            generics,
            math,
            cache: Mutex::default(),
        }
    }

    /// Returns the text of an error with the kernel.
    #[cold]
    pub fn error(&self, text: impl fmt::Display) -> String {
        format!("{}: {text}", self.title)
    }

    fn cache(&self) -> MutexGuard<'_, Cache<C>> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns how often a launch found its variant, and how long compilation took.
    pub fn stats(&self) -> Stats {
        let cache = self.cache();

        Stats {
            hits: cache.hits,
            misses: cache.misses,
            variants: cache.variants.values().map(Vec::len).sum(),
            seconds: cache.seconds,
        }
    }

    /// Returns all variants that were compiled so far.
    pub fn variants(&self) -> Vec<Arc<Variant<C>>> {
        self.cache().variants.values().flatten().cloned().collect()
    }

    /// Forgets all variants and the statistics.
    pub fn clear(&self) {
        // Constants may run code of the host when they go away, so the lock is gone then.
        let old = std::mem::take(&mut *self.cache());
        drop(old);
    }

    /// Starts to read what a launch gives. `types` are the type parameters that it names.
    #[inline(always)]
    pub fn read(&self, types: Vec<Option<Pick>>) -> Reader<'_> {
        Reader {
            generics: &self.generics,
            types,
            arrays: Vec::with_capacity(self.params.len()),
            dtypes: Vec::with_capacity(self.params.len()),
            device: None,
            aligned: true,
            hasher: FxHasher::default(),
        }
    }

    /// Finds a variant in the cache. `same` compares the constants.
    #[inline]
    fn find<E>(
        &self,
        asked: &Asked,
        same: &impl Fn(&[C]) -> Result<bool, E>,
    ) -> Result<Option<Arc<Variant<C>>>, E> {
        // The host may compare constants by code that switches threads or launches this
        // kernel again. The cache must not be locked then.
        let known = self.cache().variants.get(&asked.hash).cloned();

        for v in known.into_iter().flatten() {
            if v.key == asked.key && v.device.is(&asked.device) && same(&v.constants)? {
                return Ok(Some(v));
            }
        }

        Ok(None)
    }

    /// Finds a variant, or has it built. `same` tells whether constants are those of the
    /// launch.
    #[inline]
    pub fn variant<E>(
        &self,
        asked: &Asked,
        same: impl Fn(&[C]) -> Result<bool, E>,
        build: impl FnOnce() -> Result<Variant<C>, E>,
    ) -> Result<Arc<Variant<C>>, E> {
        if let Some(found) = self.find(asked, &same)? {
            self.cache().hits += 1;
            return Ok(found);
        }
        self.cache().misses += 1;

        let start = Instant::now();
        let new = Arc::new(build()?);
        self.cache().seconds += start.elapsed().as_secs_f64();

        // Another thread may have been faster.
        if let Some(found) = self.find(asked, &same)? {
            return Ok(found);
        }
        let mut cache = self.cache();
        cache
            .variants
            .entry(asked.hash)
            .or_default()
            .push(new.clone());

        Ok(new)
    }

    /// Traces the kernel for a key. `body` gets what stands for the parameters, and may run
    /// twice: parameters come before anything else, and only the body tells which extents
    /// it needs.
    pub fn trace<E: From<Fault>>(
        &self,
        key: &Key,
        mut body: impl FnMut(&Trace, Vec<Argument>) -> Result<(), E>,
    ) -> Result<Draft, E> {
        let mut needs = Vec::new();

        loop {
            let t = Trace::new(&self.name, self.math);
            let args = t.params(&self.params, &key.dtypes, &key.types, &needs)?;
            body(&t, args)?;

            let traced = t.finish();
            if traced.missing.is_empty() {
                return Ok(Draft {
                    func: self.promise(traced.func, key),
                    spans: traced.spans,
                    extents: needs.into_iter().map(|(k, _)| k).collect(),
                });
            }
            needs.extend(traced.missing);
        }
    }

    /// Writes into the parameters what the launch guarantees.
    fn promise(&self, mut func: Func, key: &Key) -> Func {
        let uses = access(&func);
        let pointers: Vec<usize> = (0..func.params.len())
            .filter(|&k| matches!(func.params[k].kind, ParamKind::Ptr { .. }))
            .collect();
        let reads = |k: usize| matches!(uses[pointers[k]], None | Some(Access::Read));

        // Pointers that share memory which the kernel writes.
        let mut shares = vec![false; pointers.len()];
        for j in 0..pointers.len() {
            for i in 0..j {
                let bit = j * (j - 1) / 2 + i;
                let overlap = key.overlap == u64::MAX || bit < 64 && key.overlap >> bit & 1 == 1;

                if overlap && !(reads(i) && reads(j)) {
                    shares[i] = true;
                    shares[j] = true;
                }
            }
        }

        let contracts = (self.params.iter()).filter_map(|p| match p.kind {
            Kind::Ptr { noalias, align, .. } => Some((noalias, align)),
            _ => None,
        });

        for (k, (stated, least)) in contracts.enumerate() {
            let at = pointers[k];
            let bits = func.params[at].elem.bits();
            // Elements of less than a byte are read through words.
            let own = if bits < 8 { 4 } else { bits / 8 };

            func.params[at].kind = ParamKind::Ptr {
                access: uses[at].unwrap_or(Access::Read),
                noalias: stated || !shares[k],
                align: if key.aligned { ALIGN } else { own.max(least) },
            };
        }

        func
    }
}

/// Reads what a launch gives, in the order of the parameters.
///
/// Its methods are always inlined, as copies of this struct cost 3% of a launch.
pub struct Reader<'a> {
    generics: &'a Generics,
    types: Vec<Option<Pick>>,
    arrays: Vec<Array>,
    dtypes: Vec<DType>,
    device: Option<Device>,
    aligned: bool,
    hasher: FxHasher,
}

impl Reader<'_> {
    /// Compares the type of an array with its parameter. `last` returns the extent of the
    /// last axis, which is the number of lanes if the elements are vectors.
    #[inline(always)]
    pub fn dtype(
        &mut self,
        name: &str,
        elem: &Elem,
        dtype: DType,
        last: impl FnOnce() -> usize,
    ) -> Res<()> {
        let known = &elem.dtypes;
        if !known.is_empty() && !known.contains(&dtype) {
            return Err(unknown(name, known, dtype));
        }
        if elem.is_open() {
            meet(
                self.generics,
                &mut self.types,
                name,
                elem,
                (Some(dtype), elem.lanes.map(|_| last())),
            )?;
        }

        self.dtypes.push(dtype);

        Ok(())
    }

    /// Takes the memory of the array, which is held until the launch is over, even if
    /// another thread frees it.
    #[inline(always)]
    pub fn memory(&mut self, name: &str, array: Array, device: &Device) -> Res<()> {
        let first = self.device.get_or_insert_with(|| device.clone());
        if !first.is(device) {
            return Err(Fault::Value(format!("`{name}` is on another device")));
        }

        self.aligned &= array.addr().is_multiple_of(u64::from(ALIGN));
        self.arrays.push(array);

        Ok(())
    }

    /// Takes the type of an array that does not exist yet, if it is given.
    pub fn plan(&mut self, name: &str, elem: &Elem, dtype: Option<DType>) -> Res<()> {
        let known = &elem.dtypes;
        let dtype = dtype.or_else(|| elem.guess(self.generics, &self.types));

        let Some(dtype) = dtype else {
            return Err(Fault::Type(format!(
                "give the type of `{name}`: compile(device, {name}=yl.f32)"
            )));
        };
        if !known.is_empty() && !known.contains(&dtype) {
            return Err(Fault::Type(format!("`{name}` does not take {dtype}")));
        }

        meet(
            self.generics,
            &mut self.types,
            name,
            elem,
            (Some(dtype), None),
        )?;
        self.dtypes.push(dtype);

        Ok(())
    }

    /// Compares the count of numbers for a vector with its parameter.
    pub fn lanes(&mut self, name: &str, elem: &Elem, count: usize) -> Res<()> {
        meet(
            self.generics,
            &mut self.types,
            name,
            elem,
            (None, Some(count)),
        )
    }

    /// Takes the hash of a constant.
    #[inline(always)]
    pub fn constant(&mut self, hash: u64) {
        self.hasher.write_u64(hash);
    }

    /// Returns what the launch looks for, and its arrays.
    #[inline(always)]
    pub fn finish(self) -> Res<(Asked, Vec<Array>)> {
        let device = self
            .device
            .ok_or_else(|| Fault::Type("a launch needs an array, which tells the device".into()))?;
        let key = Key {
            dtypes: self.dtypes,
            types: finish(self.generics, &self.types)?,
            overlap: overlaps(self.arrays.iter()),
            aligned: self.aligned,
        };

        Ok((Asked::new(key, device, self.hasher), self.arrays))
    }

    /// Returns what a launch looks for whose arrays do not overlap and are aligned to
    /// [`ALIGN`].
    pub fn ahead(self, device: &Device) -> Res<Asked> {
        let key = Key {
            dtypes: self.dtypes,
            types: finish(self.generics, &self.types)?,
            overlap: 0,
            aligned: true,
        };

        Ok(Asked::new(key, device.clone(), self.hasher))
    }
}

impl Asked {
    #[inline(always)]
    fn new(key: Key, device: Device, mut hasher: FxHasher) -> Self {
        key.hash(&mut hasher);

        Self {
            key,
            device,
            hash: hasher.finish(),
        }
    }
}

/// Compares the type and lanes of an argument with its parameter. Most have nothing to
/// compare. It does not take the [`Reader`], whose fields stay in registers then.
#[cold]
fn meet(
    generics: &Generics,
    types: &mut [Option<Pick>],
    name: &str,
    elem: &Elem,
    (dtype, lanes): (Option<DType>, Option<usize>),
) -> Res<()> {
    elem.meet(generics, types, name, dtype, lanes)
        .map_err(Fault::Type)
}

/// Returns what each type parameter stands for. Most kernels have none.
#[inline]
fn finish(generics: &Generics, types: &[Option<Pick>]) -> Res<Vec<Pick>> {
    if generics.is_empty() {
        return Ok(Vec::new());
    }

    generics.finish(types).map_err(Fault::Type)
}

#[cold]
fn unknown(name: &str, known: &[DType], dtype: DType) -> Fault {
    let names: Vec<&str> = known.iter().map(|d| d.name()).collect();

    Fault::Type(format!(
        "`{name}` takes {}, not {dtype}",
        names.join(" or ")
    ))
}

/// What a launch of a [`Program`] gives for a parameter.
#[derive(Clone)]
pub enum Given<'a> {
    /// An array. Its elements follow each other in memory.
    Tensor(&'a Tensor),
    /// A number, or a constant.
    Num(Num),
    /// A number for each lane of a vector.
    Nums(Vec<Num>),
    /// The type of an array that does not exist yet, for [`Program::compile`], or what a
    /// type parameter stands for.
    Type(DType),
}

impl<'a> From<&'a Tensor> for Given<'a> {
    fn from(tensor: &'a Tensor) -> Self {
        Self::Tensor(tensor)
    }
}

impl<T: Into<Num>> From<T> for Given<'_> {
    fn from(num: T) -> Self {
        Self::Num(num.into())
    }
}

impl Given<'_> {
    /// Returns what a type parameter stands for, if this can be it.
    fn pick(&self) -> Option<Pick> {
        match self {
            Self::Type(dtype) => Some(Pick::Type(*dtype)),
            Self::Num(Num::Int(n)) => i64::try_from(*n).ok().map(Pick::Int),
            _ => None,
        }
    }
}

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
/// let x = Tensor::new_from(&device, &[1.0f64, 2.0, 3.0, 4.0], &[4])?;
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
            let elem = p.kind.elem();
            let vars = elem.map(|e| e.map(|&k| spec.generics.0.get(k).ok_or(k)));
            if let Some(Err(k)) = vars {
                return Err(Error(spec.error(format_args!(
                    "`{}` has the type parameter {k}, which does not exist",
                    p.name
                ))));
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
    /// The kernel touches elements only within the arrays, as for [`Kernel::launch`].
    pub fn launch(
        &self,
        grid: [u32; 3],
        args: &[Given<'_>],
        types: &[(&str, Given<'_>)],
    ) -> Result<()> {
        let params = &self.spec.params;
        if args.len() != params.len() {
            return Err(self.fail(format_args!(
                "takes {} arguments, not {}",
                params.len(),
                args.len()
            )));
        }

        let mut reader = self.spec.read(self.types(types, |_| false)?);
        let mut constants = Vec::new();

        for (Param { name, kind }, arg) in params.iter().zip(args) {
            match (kind, arg) {
                (Kind::Ptr { elem, .. }, Given::Tensor(x)) => {
                    let last = || x.shape().last().map_or(1, |&n| n);
                    (reader.dtype(name, elem, x.dtype(), last)).map_err(|e| self.fail(e))?;

                    let array = x.array().map_err(|e| self.wrong(name, e))?;
                    (reader.memory(name, array, x.device())).map_err(|e| self.fail(e))?;
                }
                (Kind::Ptr { .. }, _) => return Err(self.wrong(name, "an array is a tensor")),

                (Kind::Scalar { elem, .. }, Given::Nums(list)) if elem.lanes.is_some() => {
                    (reader.lanes(name, elem, list.len())).map_err(|e| self.fail(e))?;
                }
                (Kind::Scalar { elem, .. }, Given::Num(_)) if elem.lanes.is_none() => {}
                (Kind::Scalar { .. }, _) => {
                    return Err(self.wrong(
                        name,
                        "a vector takes a number for each lane, and others one",
                    ));
                }

                (Kind::Const, &Given::Num(num)) => {
                    reader.constant(hash(num));
                    constants.push(num);
                }
                (Kind::Const, _) => return Err(self.wrong(name, "a constant is a number")),
            }
        }

        let (asked, arrays) = reader.finish().map_err(|e| self.fail(e))?;
        let variant = self.variant(&asked, &constants)?;
        variant.check(grid).map_err(|e| self.fail(e))?;

        let mut rest = arrays.iter();
        let mut words = Vec::with_capacity(args.len());

        for (Param { name, kind }, arg) in params.iter().zip(args) {
            match (kind, arg) {
                (Kind::Ptr { .. }, _) => words.extend(rest.next().map(Arg::Array)),

                (Kind::Scalar { elem, range }, arg) => {
                    let nums = match arg {
                        Given::Num(num) => std::slice::from_ref(num),
                        Given::Nums(list) => list,
                        _ => &[],
                    };
                    let dtype = elem.dtype(&asked.key.types);

                    for &num in nums {
                        let bits = bits(dtype, *range, num).map_err(|e| self.wrong(name, e))?;
                        words.push(Arg::Bits(bits));
                    }
                }

                (Kind::Const, _) => {}
            }
        }
        words.extend(variant.sizes(&arrays));

        (variant.kernel.launch(grid, &words)).map_err(|e| self.fail(e))
    }

    /// Compiles the kernel before its first launch. `named` has the constants, and the types
    /// that the parameters leave open, by the name of an array or type parameter. This is
    /// the variant for arrays that do not overlap, and that are aligned to
    /// [`yo_lang::ALIGN`].
    pub fn compile(
        &self,
        device: &Device,
        named: &[(&str, Given<'_>)],
    ) -> Result<Arc<Variant<Num>>> {
        let is_param = |name: &str| self.spec.params.iter().any(|p| p.name == name);
        let mut reader = self.spec.read(self.types(named, is_param)?);
        let mut constants = Vec::new();

        for Param { name, kind } in &self.spec.params {
            let given = named.iter().find(|(n, _)| n == name).map(|(_, v)| v);

            match (kind, given) {
                (Kind::Ptr { elem, .. }, given) => {
                    let dtype = match given {
                        None => None,
                        Some(Given::Type(dtype)) => Some(*dtype),
                        Some(Given::Tensor(x)) => Some(x.dtype()),
                        Some(_) => return Err(self.wrong(name, "an array has a type")),
                    };
                    (reader.plan(name, elem, dtype)).map_err(|e| self.fail(e))?;
                }

                (Kind::Const, Some(&Given::Num(num))) => {
                    reader.constant(hash(num));
                    constants.push(num);
                }
                (Kind::Const, None) => {
                    return Err(self.fail(format_args!("the constant `{name}` is missing")));
                }
                (Kind::Const, _) => return Err(self.wrong(name, "a constant is a number")),

                (Kind::Scalar { .. }, _) => {}
            }
        }

        let asked = reader.ahead(device).map_err(|e| self.fail(e))?;

        self.variant(&asked, &constants)
    }

    /// Returns the picks that are given by name. Others may name what `skip` knows.
    fn types(
        &self,
        named: &[(&str, Given<'_>)],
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

            let g = &generics.0[k];
            let pick = given.pick().filter(|p| p.is_int() == g.is_int);
            out[k] = Some(pick.ok_or_else(|| self.fail(g.refuse("something else")))?);
        }

        Ok(out)
    }

    fn variant(&self, asked: &Asked, constants: &[Num]) -> Result<Arc<Variant<Num>>> {
        let same = |known: &[Num]| Ok(known.iter().zip(constants).all(|(a, b)| a.same(*b)));

        self.spec.variant(asked, same, || {
            let draft = self.spec.trace(&asked.key, |t, args| {
                let args = Args {
                    spec: &self.spec,
                    args,
                    constants,
                    types: &asked.key.types,
                };

                (self.body)(t, &args)
            });
            let draft = draft.map_err(|e| self.fail(e))?;
            let kernel = asked.device.compile(&draft.func);

            Ok(draft.done(asked, constants.to_vec(), kernel.map_err(|e| self.fail(e))?))
        })
    }

    fn fail(&self, text: impl fmt::Display) -> Error {
        Error(self.spec.error(text))
    }

    fn wrong(&self, name: &str, text: impl fmt::Display) -> Error {
        self.fail(format_args!("`{name}`: {text}"))
    }
}

/// Returns the bits of a number that a launch gives.
fn bits(dtype: DType, range: Range, num: Num) -> Result<u64, String> {
    match range.refuse(dtype, num) {
        Some(text) => Err(text),
        None => literal(dtype, num),
    }
}

fn hash(num: Num) -> u64 {
    let mut hasher = FxHasher::default();

    match num {
        Num::Bool(v) => v.hash(&mut hasher),
        Num::Int(v) => v.hash(&mut hasher),
        Num::Real(v) => v.to_bits().hash(&mut hasher),
    }

    hasher.finish()
}
