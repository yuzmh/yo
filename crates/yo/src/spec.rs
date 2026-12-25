//! Kernels that are compiled for each combination of types, constants and properties of
//! their arrays.
//!
//! A [`Spec`] has the parameters of such a kernel, and its [`Variant`]s.
//! [`Spec::prepare`] makes a [`Launch`] of what is [`Given`] for each parameter:
//!
//! 1. It compares the arguments with the parameters, and builds a [`Key`].
//! 2. It finds the variant for the key, or has it built: [`Spec::build`] runs the body, and
//!    writes into the parameters what the key promises about the arrays.
//! 3. It checks the grid, and turns the numbers into bits.
//!
//! [`Launch::run`] then takes the kernel of the variant, or one for the sizes of the launch if
//! these are worth it and came back often enough. A thread in the background compiles those.
//!
//! The host decides what constants are, and how they compare. [`Program`](crate::Program)
//! is the host for kernels in Rust, whose constants are numbers.

use std::{
    fmt,
    hash::{Hash, Hasher},
    slice,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use rustc_hash::{FxHashMap, FxHasher};
use yo_device::Result;
use yo_lang::{
    ALIGN, Argument, DType, Fault, Generics, Kind, Num, Param, Pick, Res, Trace, literal,
};
use yo_yl::{Access, Flags, Func, ParamKind};

use crate::{
    Arg, Array, Device, Kernel, Tensor, access, overlaps,
    size::{Fit, Sizes},
};

/// What stands for a parameter.
#[derive(Clone)]
pub enum Given {
    /// An array. If its elements have gaps, the kernel gets a copy, whose elements are
    /// written back if it changes them.
    Tensor(Tensor),

    /// A number, or a constant.
    Num(Num),

    /// A number for each lane of a vector.
    Nums(Vec<Num>),

    /// The type of an array that does not exist yet, or what a type parameter stands for.
    Type(DType),

    /// Nothing, for a constant that the host keeps, and before there is a launch.
    Open,
}

impl From<&Tensor> for Given {
    fn from(tensor: &Tensor) -> Self {
        Self::Tensor(tensor.clone())
    }
}

impl<T: Into<Num>> From<T> for Given {
    fn from(num: T) -> Self {
        Self::Num(num.into())
    }
}

/// What a variant is compiled for, apart from its constants.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Key {
    /// The device of the arrays.
    pub device: Device,

    /// The types of the arrays.
    pub dtypes: Vec<DType>,

    /// What the type parameters stand for.
    pub types: Vec<Pick>,

    /// Pairs of arrays that overlap, as [`overlaps`] gives them.
    pub overlap: u64,

    /// All arrays are aligned to [`ALIGN`].
    pub aligned: bool,
}

/// A kernel that was compiled for one key. `C` are the constants of the host.
pub struct Variant<C> {
    /// What it is compiled for.
    pub key: Key,

    /// The constants in the order of the parameters.
    pub constants: Vec<C>,

    /// The kernel, which takes a number for each lane of a vector, and nothing for constants.
    /// The extents of some arrays come last.
    pub kernel: Arc<Kernel>,

    /// The greatest number of indices that a group owns along each axis.
    spans: [u32; 3],

    /// The arrays whose extents follow the arguments, by their position among them.
    extents: Vec<usize>,

    /// Kernels for certain sizes, if there is anything to gain.
    sizes: Option<Arc<Sizes>>,

    /// How often a launch found it.
    hits: AtomicU64,
}

impl<C> Variant<C> {
    /// Returns the kernels for certain sizes.
    pub fn sized(&self) -> Vec<Fit> {
        self.sizes.as_ref().map_or_else(Vec::new, |s| s.all())
    }

    /// Fails if the groups of a grid own more indices than an i32 can count.
    fn check(&self, grid: [u32; 3]) -> Res<()> {
        for (n, span) in grid.into_iter().zip(self.spans) {
            if u64::from(n) * u64::from(span) > i32::MAX as u64 {
                return Fault::value(format_args!(
                    "{n} groups with {span} indices each have more than 2^31 - 1"
                ));
            }
        }

        Ok(())
    }
}

/// A launch whose arguments are checked. It may run any number of times.
pub struct Launch<C> {
    variant: Arc<Variant<C>>,
    grid: [u32; 3],

    /// What the device takes for the arguments.
    words: Vec<u64>,

    /// The memory that the words lead to.
    arrays: Vec<Array>,

    /// Arrays that the kernel changes in a copy.
    copies: Vec<(Tensor, Tensor)>,
}

impl<C> Launch<C> {
    /// Returns the variant, whose kernel works for all sizes.
    pub fn variant(&self) -> &Arc<Variant<C>> {
        &self.variant
    }

    /// Compiles the kernel for the grid and the lengths of the arrays now, and returns it. It
    /// is that of the variant if they are not worth one.
    pub fn compile(&self) -> Result<Arc<Kernel>> {
        match &self.variant.sizes {
            Some(sizes) => sizes.compile(self.grid, &self.words),
            None => Ok(self.variant.kernel.clone()),
        }
    }

    /// Runs the kernel, or the one for these sizes if it is there. It never waits for that.
    ///
    /// # Contract
    ///
    /// The kernel touches elements only within the arrays, as for [`Kernel::launch`].
    pub fn run(&self) -> Result<()> {
        let general = &self.variant.kernel;

        let Some(sizes) = &self.variant.sizes else {
            return self.start(general);
        };

        let choice = sizes.pick(self.grid, &self.words);
        let now = choice.timed.then(Instant::now);

        self.start(choice.kernel.as_ref().unwrap_or(general))?;

        if let Some(now) = now {
            sizes.learn(self.grid, &self.words, choice.kernel.is_some(), now);
        }

        Ok(())
    }

    /// Runs the kernel for all sizes, even if there is a better one. So the time of a launch
    /// stays the same.
    ///
    /// # Contract
    ///
    /// It is that of [`run`](Self::run).
    pub fn run_general(&self) -> Result<()> {
        self.start(&self.variant.kernel)
    }

    fn start(&self, kernel: &Kernel) -> Result<()> {
        kernel.start(self.grid, self.arrays.iter(), &self.words)?;

        for (tensor, copy) in &self.copies {
            tensor.assign(copy)?;
        }

        Ok(())
    }
}

/// What the cache of a kernel did.
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub struct Stats {
    /// Launches that found their variant.
    pub hits: u64,
    /// Variants that had to be compiled.
    pub misses: u64,
    /// Variants that exist.
    pub variants: usize,
    /// Kernels for certain sizes that exist.
    pub sized: usize,
    /// The time that launches waited for compilation.
    pub seconds: f64,
}

/// Variants by the hash of the key and constants, with the number of older ones.
type Known<C> = FxHashMap<u64, Vec<(usize, Arc<Variant<C>>)>>;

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

    /// Whether sizes that come back get kernels of their own.
    pub sized: bool,

    cache: Mutex<(Known<C>, Stats)>,
}

/// The memory of the arrays of a launch.
struct Memory {
    arrays: Vec<Array>,

    /// Copies of arrays with gaps, and the positions of these among the arrays.
    copies: Vec<(usize, Tensor)>,
}

impl Memory {
    /// Adds the memory of an array, or of a copy if it has gaps.
    fn add(&mut self, x: &Tensor) -> Result<()> {
        let array = match x.dense()? {
            Some(array) => array,

            None => {
                let copy = x.copy()?;
                self.copies.push((self.arrays.len(), copy.clone()));

                copy.array()?
            }
        };
        self.arrays.push(array);

        Ok(())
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
            sized: true,
            cache: Mutex::default(),
        }
    }

    /// Returns the text of an error with the kernel.
    #[cold]
    pub fn error(&self, text: impl fmt::Display) -> String {
        format!("{}: {text}", self.title)
    }

    fn fail<E: From<Fault>>(&self, fault: Fault) -> E {
        fault.map(|text| self.error(text)).into()
    }

    fn cache(&self) -> MutexGuard<'_, (Known<C>, Stats)> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns how often a launch found its variant, and how long compilation took.
    pub fn stats(&self) -> Stats {
        let all = self.variants();

        Stats {
            hits: all.iter().map(|v| v.hits.load(Ordering::Relaxed)).sum(),
            sized: all.iter().map(|v| v.sized().len()).sum(),
            ..self.cache().1
        }
    }

    /// Returns all variants in the order in which they were compiled.
    pub fn variants(&self) -> Vec<Arc<Variant<C>>> {
        let mut all: Vec<_> = self.cache().0.values().flatten().cloned().collect();
        all.sort_unstable_by_key(|&(k, _)| k);

        all.into_iter().map(|(_, v)| v).collect()
    }

    /// Forgets all variants and the statistics.
    pub fn clear(&self) {
        // Constants may run code of the host when they go away, so the lock is gone then.
        let old = std::mem::take(&mut *self.cache());
        drop(old);
    }

    /// Checks what a launch gives for each parameter, and finds the variant for it.
    ///
    /// `types` are the type parameters that the launch names. Constants are up to the host:
    /// `constants` is their hash, and `same` tells whether others are equal. `build` makes a
    /// new variant with [`build`](Self::build).
    pub fn prepare<E: From<Fault>>(
        &self,
        grid: [u32; 3],
        args: &[Given],
        types: Vec<Option<Pick>>,
        constants: u64,
        same: impl Fn(&[C]) -> Result<bool, E>,
        build: impl FnOnce(&Key) -> Result<Variant<C>, E>,
    ) -> Result<Launch<C>, E> {
        let device = args.iter().find_map(|arg| match arg {
            Given::Tensor(x) => Some(x.device()),
            _ => None,
        });
        let text = "a launch needs an array, which tells the device";
        let fail = |e| self.fail(e);
        let device = device.ok_or_else(|| fail(Fault::Type(text.into())))?;

        let (key, Memory { arrays, copies }) = self.key(device, args, types).map_err(fail)?;
        let variant = self.variant(&key, constants, same, build)?;
        variant.check(grid).map_err(fail)?;

        let copies = changed(&variant.kernel, args, copies).map_err(fail)?;
        let mut words = (self.words(&key, args, &arrays, &variant.kernel)).map_err(fail)?;
        words.extend(variant.extents.iter().map(|&k| arrays[k].len() as u64));

        Ok(Launch {
            variant,
            grid,
            words,
            arrays,
            copies,
        })
    }

    /// Compiles the variant for arrays that do not overlap, and that are aligned to
    /// [`ALIGN`]. Arrays only tell their type here. The rest is as for
    /// [`prepare`](Self::prepare).
    pub fn compile<E: From<Fault>>(
        &self,
        device: &Device,
        args: &[Given],
        types: Vec<Option<Pick>>,
        constants: u64,
        same: impl Fn(&[C]) -> Result<bool, E>,
        build: impl FnOnce(&Key) -> Result<Variant<C>, E>,
    ) -> Result<Arc<Variant<C>>, E> {
        let (key, _) = self.key(device, args, types).map_err(|e| self.fail(e))?;

        self.variant(&key, constants, same, build)
    }

    /// Compares arguments with the parameters. Returns the key, and the memory of those arrays
    /// that exist.
    fn key(
        &self,
        device: &Device,
        args: &[Given],
        mut types: Vec<Option<Pick>>,
    ) -> Res<(Key, Memory)> {
        if args.len() != self.params.len() {
            return Fault::ty(format_args!(
                "takes {} arguments, not {}",
                self.params.len(),
                args.len()
            ));
        }

        let mut dtypes = Vec::with_capacity(args.len());
        let mut memory = Memory {
            arrays: Vec::with_capacity(args.len()),
            copies: Vec::new(),
        };

        for (Param { name, kind }, arg) in self.params.iter().zip(args) {
            let (elem, dtype, lanes) = match (kind, arg) {
                (Kind::Ptr { elem, .. }, Given::Tensor(x)) => {
                    if x.device() != device {
                        return Fault::value(format_args!("`{name}` is on another device"));
                    }

                    let done = memory.add(x);
                    done.map_err(|e| Fault::Device(format!("`{name}`: {e}")))?;

                    // The last axis has the lanes. Without axes there are none.
                    let lanes = x.shape().last().map_or(1, |&n| n);

                    (elem, Some(x.dtype()), Some(lanes))
                }

                (Kind::Ptr { elem, .. }, Given::Type(dtype)) => (elem, Some(*dtype), None),

                (Kind::Ptr { elem, .. }, Given::Open) => {
                    let dtype = elem.guess(&self.generics, &types).ok_or_else(|| {
                        Fault::Type(format!(
                            "give the type of `{name}`: compile(device, {name}=yl.f32)"
                        ))
                    })?;

                    (elem, Some(dtype), None)
                }

                (Kind::Scalar { elem, .. }, Given::Nums(list)) if elem.lanes.is_some() => {
                    (elem, None, Some(list.len()))
                }

                (Kind::Scalar { elem, .. }, Given::Num(_)) if elem.lanes.is_none() => continue,
                (Kind::Scalar { .. }, Given::Open) | (Kind::Const, _) => continue,

                (Kind::Ptr { .. }, _) => {
                    return Fault::ty(format_args!("`{name}`: an array is a tensor"));
                }

                (Kind::Scalar { .. }, _) => {
                    return Fault::ty(format_args!(
                        "`{name}`: a vector takes a number for each lane, and others one"
                    ));
                }
            };

            if let Some(dtype) = dtype {
                if !elem.dtypes.is_empty() && !elem.dtypes.contains(&dtype) {
                    return Err(unknown(name, &elem.dtypes, dtype));
                }
                dtypes.push(dtype);
            }

            if elem.is_open() {
                elem.meet(&self.generics, &mut types, name, dtype, lanes)
                    .map_err(Fault::Type)?;
            }
        }

        let arrays = &memory.arrays;
        let key = Key {
            device: device.clone(),
            dtypes,
            types: self.generics.finish(&types).map_err(Fault::Type)?,
            overlap: overlaps(arrays.iter()),
            aligned: (arrays.iter()).all(|a| a.addr().is_multiple_of(u64::from(ALIGN))),
        };

        Ok((key, memory))
    }

    /// Returns what the device takes for the arguments, but for the extents of arrays.
    fn words(&self, key: &Key, args: &[Given], arrays: &[Array], kernel: &Kernel) -> Res<Vec<u64>> {
        let mut out = Vec::with_capacity(kernel.source().params.len());
        let word = |k, arg| kernel.word(k, &arg).map_err(|e| Fault::Device(e.0));
        let mut arrays = arrays.iter();

        for (Param { name, kind }, arg) in self.params.iter().zip(args) {
            let (elem, range, list) = match (kind, arg) {
                (Kind::Const, _) => continue,

                (Kind::Ptr { .. }, Given::Tensor(_)) => {
                    let array = arrays.next().expect("one for each tensor");
                    out.push(word(out.len(), Arg::Array(array))?);
                    continue;
                }

                (Kind::Scalar { elem, range }, Given::Num(num)) => {
                    (elem, range, slice::from_ref(num))
                }
                (Kind::Scalar { elem, range }, Given::Nums(list)) => (elem, range, &list[..]),

                _ => return Fault::ty(format_args!("the argument `{name}` is missing")),
            };
            let dtype = elem.dtype(&key.types);

            for &num in list {
                let bits = match range.refuse(dtype, num) {
                    Some(text) => Err(Fault::Value(text)),
                    None => literal(dtype, num),
                };
                let bits = bits.map_err(|e| e.map(|text| format!("`{name}`: {text}")))?;

                out.push(word(out.len(), Arg::Bits(bits))?);
            }
        }

        Ok(out)
    }

    /// Finds a variant in the cache.
    fn find<E>(
        &self,
        hash: u64,
        key: &Key,
        same: &impl Fn(&[C]) -> Result<bool, E>,
    ) -> Result<Option<Arc<Variant<C>>>, E> {
        for k in 0.. {
            // The host may compare constants by code that switches threads or launches this
            // kernel again. The cache must not be locked then.
            let next = (self.cache().0.get(&hash)).and_then(|list| list.get(k).cloned());
            let Some((_, v)) = next else { break };

            if v.key == *key && same(&v.constants)? {
                return Ok(Some(v));
            }
        }

        Ok(None)
    }

    /// Finds a variant, or has it built.
    fn variant<E>(
        &self,
        key: &Key,
        constants: u64,
        same: impl Fn(&[C]) -> Result<bool, E>,
        build: impl FnOnce(&Key) -> Result<Variant<C>, E>,
    ) -> Result<Arc<Variant<C>>, E> {
        let mut hasher = FxHasher::default();
        (constants, key).hash(&mut hasher);
        let hash = hasher.finish();

        if let Some(found) = self.find(hash, key, &same)? {
            found.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(found);
        }
        self.cache().1.misses += 1;

        let start = Instant::now();
        let new = Arc::new(build(key)?);
        self.cache().1.seconds += start.elapsed().as_secs_f64();

        // Another thread may have been faster.
        if let Some(found) = self.find(hash, key, &same)? {
            return Ok(found);
        }

        let (known, stats) = &mut *self.cache();
        let list = known.entry(hash).or_default();
        list.push((stats.variants, new.clone()));
        stats.variants += 1;

        Ok(new)
    }

    /// Traces and compiles the kernel for a key. `body` gets what stands for the parameters,
    /// and may run twice: parameters come before anything else, and only the body tells
    /// which extents it needs. `compile` hands a kernel to the device.
    pub fn build<E: From<Fault>>(
        &self,
        key: &Key,
        constants: Vec<C>,
        mut body: impl FnMut(&Trace, Vec<Argument>) -> Result<(), E>,
        compile: impl FnOnce(&Func) -> Result<Arc<Kernel>>,
    ) -> Result<Variant<C>, E> {
        let mut needs = Vec::new();

        let traced = loop {
            let t = Trace::new(&self.name, self.math);
            let args = t.params(&self.params, &key.dtypes, &key.types, &needs);
            body(&t, args.map_err(|e| self.fail(e))?)?;

            let traced = t.finish();
            if traced.missing.is_empty() {
                break traced;
            }
            needs.extend(traced.missing);
        };

        let func = self.promise(traced.func, key);
        let kernel = compile(&func).map_err(|e| self.fail(Fault::Device(e.0)))?;

        let sizes = Sizes::new(&key.device, &kernel, traced.spans, needs.len());

        Ok(Variant {
            key: key.clone(),
            constants,
            sizes: sizes.filter(|_| self.sized).map(Arc::new),
            kernel,
            spans: traced.spans,
            hits: AtomicU64::new(0),
            extents: needs.into_iter().map(|(k, _)| k).collect(),
        })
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

/// Returns the arrays that a kernel changes in a copy. Fails if a copy would hide what the
/// kernel writes through another array.
fn changed(
    kernel: &Kernel,
    args: &[Given],
    copies: Vec<(usize, Tensor)>,
) -> Res<Vec<(Tensor, Tensor)>> {
    if copies.is_empty() {
        return Ok(Vec::new());
    }

    let tensors = args.iter().filter_map(|arg| match arg {
        Given::Tensor(x) => Some(x),
        _ => None,
    });
    let pointers = (kernel.source().params.iter().zip(kernel.access()))
        .filter(|(p, _)| matches!(p.kind, ParamKind::Ptr { .. }));
    let mut all = Vec::new();

    for (x, (_, access)) in tensors.zip(pointers) {
        let (memory, ..) = x.memory().map_err(|e| Fault::Device(e.0))?;
        all.push((
            x,
            memory,
            matches!(access, Some(Access::Write | Access::ReadWrite)),
        ));
    }

    let mut out = Vec::new();

    for (k, copy) in copies {
        let (x, memory, writes) = &all[k];
        let hides = |(j, (_, other, too)): (usize, &(_, Array, bool))| {
            j != k && (*writes || *too) && memory.overlaps(other)
        };
        if all.iter().enumerate().any(hides) {
            return Fault::value(
                "an array with gaps shares its memory with another argument: take a copy()",
            );
        }

        if *writes {
            out.push(((*x).clone(), copy));
        }
    }

    Ok(out)
}

#[cold]
fn unknown(name: &str, known: &[DType], dtype: DType) -> Fault {
    let names: Vec<&str> = known.iter().map(|d| d.name()).collect();

    Fault::Type(format!(
        "`{name}` takes {}, not {dtype}",
        names.join(" or ")
    ))
}
