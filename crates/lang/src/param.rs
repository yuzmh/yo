//! What a kernel says about its parameters.

use yo_yl::{Access, Builder, Param as Raw, Scalar, Val};

use crate::{
    DType, Fault, Generics, Num, Pick, Pointer, Res, Trace, Value, mem::Extent, trace::check_lanes,
};

/// The elements of an array or number: a type, a type parameter, or vectors of them.
///
/// `V` refers to a type parameter. In a kernel it is the position among them.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Elem<V = usize> {
    /// The types that are accepted, or none for all.
    pub dtypes: Vec<DType>,
    /// The type parameter that gives the type.
    pub var: Option<V>,
    /// The lanes, if the elements are vectors.
    pub lanes: Option<Lanes<V>>,
}

/// The number of lanes of a vector.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lanes<V = usize> {
    /// This one.
    Is(u32),
    /// The one that a type parameter gives.
    Var(V),
}

/// One type.
impl From<DType> for Elem {
    fn from(dtype: DType) -> Self {
        Self::from(&[dtype][..])
    }
}

/// One of several types, such as [`DType::FLOAT`], or any if there are none.
impl From<&[DType]> for Elem {
    fn from(dtypes: &[DType]) -> Self {
        Self {
            dtypes: dtypes.to_vec(),
            ..Self::default()
        }
    }
}

impl<V> Elem<V> {
    /// Returns the type that a type parameter stands for.
    pub fn var(v: V) -> Self {
        Self {
            dtypes: Vec::new(),
            var: Some(v),
            lanes: None,
        }
    }

    /// Returns vectors of these elements.
    pub fn vec(self, lanes: Lanes<V>) -> Self {
        Self {
            lanes: Some(lanes),
            ..self
        }
    }

    /// Returns the elements with other references to type parameters.
    pub fn map<W, E>(&self, mut f: impl FnMut(&V) -> Result<W, E>) -> Result<Elem<W>, E> {
        Ok(Elem {
            dtypes: self.dtypes.clone(),
            var: self.var.as_ref().map(&mut f).transpose()?,
            lanes: match &self.lanes {
                None => None,
                Some(Lanes::Is(n)) => Some(Lanes::Is(*n)),
                Some(Lanes::Var(v)) => Some(Lanes::Var(f(v)?)),
            },
        })
    }

    /// Returns the type and lanes, if no launch has to tell them.
    pub fn known(&self) -> Option<(DType, Option<u32>)> {
        match (&self.dtypes[..], &self.lanes) {
            (&[dtype], None) => Some((dtype, None)),
            (&[dtype], Some(Lanes::Is(n))) => Some((dtype, Some(*n))),
            _ => None,
        }
    }

    /// Returns whether there is something to compare or to give to type parameters.
    #[inline]
    pub fn is_open(&self) -> bool {
        self.var.is_some() || self.lanes.is_some()
    }
}

impl Elem {
    /// Returns the type, if nothing but the type parameters decides it.
    pub fn guess(&self, generics: &Generics, picks: &[Option<Pick>]) -> Option<DType> {
        if let &[one] = &self.dtypes[..] {
            return Some(one);
        }

        match generics.guess(self.var?, picks)? {
            Pick::Type(dtype) => Some(dtype),
            Pick::Int(_) => None,
        }
    }

    /// Returns the type of a number.
    pub fn dtype(&self, picks: &[Pick]) -> DType {
        match self.var.map(|k| picks[k]) {
            Some(Pick::Type(dtype)) => dtype,
            _ => self.dtypes[0],
        }
    }

    /// Returns the number of lanes. One that no vector can have is 0.
    pub fn count(&self, picks: &[Pick]) -> Option<u32> {
        match self.lanes.as_ref()? {
            Lanes::Is(n) => Some(*n),

            Lanes::Var(k) => match picks[*k] {
                Pick::Int(n) => Some(u32::try_from(n).unwrap_or(0)),
                Pick::Type(_) => Some(0),
            },
        }
    }

    /// Compares what the parameter `name` gets with its elements, and gives it to the type
    /// parameters.
    pub fn meet(
        &self,
        generics: &Generics,
        picks: &mut [Option<Pick>],
        name: &str,
        dtype: Option<DType>,
        lanes: Option<usize>,
    ) -> Result<(), String> {
        if let (Some(k), Some(dtype)) = (self.var, dtype) {
            generics.settle(picks, k, name, Pick::Type(dtype))?;
        }

        match (&self.lanes, lanes) {
            (Some(Lanes::Is(n)), Some(lanes)) if *n as usize != lanes => {
                Err(format!("`{name}` takes vectors of {n} lanes, not {lanes}"))
            }
            (Some(Lanes::Var(k)), Some(lanes)) => {
                generics.settle(picks, *k, name, Pick::Int(lanes as i64))
            }
            _ => Ok(()),
        }
    }
}

/// The least and the greatest integer that a launch may give.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Range {
    /// The least one, if not that of the type.
    pub min: Option<i64>,
    /// The greatest one, if not that of the type.
    pub max: Option<i64>,
}

impl Range {
    /// Every number.
    pub const ALL: Self = Self {
        min: None,
        max: None,
    };

    /// Returns the range from `min` to `max`.
    pub fn new(min: i64, max: i64) -> Self {
        Self {
            min: Some(min),
            max: Some(max),
        }
    }

    /// Returns the least and the greatest number of a type that are in the range.
    fn limits(self, dtype: DType) -> (i128, i128) {
        let (least, greatest) = dtype.limits();

        (
            self.min.map_or(least, i128::from),
            self.max.map_or(greatest, i128::from),
        )
    }

    /// Fails if a type has no such numbers.
    pub fn check(self, dtype: DType) -> Res<()> {
        if self == Self::ALL {
            return Ok(());
        }
        if dtype.is_float() {
            return Fault::ty(format!("only integers have min and max, not {dtype}"));
        }

        let (least, greatest) = dtype.limits();
        let (low, high) = self.limits(dtype);

        if low > high || low < least || high > greatest {
            return Fault::value(format!(
                "{low} to {high} is no range of {dtype}, which has {least} to {greatest}"
            ));
        }

        Ok(())
    }

    /// Returns why a number of a type is not in the range, if so.
    #[inline]
    pub fn refuse(self, dtype: DType, num: Num) -> Option<String> {
        if self.min.is_none() && self.max.is_none() {
            return None;
        }

        self.outside(dtype, num)
    }

    #[cold]
    fn outside(self, dtype: DType, num: Num) -> Option<String> {
        if let Err(e) = self.check(dtype) {
            return Some(e.to_string());
        }

        let Num::Int(v) = num else {
            return None;
        };
        let low = self.min.map_or(i128::MIN, i128::from);
        let high = self.max.map_or(i128::MAX, i128::from);
        if (low..=high).contains(&v) {
            return None;
        }

        Some(match (self.min, self.max) {
            (Some(min), Some(max)) => format!("{v} is not from {min} to {max}"),
            (Some(min), None) => format!("{v} is less than {min}"),
            _ => format!("{v} is greater than {high}"),
        })
    }

    /// Returns the range for the compiler, which knows only those with a sign.
    fn bounds(self, dtype: DType) -> Option<(i64, i64)> {
        // Launches refuse a range that the type does not have.
        if self == Self::ALL || self.check(dtype).is_err() {
            return None;
        }

        let most = (1i128 << (dtype.bits() - 1)) - 1;
        let (low, high) = self.limits(dtype);

        (high <= most).then_some((low as i64, high as i64))
    }
}

/// The greatest alignment that an array can promise, in bytes.
pub const ALIGN: u32 = 64;

/// What a launch gives for a parameter. `V` refers to a type parameter, as in [`Elem`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Kind<V = usize> {
    /// An array.
    Ptr {
        /// Its elements.
        elem: Elem<V>,
        /// The kernel writes no memory that this and another parameter share.
        noalias: bool,
        /// The first element is aligned to so many bytes: a power of two up to [`ALIGN`].
        align: u32,
    },

    /// A number, or one for each lane of a vector.
    Scalar {
        /// Its type.
        elem: Elem<V>,
        /// The numbers that a launch may give.
        range: Range,
    },

    /// Something that is known while the kernel is compiled.
    Const,
}

impl<V> Kind<V> {
    /// Fails if no array has the alignment, or no number the type and range.
    pub fn check(&self) -> Res<()> {
        match self {
            Self::Ptr { align, .. } if !align.is_power_of_two() || *align > ALIGN => Fault::value(
                format!("arrays are aligned to 1, 2, 4, ... or {ALIGN} bytes, not {align}"),
            ),

            Self::Scalar { elem, range } => match &elem.dtypes[..] {
                &[one] => range.check(one),
                [] if elem.var.is_some() => Ok(()),
                _ => Fault::ty(
                    "a number has one type: write a type parameter, as in def f[T: yl.Float](a: T)",
                ),
            },

            _ => Ok(()),
        }
    }

    /// Returns the elements of an array or number.
    #[inline]
    pub fn elem(&self) -> Option<&Elem<V>> {
        match self {
            Self::Ptr { elem, .. } | Self::Scalar { elem, .. } => Some(elem),
            Self::Const => None,
        }
    }

    /// Returns the kind with other references to type parameters.
    pub fn map<W, E>(&self, f: impl FnMut(&V) -> Result<W, E>) -> Result<Kind<W>, E> {
        Ok(match self {
            &Self::Ptr {
                ref elem,
                noalias,
                align,
            } => Kind::Ptr {
                elem: elem.map(f)?,
                noalias,
                align,
            },

            Self::Scalar { elem, range } => Kind::Scalar {
                elem: elem.map(f)?,
                range: *range,
            },

            Self::Const => Kind::Const,
        })
    }
}

/// One parameter of a kernel.
#[derive(Clone, Debug)]
pub struct Param {
    /// The name.
    pub name: String,
    /// What a launch gives.
    pub kind: Kind,
}

impl Param {
    /// Returns an array.
    pub fn ptr(name: &str, elem: impl Into<Elem>) -> Self {
        Self {
            name: name.into(),
            kind: Kind::Ptr {
                elem: elem.into(),
                noalias: false,
                align: 1,
            },
        }
    }

    /// Returns a number of one type.
    pub fn scalar(name: &str, elem: impl Into<Elem>) -> Self {
        Self {
            name: name.into(),
            kind: Kind::Scalar {
                elem: elem.into(),
                range: Range::ALL,
            },
        }
    }

    /// Returns an integer of one type, which is from `min` to `max`. The compiler relies on
    /// it, and launches check it.
    pub fn ranged(name: &str, elem: impl Into<Elem>, min: i64, max: i64) -> Self {
        Self {
            name: name.into(),
            kind: Kind::Scalar {
                elem: elem.into(),
                range: Range::new(min, max),
            },
        }
    }

    /// Returns a constant.
    pub fn constant(name: &str) -> Self {
        Self {
            name: name.into(),
            kind: Kind::Const,
        }
    }
}

/// What the body of a kernel gets for a parameter.
#[derive(Clone, Copy, Debug)]
pub enum Argument {
    /// An array.
    Pointer(Pointer),
    /// A number or vector.
    Value(Value),
    /// A constant, which the host knows.
    Const,
}

/// Parameters, which come before anything else in a kernel.
impl Trace {
    /// Adds an array. An index leads to a vector if there are `lanes`.
    pub fn pointer(&self, name: &str, dtype: DType, lanes: Option<u32>) -> Res<Pointer> {
        lanes.map_or(Ok(()), check_lanes)?;
        self.early()?;

        let (val, k) = self.emit(|b| {
            let params = &b.func().params;
            let k = (params.iter()).filter(|p| matches!(p.kind, yo_yl::ParamKind::Ptr { .. }));
            let k = k.count();

            (b.param(Raw::ptr(name, dtype.elem, Access::ReadWrite)), k)
        });

        Ok(Pointer {
            dtype,
            lanes,
            scope: self.scope(),
            val,
            extent: Extent::Param(k),
        })
    }

    /// Fails if the kernel has other values than parameters.
    fn early(&self) -> Res<()> {
        if self.emit(|b| b.func().len() > b.func().params.len()) {
            return Fault::value("parameters come before anything else in a kernel");
        }

        Ok(())
    }

    /// Adds a number.
    pub fn scalar(&self, name: &str, dtype: DType, range: Range) -> Res<Value> {
        range.check(dtype)?;
        self.early()?;

        Ok(self.wrap(self.emit(|b| number(b, name, dtype, range)), dtype))
    }

    /// Adds parameters. `dtypes` are the types of the arrays, `types` stand for the type
    /// parameters, and `sizes` lists what [`Traced::missing`](crate::Traced) had before.
    pub fn params(
        &self,
        params: &[Param],
        dtypes: &[DType],
        types: &[Pick],
        sizes: &[(usize, Scalar)],
    ) -> Res<Vec<Argument>> {
        self.early()?;

        let arrays = params.iter().filter(|p| matches!(p.kind, Kind::Ptr { .. }));
        let mut dtypes = dtypes.iter();
        let mut out = Vec::with_capacity(params.len());
        // Vectors consist of several parameters, and all of these come first.
        let mut vectors = Vec::new();

        for Param { name, kind } in params {
            out.push(match kind {
                Kind::Ptr { elem, .. } => {
                    let dtype = *dtypes.next().expect("one for each array");
                    Argument::Pointer(self.pointer(name, dtype, elem.count(types))?)
                }

                Kind::Scalar { elem, range } => {
                    let dtype = elem.dtype(types);

                    if let Some(n) = elem.count(types) {
                        check_lanes(n)?;
                        let lanes = (0..n).map(|k| format!("{name}.{k}"));
                        let lanes =
                            lanes.map(|name| self.emit(|b| number(b, &name, dtype, *range)));
                        vectors.push((out.len(), lanes.collect::<Vec<Val>>(), dtype));

                        Argument::Const
                    } else {
                        // A range that does not fit the type is an error of the launch,
                        // which tells the number.
                        let v = self.emit(|b| number(b, name, dtype, *range));
                        Argument::Value(self.wrap(v, dtype))
                    }
                }

                Kind::Const => Argument::Const,
            });
        }

        for &(k, elem) in sizes {
            let name = &arrays.clone().nth(k).expect("the array exists").name;
            self.declare(k, name, elem);
        }

        for (at, vals, dtype) in vectors {
            out[at] = Argument::Value(self.pack(&vals, dtype)?);
        }

        Ok(out)
    }

    /// Adds the parameter for the number of elements of an array.
    fn declare(&self, k: usize, name: &str, elem: Scalar) {
        let max = if elem == Scalar::I32 {
            i64::from(i32::MAX)
        } else {
            i64::MAX
        };

        let v = self.emit(|b| b.param(Raw::ranged(&format!("{name}.size"), elem, 0, max)));
        self.0.sizes.borrow_mut().push((k, elem, v));
    }
}

fn number(b: &mut Builder, name: &str, dtype: DType, range: Range) -> Val {
    b.param(match range.bounds(dtype) {
        Some((min, max)) => Raw::ranged(name, dtype.elem, min, max),
        None => Raw::scalar(name, dtype.elem),
    })
}
