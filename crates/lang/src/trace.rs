//! Kernels under construction, and their values.

use std::{
    cell::{Cell, RefCell},
    fmt,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

use yo_yl::{Blk, Builder, Class, Flags, Func, Op, Scalar, Shape, Ty, Val};

use crate::{DType, Element, Num};

/// Relaxations of floating-point operations that keep the meaning of NaN and infinity.
pub const FAST: Flags =
    Flags(Flags::NSZ.0 | Flags::ARCP.0 | Flags::CONTRACT.0 | Flags::REASSOC.0 | Flags::AFN.0);

/// The number of the last scope. Numbers are never used twice, so that a value cannot
/// be taken for one of another kernel.
static SCOPE: AtomicU64 = AtomicU64::new(0);

/// Why an operation is impossible.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Fault {
    /// Types that do not fit.
    Type(String),
    /// Numbers or shapes that do not fit.
    Value(String),
    /// What a device cannot do.
    Device(String),
}

/// The result of an operation of a kernel.
pub type Res<T, E = Fault> = Result<T, E>;

impl Fault {
    /// Returns the error for types that do not fit.
    pub fn ty<T>(text: impl fmt::Display) -> Res<T> {
        Err(Self::Type(text.to_string()))
    }

    /// Returns the error for numbers or shapes that do not fit.
    pub fn value<T>(text: impl fmt::Display) -> Res<T> {
        Err(Self::Value(text.to_string()))
    }

    /// Returns the text.
    pub fn text(&self) -> &str {
        match self {
            Self::Type(text) | Self::Value(text) | Self::Device(text) => text,
        }
    }

    /// Returns the error with another text, which `f` makes of the old one.
    pub fn map(self, f: impl FnOnce(String) -> String) -> Self {
        match self {
            Self::Type(text) => Self::Type(f(text)),
            Self::Value(text) => Self::Value(f(text)),
            Self::Device(text) => Self::Device(f(text)),
        }
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.text())
    }
}

impl std::error::Error for Fault {}

/// A value that a kernel computes: a scalar, a vector or a tile.
///
/// It is only a name. The kernel that made it knows the rest, and refuses the values of
/// others.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Value {
    /// The type of the elements.
    pub dtype: DType,

    /// The number of the scope that made it.
    pub(crate) scope: u64,
    pub(crate) val: Val,
}

/// What operations take: a value of the kernel, or a number whose type is still open.
#[derive(Clone, Copy, Debug)]
pub enum Operand {
    /// A value of the kernel.
    Traced(Value),
    /// A number, which takes the type of the others.
    Num(Num),
}

impl Operand {
    /// Returns the type. Numbers have the one they take if nothing else decides.
    pub fn dtype(self) -> DType {
        match self {
            Self::Traced(v) => v.dtype,
            Self::Num(n) => n.dtype(),
        }
    }
}

impl From<Value> for Operand {
    fn from(v: Value) -> Self {
        Self::Traced(v)
    }
}

impl From<Num> for Operand {
    fn from(n: Num) -> Self {
        Self::Num(n)
    }
}

impl<T: Element + Into<Num>> From<T> for Operand {
    fn from(n: T) -> Self {
        Self::Num(n.into())
    }
}

/// A kernel under construction.
///
/// Each method appends instructions, and checks the rules of the language first: which
/// types mix, and how shapes broadcast. Clones add to the same kernel.
#[derive(Clone)]
pub struct Trace(pub(crate) Rc<State>);

pub(crate) struct State {
    builder: RefCell<Builder>,

    /// The numbers of the open blocks, outermost first. Values of others are lost.
    scopes: RefCell<Vec<u64>>,

    /// Relaxations of floating-point operations.
    pub math: Flags,

    /// The greatest number of indices that a group owns along each axis.
    pub spans: Cell<[u32; 3]>,

    /// The parameters that hold the extents of arrays: which array, and the type.
    pub sizes: RefCell<Vec<(usize, Scalar, Val)>>,

    /// Extents that the kernel needs, but that have no parameter yet.
    pub missing: RefCell<Vec<(usize, Scalar)>>,
}

/// A complete kernel, and what its launches have to know.
#[derive(Debug)]
pub struct Traced {
    /// The kernel.
    pub func: Func,

    /// The greatest number of indices that a group owns along each axis. The product with
    /// the grid has to fit into an i32.
    pub spans: [u32; 3],

    /// The arrays, by their position among the pointers, whose number of elements the
    /// kernel asks for, but that [`Trace::params`] did not declare. The kernel is wrong if
    /// there are any, and has to be traced again.
    pub missing: Vec<(usize, Scalar)>,
}

impl Trace {
    /// Starts a kernel, whose operations on floats have the relaxations `math`:
    /// [`Flags::NONE`] or [`FAST`].
    pub fn new(name: &str, math: Flags) -> Self {
        Self(Rc::new(State {
            builder: RefCell::new(Builder::new(name)),
            scopes: RefCell::new(vec![new_scope()]),
            math,
            spans: Cell::new([1; 3]),
            sizes: RefCell::default(),
            missing: RefCell::default(),
        }))
    }

    /// Returns the kernel. Clones of the trace are empty then, and know none of its values.
    pub fn finish(self) -> Traced {
        self.0.scopes.replace(vec![new_scope()]);
        self.0.sizes.take();

        Traced {
            func: self.0.builder.replace(Builder::new("")).finish(),
            spans: self.0.spans.replace([1; 3]),
            missing: self.0.missing.take(),
        }
    }

    /// Calls `f` with the builder of the kernel. Nothing in `f` may use the trace.
    pub(crate) fn emit<T>(&self, f: impl FnOnce(&mut Builder) -> T) -> T {
        f(&mut self.0.builder.borrow_mut())
    }

    /// Returns the name of the kernel.
    pub fn name(&self) -> String {
        self.emit(|b| b.func().name.clone())
    }

    pub(crate) fn ty(&self, v: Val) -> Ty {
        self.emit(|b| b.ty(v))
    }

    /// Returns the bits of a constant.
    pub(crate) fn known(&self, v: Val) -> Option<u64> {
        self.emit(|b| b.func().bits(v))
    }

    // Scopes.

    /// Calls `f`, which adds to another block. The kernel goes on in the current one after
    /// it, also if `f` fails: the host may handle the error.
    pub(crate) fn within<T, E>(&self, at: Blk, f: impl FnOnce() -> Res<T, E>) -> Res<T, E> {
        self.0.scopes.borrow_mut().push(new_scope());
        let outer = self.emit(|b| b.enter(at));

        let out = f();

        self.emit(|b| b.enter(outer));
        self.0.scopes.borrow_mut().pop();

        out
    }

    /// Returns whether this is inside of a loop or condition.
    pub(crate) fn is_inside(&self) -> bool {
        self.0.scopes.borrow().len() > 1
    }

    /// Returns the number of the current scope.
    pub(crate) fn scope(&self) -> u64 {
        *(self.0.scopes.borrow().last()).expect("the kernel is a scope")
    }

    /// Fails if what a scope made is not visible here.
    pub(crate) fn see(&self, scope: u64) -> Res<()> {
        if self.0.scopes.borrow().contains(&scope) {
            return Ok(());
        }

        Fault::value(
            "the value comes from another kernel, or from inside of a loop or condition. \
             Only variables that a loop or condition assigns keep their values after it",
        )
    }

    /// Fails if an operand is no number, and no value that is visible here.
    pub fn check(&self, x: impl Into<Operand>) -> Res<()> {
        match x.into() {
            Operand::Traced(v) => self.see(v.scope),
            Operand::Num(_) => Ok(()),
        }
    }

    pub(crate) fn wrap(&self, val: Val, dtype: DType) -> Value {
        Value {
            scope: self.scope(),
            val,
            dtype,
        }
    }

    // Operands.

    /// Returns an operand in its own type.
    pub(crate) fn plain(&self, x: Operand) -> Res<Val> {
        self.convert(x, x.dtype())
    }

    /// Returns an operand in another type, if that loses nothing.
    pub(crate) fn convert(&self, x: Operand, to: DType) -> Res<Val> {
        let v = match x {
            Operand::Num(n) => {
                let bits = literal(to, n)?;
                return Ok(self.emit(|b| b.bits(Ty::scalar(to.elem), bits)));
            }
            Operand::Traced(v) => v,
        };
        self.see(v.scope)?;

        if !to.holds(v.dtype) {
            return Fault::ty(format!(
                "{0} does not become {1} on its own, since {1} lacks some values of {0}: \
                 write yl.{1}(x)",
                v.dtype, to
            ));
        }

        Ok(self.emit(|b| crate::emit::cast(b, v.val, v.dtype, to)))
    }

    /// Returns the common type of operands. Numbers follow the values of the kernel.
    pub(crate) fn join(&self, args: &[Operand]) -> Res<DType> {
        let traced = args.iter().filter_map(|x| match x {
            Operand::Traced(v) => Some(v.dtype),
            Operand::Num(_) => None,
        });

        // If one type holds all others, this ends with it.
        let wider = |old: DType, new: DType| if new.holds(old) { new } else { old };
        let Some(dtype) = traced.clone().reduce(wider) else {
            // Numbers alone have the richest type among them.
            let any = |d: &DType| args.iter().any(|x| x.dtype() == *d);
            let known = [DType::F32, DType::I32].into_iter().find(any);

            return Ok(known.unwrap_or(DType::U1));
        };

        if let Some(other) = { traced }.find(|&d| !dtype.holds(d)) {
            return Fault::ty(format!(
                "{dtype} and {other} do not mix, since neither has all values of the other: \
                 convert one, as in yl.{dtype}(x)"
            ));
        }

        Ok(dtype)
    }

    /// Converts operands to their common type.
    pub(crate) fn unify<const N: usize>(&self, args: [Operand; N]) -> Res<(DType, [Val; N])> {
        let dtype = self.join(&args)?;

        Ok((dtype, self.convert_all(args, dtype)?))
    }

    /// Returns operands in another type, if that loses nothing.
    pub(crate) fn convert_all<const N: usize>(
        &self,
        args: [Operand; N],
        to: DType,
    ) -> Res<[Val; N]> {
        let mut out = [Val::NONE; N];
        for (v, x) in out.iter_mut().zip(args) {
            *v = self.convert(x, to)?;
        }

        Ok(out)
    }

    /// Converts operands to their common type and shape.
    pub(crate) fn alike<const N: usize>(&self, args: [Operand; N]) -> Res<(DType, [Val; N])> {
        let (dtype, mut args) = self.unify(args)?;
        self.fit(&mut args)?;

        Ok((dtype, args))
    }

    // Shapes.

    /// Returns a shape in words.
    pub(crate) fn describe(&self, ty: Ty) -> String {
        if ty.is_tile() {
            format!("a tile of shape {:?}", self.shape(ty).dims())
        } else if ty.is_vector() {
            format!("a vector of {} lanes", ty.lanes())
        } else {
            "a scalar".into()
        }
    }

    pub(crate) fn shape(&self, ty: Ty) -> Shape {
        self.emit(|b| *b.func().shape(ty))
    }

    /// Returns the shape that both broadcast to, as a type with any elements.
    pub(crate) fn common(&self, a: Ty, b: Ty) -> Res<Ty> {
        if fits(a, b) || b.is_scalar() {
            return Ok(a);
        }
        if a.is_scalar() {
            return Ok(b);
        }

        if a.is_tile()
            && b.is_tile()
            && let Some(shape) = self.shape(a).broadcast(&self.shape(b))
        {
            return Ok(self.emit(|b| b.tile(a.elem(), shape.dims())));
        }

        Fault::value(format!(
            "{} and {} do not broadcast to one shape",
            self.describe(a),
            self.describe(b)
        ))
    }

    /// Broadcasts values to their common shape.
    pub(crate) fn fit(&self, vals: &mut [Val]) -> Res<()> {
        let mut ty = self.ty(vals[0]);
        for &v in &vals[1..] {
            ty = self.common(ty, self.ty(v))?;
        }

        for v in vals {
            *v = self.emit(|b| b.broadcast(*v, ty));
        }

        Ok(())
    }

    /// Returns the type of tiles with the given extents.
    pub(crate) fn tile(&self, elem: Scalar, dims: &[u32]) -> Res<Ty> {
        if self.emit(|b| b.func().threads) > 1 {
            return Fault::value(
                "tiles belong to the whole group, so a kernel with yl.group(threads=...) \
                 cannot use them: write it with scalars and vectors",
            );
        }
        if Shape::new(dims).is_none() {
            return Fault::value(format!(
                "a tile has 1 to 4 positive dimensions and less than 2^32 elements, not {dims:?}"
            ));
        }

        Ok(self.emit(|b| b.tile(elem, dims)))
    }

    /// Appends an operation on elements with the relaxations of the kernel.
    pub(crate) fn elem(&self, op: Op, args: &[Val]) -> Val {
        let math = self.0.math;
        let flags = match op {
            // The fast one fails for bases that are not positive.
            Op::Pow => Flags(math.0 & !Flags::AFN.0),
            _ if op.has(Class::FLOAT) => math,
            _ => Flags::NONE,
        };

        self.emit(|b| b.elem(op, args, flags))
    }
}

fn new_scope() -> u64 {
    SCOPE.fetch_add(1, Ordering::Relaxed) + 1
}

/// Returns the bits of a number of the host in a type, or why the type has no such
/// number. A float takes the nearest value.
#[inline]
pub fn literal(dtype: DType, num: Num) -> Res<u64> {
    dtype.encode(num).map_err(|text| match num {
        Num::Real(_) => Fault::Type(format!(
            "{text}: convert it, or the other side with yl.f32(...)"
        )),
        _ => Fault::Value(text),
    })
}

/// Returns the type of vectors.
pub(crate) fn vector(elem: Scalar, lanes: u32) -> Res<Ty> {
    check_lanes(lanes)?;

    Ok(Ty::vector(elem, lanes))
}

/// Fails if vectors cannot have so many lanes.
pub fn check_lanes(lanes: u32) -> Res<()> {
    if !(2..=64).contains(&lanes) {
        return Fault::value(format!("vectors have 2 to 64 lanes, not {lanes}"));
    }

    Ok(())
}

/// Returns whether both types have the same lanes or shape.
pub(crate) fn fits(a: Ty, b: Ty) -> bool {
    a == b.with(a.elem())
}
