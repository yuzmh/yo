//! The kernel that is being traced.
//!
//! While Python runs the body of a kernel, each operation on a traced value appends
//! instructions to the [`Trace`] of this thread. The methods here give the rules of
//! the language: which types mix, how shapes broadcast, and which operation of
//! Yolang stands for one of Python.

use std::{
    cell::RefCell,
    fmt::Display,
    sync::atomic::{AtomicU64, Ordering},
};

use pyo3::{
    create_exception,
    exceptions::{PyBaseException, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::PyBool,
};
use yo_yl::{Blk, Builder, Class, Flags, Func, Inst, Op, Scalar, Shape, Ty, Val};

use crate::{
    dtype::{DType, Num},
    flow::Undefined,
    val::Value,
};

create_exception!(
    yo,
    Untraceable,
    PyBaseException,
    "A traced value steers Python. The kernel is traced again with its control flow rewritten."
);

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

/// The number of the last scope. Numbers are never used twice, so that a value cannot
/// be taken for one of another kernel.
static SCOPE: AtomicU64 = AtomicU64::new(0);

/// Why an operation is impossible. [`with`] adds the place in the source.
pub enum Fault {
    /// Types that do not fit.
    Type(String),
    /// Numbers or shapes that do not fit.
    Value(String),
    /// An error that Python raised.
    Raised(PyErr),
}

impl From<PyErr> for Fault {
    fn from(e: PyErr) -> Self {
        Self::Raised(e)
    }
}

/// Outside of the code of a kernel, where there is no place to add.
impl From<Fault> for PyErr {
    fn from(fault: Fault) -> Self {
        match fault {
            Fault::Type(text) => PyTypeError::new_err(text),
            Fault::Value(text) => PyValueError::new_err(text),
            Fault::Raised(e) => e,
        }
    }
}

impl Fault {
    pub fn ty<T>(text: impl Display) -> Res<T> {
        Err(Self::Type(text.to_string()))
    }

    pub fn value<T>(text: impl Display) -> Res<T> {
        Err(Self::Value(text.to_string()))
    }

    fn raise(self, py: Python<'_>, kernel: &str) -> PyErr {
        let at = |text| format!("kernel `{kernel}`, {}: {text}", place(py));

        match self {
            Self::Type(text) => PyTypeError::new_err(at(text)),
            Self::Value(text) => PyValueError::new_err(at(text)),
            Self::Raised(e) => e,
        }
    }
}

pub type Res<T> = Result<T, Fault>;

/// Returns the file and line of the Python code that runs.
fn place(py: Python<'_>) -> String {
    let find = || -> PyResult<String> {
        let frame = py.import("sys")?.getattr("_getframe")?.call0()?;
        let file: String = (frame.getattr("f_code")?.getattr("co_filename")?).extract()?;
        let line: u32 = frame.getattr("f_lineno")?.extract()?;

        Ok(format!("{file}:{line}"))
    };

    find().unwrap_or_else(|_| "unknown line".into())
}

/// Calls `f` with the kernel under construction.
pub fn with<T>(py: Python<'_>, f: impl FnOnce(&mut Trace) -> Res<T>) -> PyResult<T> {
    TRACE.with_borrow_mut(|slot| {
        let trace = slot.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("this works only while a kernel is compiled, in its body")
        })?;

        f(trace).map_err(|e| e.raise(py, &trace.b.func().name))
    })
}

/// Returns the error for Python code that needs the value of something traced. It has
/// the kernel traced again, if there is one.
pub fn untraceable(text: &'static str) -> PyErr {
    if is_active() {
        Untraceable::new_err(text)
    } else {
        PyTypeError::new_err(text)
    }
}

/// Returns whether a kernel is being traced on this thread.
pub fn is_active() -> bool {
    TRACE.with_borrow(Option::is_some)
}

/// Runs Python code that adds to `trace`, and returns what it gave with the trace.
pub fn run<T>(trace: Trace, f: impl FnOnce() -> PyResult<T>) -> PyResult<(T, Trace)> {
    /// Brings back the kernel that was traced before, even if `f` panics.
    struct Outer(Option<Trace>);

    impl Drop for Outer {
        fn drop(&mut self) {
            TRACE.set(self.0.take());
        }
    }

    let _outer = Outer(TRACE.replace(Some(trace)));
    let out = f()?;
    let trace = TRACE.take().expect("only this function removes it");

    Ok((out, trace))
}

/// An operand: a traced value, or a number whose type is still open.
#[derive(Clone, Copy)]
pub enum Operand {
    Traced(Val, DType),
    Num(Num),
}

/// An operation of Python whose meaning depends on the type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arith {
    Add,
    Sub,
    Mul,
    Div,
    Quot,
    Rem,
    Min,
    Max,
    And,
    Or,
    Xor,
    Eq,
    Ne,
    Lt,
    Le,
    MulHi,
    AddSat,
    SubSat,
}

impl Arith {
    /// Returns the operation for a type, if it has one.
    fn op(self, ty: DType) -> Option<Op> {
        let (float, signed) = (ty.is_float(), ty.signed);
        let choose = |s, u| Some(if signed { s } else { u });

        match self {
            Self::Add if float => Some(Op::FAdd),
            Self::Sub if float => Some(Op::FSub),
            Self::Mul if float => Some(Op::FMul),
            Self::Div if float => Some(Op::FDiv),
            Self::Min if float => Some(Op::FMin),
            Self::Max if float => Some(Op::FMax),
            Self::Eq if float => Some(Op::FEq),
            Self::Ne if float => Some(Op::FNe),
            Self::Lt if float => Some(Op::FLt),
            Self::Le if float => Some(Op::FLe),
            _ if float => None,

            Self::Div => None,
            Self::Add => Some(Op::Add),
            Self::Sub => Some(Op::Sub),
            Self::Mul => Some(Op::Mul),
            Self::And => Some(Op::And),
            Self::Or => Some(Op::Or),
            Self::Xor => Some(Op::Xor),
            Self::Eq => Some(Op::Eq),
            Self::Ne => Some(Op::Ne),
            Self::Quot => choose(Op::SDiv, Op::UDiv),
            Self::Rem => choose(Op::SRem, Op::URem),
            Self::Min => choose(Op::SMin, Op::UMin),
            Self::Max => choose(Op::SMax, Op::UMax),
            Self::Lt => choose(Op::Slt, Op::Ult),
            Self::Le => choose(Op::Sle, Op::Ule),
            Self::MulHi => choose(Op::MulHiS, Op::MulHiU),
            Self::AddSat => choose(Op::SAddSat, Op::UAddSat),
            Self::SubSat => choose(Op::SSubSat, Op::USubSat),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Quot => "yl.quot",
            Self::Rem => "yl.rem",
            Self::Min => "minimum",
            Self::Max => "maximum",
            Self::And => "&",
            Self::Or => "|",
            Self::Xor => "^",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::MulHi => "yl.mulhi",
            Self::AddSat => "yl.add_sat",
            Self::SubSat => "yl.sub_sat",
        }
    }

    /// Returns the operation with a name of a reduction, scan or atomic.
    pub fn monoid(name: &str) -> Res<Self> {
        Ok(match name {
            "add" => Self::Add,
            "mul" => Self::Mul,
            "min" => Self::Min,
            "max" => Self::Max,
            "and" => Self::And,
            "or" => Self::Or,
            "xor" => Self::Xor,
            _ => {
                return Fault::value(format!(
                    "\"{name}\" is no operation: use add, mul, min, max, and, or or xor"
                ));
            }
        })
    }
}

/// A kernel under construction.
pub struct Trace {
    pub b: Builder,

    /// The numbers of the open blocks, outermost first. Values of others are lost.
    scopes: Vec<u64>,

    /// Relaxations of floating-point operations.
    pub math: Flags,

    /// The greatest number of indices that a group owns along each axis.
    pub spans: [u32; 3],

    /// The parameters that hold the extents of pointers: which pointer, and the type.
    pub extents: Vec<(usize, Scalar, Val)>,

    /// Extents that the kernel needs, but that have no parameter yet.
    pub missing: Vec<(usize, Scalar)>,
}

impl Trace {
    pub fn new(b: Builder, math: Flags) -> Self {
        Self {
            b,
            scopes: vec![SCOPE.fetch_add(1, Ordering::Relaxed) + 1],
            math,
            spans: [1; 3],
            extents: Vec::new(),
            missing: Vec::new(),
        }
    }

    pub fn func(&self) -> &Func {
        self.b.func()
    }

    pub fn ty(&self, v: Val) -> Ty {
        self.b.ty(v)
    }

    // Scopes.

    /// Starts a block, and returns the one before.
    pub fn enter(&mut self, at: Blk) -> Blk {
        self.scopes.push(SCOPE.fetch_add(1, Ordering::Relaxed) + 1);
        self.b.enter(at)
    }

    /// Goes back to the block that [`enter`](Self::enter) returned.
    pub fn leave(&mut self, to: Blk) {
        self.scopes.pop();
        self.b.enter(to);
    }

    /// Returns the number of the current scope.
    pub fn scope(&self) -> u64 {
        *self.scopes.last().expect("the kernel is a scope")
    }

    /// Fails if a value of another scope is not visible here.
    pub fn check_scope(&self, scope: u64) -> Res<()> {
        if self.scopes.contains(&scope) {
            return Ok(());
        }

        Fault::value(
            "the value comes from another kernel, or from inside of a loop or condition. \
             Only variables that a loop or condition assigns keep their values after it",
        )
    }

    pub fn wrap(&self, val: Val, dtype: DType) -> Value {
        Value {
            scope: self.scope(),
            val,
            dtype,
        }
    }

    // Operands.

    /// Reads a traced value or a number.
    pub fn operand(&self, obj: &Bound<'_, PyAny>) -> Res<Operand> {
        if let Ok(v) = obj.cast::<Value>() {
            let v = v.get();
            self.check_scope(v.scope)?;

            return Ok(Operand::Traced(v.val, v.dtype));
        }

        if let Some(num) = Num::read(obj)? {
            return Ok(Operand::Num(num));
        }
        if let Ok(v) = obj.cast::<Undefined>() {
            return Fault::value(v.get().text());
        }

        Fault::ty(format!(
            "{} is neither a traced value nor a number",
            obj.get_type().name()?
        ))
    }

    /// Returns the type of an operand. Numbers have the one they take by default.
    pub fn dtype(&self, x: Operand) -> DType {
        match x {
            Operand::Traced(_, d) => d,
            Operand::Num(n) => n.dtype(),
        }
    }

    /// Returns an operand in another type, if that loses nothing.
    pub fn convert(&mut self, x: Operand, to: DType) -> Res<Val> {
        match x {
            Operand::Num(n) => {
                let bits = to.bits(n).map_err(Fault::Value)?;
                Ok(self.b.bits(Ty::scalar(to.elem), bits))
            }

            Operand::Traced(v, from) if to.holds(from) => Ok(self.change(v, from, to)),

            Operand::Traced(_, from) => Fault::ty(format!(
                "{0} does not become {1} on its own, since {1} lacks some values of {0}: \
                 write yl.{1}(x)",
                from.name(),
                to.name()
            )),
        }
    }

    /// Returns the common type of operands. Numbers follow the traced values.
    pub fn join(&self, args: &[Operand]) -> Res<DType> {
        let mut dtype: Option<DType> = None;

        for &x in args {
            let Operand::Traced(_, d) = x else { continue };
            let Some(old) = dtype else {
                dtype = Some(d);
                continue;
            };

            dtype = Some(match old.join(d) {
                Some(d) => d,
                None => {
                    return Fault::ty(format!(
                        "{} and {} do not mix, since neither has all values of the other: \
                         convert one, as in yl.{}(x)",
                        old.name(),
                        d.name(),
                        old.name()
                    ));
                }
            });
        }

        Ok(dtype.unwrap_or_else(|| {
            let any = |d| args.iter().any(|&x| self.dtype(x) == d);

            if any(DType::F32) {
                DType::F32
            } else if any(DType::I32) {
                DType::I32
            } else {
                DType::U1
            }
        }))
    }

    /// Converts operands to their common type.
    pub fn unify<const N: usize>(&mut self, args: [Operand; N]) -> Res<(DType, [Val; N])> {
        let dtype = self.join(&args)?;

        let mut out = [Val::NONE; N];
        for (v, x) in out.iter_mut().zip(args) {
            *v = self.convert(x, dtype)?;
        }

        Ok((dtype, out))
    }

    // Shapes.

    /// Returns a shape as Python writes it.
    pub fn shape_text(&self, ty: Ty) -> String {
        if ty.is_tile() {
            format!("a tile of shape {:?}", self.func().shape(ty).dims())
        } else if ty.is_vector() {
            format!("a vector of {} lanes", ty.lanes())
        } else {
            "a scalar".into()
        }
    }

    /// Returns the shape that both broadcast to, as a type with any elements.
    pub fn common(&mut self, a: Ty, b: Ty) -> Res<Ty> {
        if fits(a, b) || b.is_scalar() {
            return Ok(a);
        }
        if a.is_scalar() {
            return Ok(b);
        }

        if a.is_tile() && b.is_tile() {
            let f = self.func();
            if let Some(shape) = f.shape(a).broadcast(f.shape(b)) {
                return Ok(self.b.tile(a.elem(), shape.dims()));
            }
        }

        Fault::value(format!(
            "{} and {} do not broadcast to one shape",
            self.shape_text(a),
            self.shape_text(b)
        ))
    }

    /// Broadcasts values to their common shape.
    pub fn fit(&mut self, vals: &mut [Val]) -> Res<()> {
        let mut ty = self.ty(vals[0]);
        for &v in &vals[1..] {
            ty = self.common(ty, self.ty(v))?;
        }

        for v in vals {
            *v = self.b.broadcast(*v, ty);
        }

        Ok(())
    }

    /// Returns the type of tiles with the given extents.
    pub fn tile(&mut self, elem: Scalar, dims: &[u32]) -> Res<Ty> {
        if self.func().threads > 1 {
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

        Ok(self.b.tile(elem, dims))
    }

    /// Returns the type of a vector.
    pub fn vector(&self, elem: Scalar, lanes: u32) -> Res<Ty> {
        check_lanes(lanes)?;

        Ok(Ty::vector(elem, lanes))
    }

    /// Returns a vector of scalars that have its type already.
    pub fn pack(&mut self, vals: &[Val], dtype: DType) -> Res<Value> {
        let ty = self.vector(dtype.elem, vals.len() as u32)?;
        let mut out = self.b.bits(ty, 0);

        for (k, &v) in vals.iter().enumerate() {
            if !self.ty(v).is_scalar() {
                return Fault::ty("a vector consists of scalars");
            }

            out = (self.b).push(Inst::new(Op::Insert, ty, &[out, v]).with_imm(k as u32));
        }

        Ok(self.wrap(out, dtype))
    }

    /// Returns the extents of a tile, or fails for others.
    pub fn dims(&self, v: Val) -> Res<Vec<u32>> {
        let ty = self.ty(v);
        if !ty.is_tile() {
            return Fault::ty(format!("this needs a tile, not {}", self.shape_text(ty)));
        }

        Ok(self.func().shape(ty).dims().to_vec())
    }

    /// Returns the number of an axis, which counts from the end if it is negative.
    pub fn axis(axis: i64, rank: usize) -> Res<usize> {
        let at = if axis < 0 { axis + rank as i64 } else { axis };
        if at < 0 || at >= rank as i64 {
            return Fault::value(format!("there is no axis {axis} among {rank}"));
        }

        Ok(at as usize)
    }

    pub fn reshape(&mut self, v: Val, dims: &[i64]) -> Res<Val> {
        let from = self.ty(v);
        if from.is_vector() {
            return Fault::ty("a vector has no shape to change");
        }

        let count = i64::from(self.func().count(from));
        let known: i64 = dims.iter().filter(|&&d| d != -1).product();
        let open = dims.iter().filter(|&&d| d == -1).count();
        let fits = match open {
            0 => known == count,
            1 => known > 0 && count % known == 0,
            _ => false,
        };

        if !fits || dims.iter().any(|&d| d < -1 || d == 0) {
            return Fault::value(format!("{count} elements do not have the shape {dims:?}"));
        }

        let dims: Vec<u32> = (dims.iter())
            .map(|&d| if d == -1 { count / known } else { d } as u32)
            .collect();
        let ty = self.tile(from.elem(), &dims)?;

        if from.is_scalar() {
            return Ok(self.b.splat(v, ty));
        }
        if from == ty {
            return Ok(v);
        }

        Ok(self.b.push(Inst::new(Op::Reshape, ty, &[v])))
    }

    /// Exchanges dimensions. `order` names the source of each.
    pub fn permute(&mut self, v: Val, order: &[usize]) -> Res<Val> {
        let dims = self.dims(v)?;
        let mut sorted = order.to_vec();
        sorted.sort_unstable();

        if !sorted.iter().copied().eq(0..dims.len()) {
            return Fault::value(format!(
                "{order:?} does not name each of {} axes once",
                dims.len()
            ));
        }
        if order.is_sorted() {
            return Ok(v);
        }

        let to: Vec<u32> = order.iter().map(|&k| dims[k]).collect();
        let imm = (order.iter().enumerate()).fold(0, |out, (k, &a)| out | (a as u32) << (4 * k));
        let ty = self.tile(self.ty(v).elem(), &to)?;

        Ok(self.b.push(Inst::new(Op::Permute, ty, &[v]).with_imm(imm)))
    }

    // Operations.

    /// Appends an operation on elements with the relaxations of the kernel.
    pub fn elem(&mut self, op: Op, args: &[Val]) -> Val {
        let flags = match op {
            // The fast one fails for bases that are not positive.
            Op::Pow => Flags(self.math.0 & !Flags::AFN.0),
            _ if op.has(Class::FLOAT) => self.math,
            _ => Flags::NONE,
        };

        self.b.elem(op, args, flags)
    }

    pub fn arith(&mut self, op: Arith, a: Operand, b: Operand) -> Res<Value> {
        let (dtype, mut args) = self.unify([a, b])?;
        let out = self.pick(op, dtype)?;

        self.fit(&mut args)?;
        let v = self.elem(out, &args);

        let to = if out.has(Class::CMP) {
            DType::U1
        } else {
            dtype
        };

        Ok(self.wrap(v, to))
    }

    /// Returns the operation of Yolang for a type.
    pub fn pick(&self, op: Arith, dtype: DType) -> Res<Op> {
        if let Some(op) = op.op(dtype) {
            return Ok(op);
        }

        Fault::ty(match op {
            Arith::Div => format!(
                "/ works on floats, not on {}: use //, or convert with yl.f32(x)",
                dtype.name()
            ),
            _ => format!("{} works on integers, not on {}", op.name(), dtype.name()),
        })
    }

    /// Divides integers. The quotient is rounded down and the remainder has the sign
    /// of the divisor, as in Python.
    pub fn floor_div(&mut self, a: Operand, b: Operand, rest: bool) -> Res<Value> {
        let (dtype, mut args) = self.unify([a, b])?;
        if dtype.is_float() {
            return Fault::ty(
                "// and % work on integers: for floats write yl.floor(a / b), \
                 and a - yl.floor(a / b) * b",
            );
        }

        let known = self.func().bits(args[1]);
        if known == Some(0) {
            return Fault::value("division by zero");
        }
        self.fit(&mut args)?;

        let [a, b] = args;
        let ty = self.ty(a);
        let power = known.filter(|n| n.is_power_of_two() && n & dtype.limits().1 as u64 == *n);

        // Shifts and masks round down for both signs.
        let out = if let Some(n) = power {
            let (op, k) = match (rest, dtype.signed) {
                (true, _) => (Op::And, n - 1),
                (false, true) => (Op::AShr, u64::from(n.ilog2())),
                (false, false) => (Op::LShr, u64::from(n.ilog2())),
            };
            let k = self.b.bits(ty, k);

            self.b.binary(op, a, k)
        } else if !dtype.signed {
            self.b.binary(if rest { Op::URem } else { Op::UDiv }, a, b)
        } else {
            let zero = self.b.int(ty, 0);
            let left = self.b.binary(Op::SRem, a, b);
            let some = self.b.binary(Op::Ne, left, zero);
            let signs = self.b.binary(Op::Xor, left, b);
            let differ = self.b.binary(Op::Slt, signs, zero);
            let off = self.b.binary(Op::And, some, differ);

            if rest {
                let fix = self.b.select(off, b, zero);
                self.b.binary(Op::Add, left, fix)
            } else {
                let quot = self.b.binary(Op::SDiv, a, b);
                let fix = self.b.cast(Op::Sext, off, dtype.elem);
                self.b.binary(Op::Add, quot, fix)
            }
        };

        Ok(self.wrap(out, dtype))
    }

    /// Shifts the first operand, whose type the result has. A number takes the type
    /// of the amount.
    pub fn shift(&mut self, a: Operand, by: Operand, left: bool) -> Res<Value> {
        let dtype = match a {
            Operand::Traced(_, dtype) => dtype,
            Operand::Num(_) => self.dtype(by),
        };
        if dtype.is_float() || self.dtype(by).is_float() {
            return Fault::ty("shifts work on integers");
        }

        let a = self.convert(a, dtype)?;
        let by = match by {
            Operand::Num(Num::Int(k)) if k < 0 || k >= i128::from(dtype.elem.bits()) => {
                return Fault::value(format!("{} has no bit {k} to shift to", dtype.name()));
            }
            Operand::Num(_) => self.convert(by, dtype)?,
            // An amount that a conversion would change is not allowed anyway.
            Operand::Traced(v, d) => self.b.resize(v, d.signed, dtype.elem),
        };

        let mut args = [a, by];
        self.fit(&mut args)?;

        let op = match (left, dtype.signed) {
            (true, _) => Op::Shl,
            (false, true) => Op::AShr,
            (false, false) => Op::LShr,
        };
        let v = self.b.binary(op, args[0], args[1]);

        Ok(self.wrap(v, dtype))
    }

    pub fn power(&mut self, a: Operand, b: Operand) -> Res<Value> {
        let whole = match b {
            Operand::Num(Num::Int(n)) => Some(n),
            _ => None,
        };
        let float = self.dtype(a).is_float();

        if float && whole.is_none_or(|n| !(1..=4).contains(&n)) || self.dtype(b).is_float() {
            return self.math(Op::Pow, [a, b]);
        }
        let Some(mut n) = whole.filter(|&n| n >= 0) else {
            return Fault::ty("integers have powers with constant exponents from 0 on only");
        };

        // Squares and multiplies.
        let dtype = self.dtype(a);
        let mul = self.pick(Arith::Mul, dtype)?;
        let mut base = self.convert(a, dtype)?;
        let mut out = None;

        while n > 0 {
            if n & 1 == 1 {
                out = Some(match out {
                    Some(out) => self.elem(mul, &[out, base]),
                    None => base,
                });
            }

            n >>= 1;
            if n > 0 {
                base = self.elem(mul, &[base, base]);
            }
        }

        let ty = self.ty(base);
        let out = out.unwrap_or_else(|| self.b.int(ty, 1));

        Ok(self.wrap(out, dtype))
    }

    /// Appends a function of floats.
    pub fn math<const N: usize>(&mut self, op: Op, args: [Operand; N]) -> Res<Value> {
        let (dtype, mut args) = self.unify(args)?;
        if !dtype.is_float() {
            return Fault::ty(format!(
                "{op:?} works on floats, not on {}: convert with yl.f32(x)",
                dtype.name()
            ));
        }

        self.fit(&mut args)?;
        let v = self.elem(op, &args);

        Ok(self.wrap(v, dtype))
    }

    /// Appends a function of integers.
    pub fn bitwise<const N: usize>(&mut self, op: Op, args: [Operand; N]) -> Res<Value> {
        let (dtype, mut args) = self.unify(args)?;
        if dtype.is_float() {
            return Fault::ty(format!("{op:?} works on integers, not on floats"));
        }

        self.fit(&mut args)?;
        let v = self.elem(op, &args);

        Ok(self.wrap(v, dtype))
    }

    pub fn negate(&mut self, x: Operand) -> Res<Value> {
        if self.dtype(x).is_float() {
            return self.math(Op::FNeg, [x]);
        }

        self.arith(Arith::Sub, Operand::Num(Num::Int(0)), x)
    }

    pub fn abs(&mut self, x: Operand) -> Res<Value> {
        let dtype = self.dtype(x);
        if dtype.is_float() {
            return self.math(Op::FAbs, [x]);
        }

        let v = self.convert(x, dtype)?;
        if !dtype.signed {
            return Ok(self.wrap(v, dtype));
        }

        let zero = self.b.int(self.ty(v), 0);
        let minus = self.b.binary(Op::Sub, zero, v);
        let v = self.b.binary(Op::SMax, v, minus);

        Ok(self.wrap(v, dtype))
    }

    pub fn select(&mut self, cond: Operand, a: Operand, b: Operand) -> Res<Value> {
        let cond = self.boolean(cond)?;
        let (dtype, [a, b]) = self.unify([a, b])?;

        let mut args = [cond, a, b];
        self.fit(&mut args)?;
        let v = self.b.select(args[0], args[1], args[2]);

        Ok(self.wrap(v, dtype))
    }

    /// Returns an operand that has to be Boolean.
    pub fn boolean(&mut self, x: Operand) -> Res<Val> {
        let dtype = self.dtype(x);
        if dtype != DType::U1 {
            return Fault::ty(format!(
                "a condition is a u1, not {}: compare it, as in x != 0",
                dtype.name()
            ));
        }

        self.convert(x, dtype)
    }

    // Conversions.

    /// Converts to any type, as the user asks for.
    pub fn cast(&mut self, x: Operand, to: DType) -> Res<Value> {
        let v = match x {
            Operand::Num(Num::Real(r)) if !to.is_float() => {
                return Fault::value(format!("{r:?} is no {}", to.name()));
            }
            Operand::Num(_) => self.convert(x, to)?,
            Operand::Traced(v, from) => self.change(v, from, to),
        };

        Ok(self.wrap(v, to))
    }

    /// Converts a value, whatever it loses.
    fn change(&mut self, v: Val, from: DType, to: DType) -> Val {
        let ty = self.ty(v);

        match (from.is_float(), to.is_float()) {
            _ if from == to => v,

            _ if to == DType::U1 => {
                let zero = self.b.bits(ty, 0);
                let op = if from.is_float() { Op::FNe } else { Op::Ne };
                self.b.binary(op, v, zero)
            }

            (false, false) => self.b.resize(v, from.signed, to.elem),
            (true, true) => self.b.cast(Op::FCast, v, to.elem),

            (true, false) => {
                let op = if to.signed { Op::FToS } else { Op::FToU };
                self.b.cast(op, v, to.elem)
            }

            (false, true) => {
                let op = if from.signed { Op::SToF } else { Op::UToF };
                if from.elem.bits() <= 32 || to.elem.bits() >= 32 {
                    return self.b.cast(op, v, to.elem);
                }

                // Nothing converts 64 to 16 bits at once.
                let single = self.b.cast(op, v, Scalar::F32);
                self.b.cast(Op::FCast, single, to.elem)
            }
        }
    }

    // Combinations of elements.

    /// Combines the elements along the axes of a set, or all lanes of a vector.
    pub fn reduce(&mut self, v: Val, dtype: DType, op: Arith, axes: u32) -> Res<Val> {
        let op = self.pick(op, dtype)?;
        if self.ty(v).is_scalar() {
            return Ok(v);
        }

        Ok(self.b.reduce(op, v, axes))
    }

    /// Combines each element with all before it along an axis.
    pub fn scan(&mut self, v: Val, dtype: DType, op: Arith, axis: i64) -> Res<Val> {
        let op = self.pick(op, dtype)?;
        let rank = self.dims(v)?.len();
        let axis = Self::axis(axis, rank)?;

        // Only the last dimension can be scanned, so the axis goes there and back.
        let mut order: Vec<usize> = (0..rank).collect();
        order.swap(axis, rank - 1);
        let v = self.permute(v, &order)?;

        let ty = self.ty(v);
        let v = (self.b).push(Inst::new(Op::Scan, ty, &[v]).with_sub(op as u8));

        self.permute(v, &order)
    }
}

/// Fails if vectors cannot have so many lanes.
pub fn check_lanes(lanes: u32) -> Res<()> {
    if !(2..=64).contains(&lanes) {
        return Fault::value(format!("vectors have 2 to 64 lanes, not {lanes}"));
    }

    Ok(())
}

/// Returns whether both types have the same lanes or shape.
pub fn fits(a: Ty, b: Ty) -> bool {
    a == b.with(a.elem())
}

/// Returns whether an object is the same number or thing as another. Unlike `==` in
/// Python, `1`, `1.0` and `True` differ, as do the zeros of both signs.
pub fn same(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    if a.is(b) {
        return Ok(true);
    }
    if !a.get_type().is(b.get_type()) {
        return Ok(false);
    }

    if let (Ok(a), Ok(b)) = (a.cast::<pyo3::types::PyFloat>(), b.cast()) {
        let b: &Bound<'_, pyo3::types::PyFloat> = b;
        return Ok(a.value().to_bits() == b.value().to_bits());
    }

    if let (Ok(a), Ok(b)) = (a.cast::<pyo3::types::PyTuple>(), b.cast()) {
        let b: &Bound<'_, pyo3::types::PyTuple> = b;
        if a.len() != b.len() {
            return Ok(false);
        }

        for (x, y) in a.iter().zip(b) {
            if !same(&x, &y)? {
                return Ok(false);
            }
        }

        return Ok(true);
    }

    // Traced values are only the same if they are identical.
    if a.is_instance_of::<Value>() || a.is_instance_of::<PyBool>() {
        return Ok(false);
    }

    a.eq(b)
}
