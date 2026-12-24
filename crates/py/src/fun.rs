//! Functions of `yothon.lang` for elements and lanes that have no operator: products of
//! parts, bits, random numbers, and functions of floats.

use pyo3::{prelude::*, types::PyTuple};
use yo_yl::{Builder, Flags, Op, Scalar, Val, math, word};

use crate::{
    dtype::DType,
    lang::{Any, apply},
    trace::{self, Fault, Operand, Res, Trace},
    val::Value,
};

/// Returns operands with one type and shape.
fn alike<const N: usize>(t: &mut Trace, args: [Operand; N]) -> Res<(DType, [Val; N])> {
    let (dtype, mut args) = t.unify(args)?;
    t.fit(&mut args)?;

    Ok((dtype, args))
}

/// Returns integers with one type and shape, whose width is one of `widths` if there
/// are any.
fn ints<const N: usize>(
    t: &mut Trace,
    args: [Operand; N],
    widths: &[u32],
) -> Res<(DType, [Val; N])> {
    let (dtype, args) = alike(t, args)?;
    let bits = dtype.elem.bits();

    if dtype.is_float() || !widths.is_empty() && !widths.contains(&bits) {
        let name = dtype.name();
        return Fault::ty(match widths {
            [] => format!("this works on integers, not on {name}"),
            _ => format!("this works on integers of {widths:?} bits, not on {name}"),
        });
    }

    Ok((dtype, args))
}

/// Appends a function of floats that is made of operations.
fn real<const N: usize>(
    t: &mut Trace,
    args: [Operand; N],
    f: impl FnOnce(&mut Builder, [Val; N], Flags) -> Val,
) -> Res<Value> {
    let (dtype, args) = alike(t, args)?;

    if !dtype.is_float() {
        return Fault::ty(format!(
            "this works on floats, not on {}: convert with yl.f32(x)",
            dtype.name()
        ));
    }

    let flags = t.math;
    let out = f(&mut t.b, args, flags);

    Ok(t.wrap(out, dtype))
}

/// Appends the sum of `c` and the products of parts of `a` and `b`.
fn dot(t: &mut Trace, bits: u32, [a, b, c]: [Operand; 3]) -> Res<Value> {
    let types = [a, b].map(|x| t.dtype(x));

    if types.iter().any(|d| d.elem != Scalar::I32) {
        let [a, b] = types.map(DType::name);
        return Fault::ty(format!(
            "this takes words of type i32 or u32, not {a} and {b}"
        ));
    }

    let (op, swap) = match (bits, types.map(|d| d.signed)) {
        (16, [true, true]) => (Op::SDot2, false),
        (16, _) => return Fault::ty("the products of halves need two words of type i32"),
        (_, [false, false]) => (Op::UDot4, false),
        (_, [true, true]) => (Op::SDot4, false),
        (_, [signed, _]) => (Op::USDot4, signed),
    };

    let to = DType {
        elem: Scalar::I32,
        signed: op != Op::UDot4,
    };
    let mut args = [
        t.convert(a, types[0])?,
        t.convert(b, types[1])?,
        t.convert(c, to)?,
    ];
    t.fit(&mut args)?;

    if swap {
        args.swap(0, 1);
    }

    let out = t.b.elem(op, &args, Flags::NONE);

    Ok(t.wrap(out, to))
}

macro_rules! reals {
    ($($(#[$doc:meta])* $name:ident($($arg:ident),*);)*) => {
        $(
            $(#[$doc])*
            #[pyfunction]
            pub fn $name(py: Python<'_>, $($arg: Any<'_, '_>),*) -> PyResult<Value> {
                apply(py, [$($arg),*], |t, args| {
                    real(t, args, |b, [$($arg),*], flags| math::$name(b, $($arg,)* flags))
                })
            }
        )*
    };
}

reals! {
    /// The tangent.
    tan(x);
    /// The inverse sine.
    asin(x);
    /// The inverse cosine.
    acos(x);
    /// The inverse tangent.
    atan(x);
    /// The angle of the point `x, y`, from -pi to pi.
    atan2(y, x);
    /// The sine of `pi * x`, which is exact for angles of any size.
    sinpi(x);
    /// The cosine of `pi * x`.
    cospi(x);
    /// The hyperbolic sine.
    sinh(x);
    /// The hyperbolic cosine.
    cosh(x);
    /// `exp(x) - 1`, without the loss of digits for small numbers.
    expm1(x);
    /// `log(1 + x)`, without the loss of digits for small numbers.
    log1p(x);
    /// The error function.
    erf(x);
    /// The cube root.
    cbrt(x);
    /// `sqrt(x * x + y * y)`, without overflow in between.
    hypot(x, y);
    /// `1 / sqrt(x)`. With `math="fast"` a CPU improves an estimate instead.
    rsqrt(x);
    /// `1 / (1 + exp(-x))`.
    sigmoid(x);
    /// `log(1 + exp(x))`.
    softplus(x);
    /// `x * (1 + erf(x / sqrt(2))) / 2`. Below zero only the absolute error is small.
    gelu(x);
}

macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident($t:ident, $($arg:ident),*) -> $to:ty $body:block)*) => {
        $(
            $(#[$doc])*
            #[pyfunction]
            pub fn $name(py: Python<'_>, $($arg: Any<'_, '_>),*) -> PyResult<$to> {
                apply(py, [$($arg),*], |$t, [$($arg),*]| $body)
            }
        )*
    };
}

functions! {
    /// `c` and the sum of the products of the four bytes of the words `a` and `b`.
    ///
    /// The bytes of an i32 have a sign, those of a u32 have none. The sum wraps, and is a
    /// u32 if both words are.
    dot4(t, a, b, c) -> Value { dot(t, 8, [a, b, c]) }

    /// `c` and the sum of the products of the two halves of the words `a` and `b`, which
    /// are of type i32. The halves have a sign, and the sum wraps.
    dot2(t, a, b, c) -> Value { dot(t, 16, [a, b, c]) }

    /// The lowest bits of `x`, in their order, at the places where `mask` has ones.
    pdep(t, x, mask) -> Value { t.bitwise(Op::Pdep, [x, mask]) }

    /// The bits of `x` where `mask` has ones, moved to the lowest places.
    pext(t, x, mask) -> Value { t.bitwise(Op::Pext, [x, mask]) }

    /// The bytes in the opposite order.
    bswap(t, x) -> Value {
        let (dtype, [x]) = ints(t, [x], &[8, 16, 32, 64])?;
        let out = word::bswap(&mut t.b, x);

        Ok(t.wrap(out, dtype))
    }

    /// Half of the sum, rounded down, without overflow.
    avg_floor(t, a, b) -> Value {
        let (dtype, [a, b]) = ints(t, [a, b], &[])?;
        let out = word::average(&mut t.b, a, b, dtype.signed, false);

        Ok(t.wrap(out, dtype))
    }

    /// Half of the sum, rounded up, without overflow.
    avg_ceil(t, a, b) -> Value {
        let (dtype, [a, b]) = ints(t, [a, b], &[])?;
        let out = word::average(&mut t.b, a, b, dtype.signed, true);

        Ok(t.wrap(out, dtype))
    }

    /// The distance of two integers, as a type without sign.
    abs_diff(t, a, b) -> Value {
        let (dtype, [a, b]) = ints(t, [a, b], &[])?;
        let out = word::distance(&mut t.b, a, b, dtype.signed);

        Ok(t.wrap(out, DType { signed: false, ..dtype }))
    }

    /// The lower and the upper half of the product. The lower one has no sign.
    mul_wide(t, a, b) -> (Value, Value) {
        let (dtype, [a, b]) = ints(t, [a, b], &[])?;
        let [low, high] = word::wide_mul(&mut t.b, a, b, dtype.signed);

        Ok((t.wrap(low, DType { signed: false, ..dtype }), t.wrap(high, dtype)))
    }

    /// The lower and the upper half of the product without carries, which combines its
    /// parts by exclusive or.
    clmul(t, a, b) -> (Value, Value) {
        let (dtype, [a, b]) = ints(t, [a, b], &[])?;
        let [low, high] = word::wide_clmul(&mut t.b, a, b);

        Ok((t.wrap(low, dtype), t.wrap(high, dtype)))
    }

    /// `a + b + carry`, and the carry for the next word of a longer number.
    add_carry(t, a, b, carry) -> (Value, Value) { carried(t, [a, b, carry], word::add_carry) }

    /// `a - b - borrow`, and the borrow for the next word of a longer number.
    sub_borrow(t, a, b, borrow) -> (Value, Value) {
        carried(t, [a, b, borrow], word::sub_borrow)
    }

    /// A hash of 32 or 64 bits. Different numbers have different ones.
    mix(t, x) -> Value {
        let (dtype, [x]) = ints(t, [x], &[32, 64])?;
        let out = word::mix(&mut t.b, x);

        Ok(t.wrap(out, dtype))
    }

    /// A random number from 0 up to 1, exclusive: f32 from 32 random bits, or f64 from 64.
    uniform(t, bits) -> Value {
        let (dtype, [bits]) = ints(t, [bits], &[32, 64])?;
        let out = word::uniform(&mut t.b, bits);
        let elem = if dtype.elem == Scalar::I32 { Scalar::F32 } else { Scalar::F64 };

        Ok(t.wrap(out, DType { elem, signed: true }))
    }

    /// Two random numbers with mean 0 and variance 1, from two words of 32 random bits.
    normal(t, a, b) -> (Value, Value) {
        let (_, bits) = ints(t, [a, b], &[32])?;
        let [x, y] = word::normal(&mut t.b, bits);

        Ok((t.wrap(x, DType::F32), t.wrap(y, DType::F32)))
    }

    /// The lane of a vector that each element of `index` names. The index has any shape,
    /// and names lanes that exist.
    lookup(t, table, index) -> Value {
        let (to, table) = lanes(t, table)?;
        let (_, [index]) = ints(t, [index], &[])?;
        let out = t.b.lookup(table, index);

        Ok(t.wrap(out, to))
    }

    /// The lanes of a vector where `mask` is true, moved to the front, and then zeros.
    compress(t, x, mask) -> Value {
        let (dtype, x) = lanes(t, x)?;
        let mask = choice(t, x, mask)?;
        let out = t.b.compress(x, mask);

        Ok(t.wrap(out, dtype))
    }

    /// The first lanes of a vector, moved to the places where `mask` is true. Others are
    /// zero. This undoes `yl.compress`.
    expand(t, x, mask) -> Value {
        let (dtype, x) = lanes(t, x)?;
        let mask = choice(t, x, mask)?;
        let out = word::expand(&mut t.b, x, mask);

        Ok(t.wrap(out, dtype))
    }
}

fn carried(
    t: &mut Trace,
    [a, b, carry]: [Operand; 3],
    f: fn(&mut Builder, Val, Val, Val) -> [Val; 2],
) -> Res<(Value, Value)> {
    let (dtype, [a, b]) = ints(t, [a, b], &[])?;
    let mut args = [a, b, t.boolean(carry)?];
    t.fit(&mut args)?;

    let [out, more] = f(&mut t.b, args[0], args[1], args[2]);

    Ok((t.wrap(out, dtype), t.wrap(more, DType::U1)))
}

/// Returns a vector and its type.
fn lanes(t: &mut Trace, x: Operand) -> Res<(DType, Val)> {
    let dtype = t.dtype(x);
    let v = t.convert(x, dtype)?;

    if !t.ty(v).is_vector() {
        let text = t.shape_text(t.ty(v));
        return Fault::ty(format!(
            "this needs a vector, as yl.vector(..) gives, not {text}"
        ));
    }

    Ok((dtype, v))
}

/// Returns a mask with the lanes of `x`.
fn choice(t: &mut Trace, x: Val, mask: Operand) -> Res<Val> {
    let mask = t.boolean(mask)?;
    let to = t.ty(x).with(Scalar::BOOL);

    if t.ty(mask) != to && !t.ty(mask).is_scalar() {
        return Fault::value("the mask and the vector have different lanes");
    }

    Ok(t.b.broadcast(mask, to))
}

/// `x / 2**by` for a constant `by`, rounded to the nearest integer, and up in the middle
/// of two. The result wraps at the width.
#[pyfunction]
pub fn round_shift(py: Python<'_>, x: Any<'_, '_>, by: u32) -> PyResult<Value> {
    apply(py, [x], |t, [x]| {
        let (dtype, [x]) = ints(t, [x], &[])?;
        if by >= dtype.elem.bits() {
            return Fault::value(format!("{} has no bit {by}", dtype.name()));
        }

        let out = word::round_shift(&mut t.b, x, by, dtype.signed);

        Ok(t.wrap(out, dtype))
    })
}

/// Four words of 32 random bits for each counter and key (Philox4x32-10).
///
/// Results of different counters or keys are independent, and equal ones give the same
/// bits on every device: count elements in the first word, and steps in the second.
#[pyfunction]
#[pyo3(signature = (counter, key=None))]
pub fn philox<'py>(
    py: Python<'py>,
    counter: [Bound<'py, PyAny>; 4],
    key: Option<[Bound<'py, PyAny>; 2]>,
) -> PyResult<(Value, Value, Value, Value)> {
    let u32 = DType {
        elem: Scalar::I32,
        signed: false,
    };
    let [a, b, c, d] = counter.each_ref();
    let zero = 0i32.into_pyobject(py)?.into_any();
    let key = key.unwrap_or_else(|| [zero.clone(), zero]);
    let [k, l] = key.each_ref();

    apply(py, [a, b, c, d, k, l], |t, args| {
        let mut out = [Val::NONE; 6];

        for (slot, x) in out.iter_mut().zip(args) {
            // The sign of an index does not matter.
            *slot = match x {
                Operand::Num(_) => t.convert(x, u32)?,
                _ if t.dtype(x).elem == Scalar::I32 => t.convert(x, t.dtype(x))?,
                _ => return Fault::ty("counters and keys have 32 bits"),
            };
        }

        t.fit(&mut out)?;
        let [a, b, c, d, k, l] = out;
        let [a, b, c, d] = word::philox(&mut t.b, [a, b, c, d], [k, l]).map(|v| t.wrap(v, u32));

        Ok((a, b, c, d))
    })
}

/// Sorts several values at each place: the first result has the least of them there.
/// NaN stay among them, but at any place.
#[pyfunction]
#[pyo3(signature = (*vals))]
pub fn sort<'py>(py: Python<'py>, vals: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyTuple>> {
    let out = trace::with(py, |t| {
        let args: Res<Vec<Operand>> = vals.iter().map(|x| t.operand(&x)).collect();
        let args = args?;
        let dtype = t.join(&args)?;

        let list: Res<Vec<Val>> = args.into_iter().map(|x| t.convert(x, dtype)).collect();
        let mut list = list?;
        t.fit(&mut list)?;

        let less = match (dtype.is_float(), dtype.signed) {
            (true, _) => Op::FLt,
            (_, true) => Op::Slt,
            _ => Op::Ult,
        };
        word::sort(&mut t.b, &mut list, less);

        let out: Vec<Value> = list.into_iter().map(|v| t.wrap(v, dtype)).collect();

        Ok(out)
    })?;

    PyTuple::new(py, out)
}

/// A vector of the lanes of `x` with the given constant numbers, in this order. Numbers
/// from the count of lanes on are those of `y`.
#[pyfunction]
#[pyo3(signature = (x, lanes, y=None))]
pub fn shuffle(
    py: Python<'_>,
    x: Any<'_, '_>,
    lanes: Vec<u32>,
    y: Option<Any<'_, '_>>,
) -> PyResult<Value> {
    let other = y.unwrap_or(x);

    apply(py, [x, other], |t, args| {
        let (dtype, [x, y]) = t.unify(args)?;
        let ty = t.ty(x);

        if !ty.is_vector() || t.ty(y) != ty {
            return Fault::ty("this needs vectors with the same number of lanes");
        }

        let count = if y == x { ty.lanes() } else { 2 * ty.lanes() };
        if lanes.is_empty() || lanes.len() > 64 || lanes.iter().any(|&k| k >= count) {
            return Fault::value(format!("1 to 64 numbers from 0 to {}", count - 1));
        }

        let out = word::shuffle(&mut t.b, x, y, &lanes);

        Ok(t.wrap(out, dtype))
    })
}
