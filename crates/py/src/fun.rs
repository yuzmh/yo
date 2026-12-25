//! Functions of `yothon.lang` for elements and lanes.

use pyo3::{prelude::*, types::PyTuple};

use crate::{
    lang::{Any, apply},
    trace::{self, operands},
    val::Value,
};

/// Defines functions of operands, which give one value.
macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident($($arg:ident),*);)*) => {
        $(
            $(#[$doc])*
            #[pyfunction]
            pub fn $name(py: Python<'_>, $($arg: Any<'_, '_>),*) -> PyResult<Value> {
                apply(py, [$($arg),*], |t, [$($arg),*]| t.$name($($arg),*)).map(Value)
            }
        )*
    };
}

functions! {
    /// The lesser of two. Of a number and a NaN it is the number.
    min(a, b);
    /// The greater of two. Of a number and a NaN it is the number.
    max(a, b);
    /// The magnitude.
    abs(x);
    /// The quotient of integers, rounded toward zero. It is as fast as the device
    /// allows, where `//` rounds down as in Python. Division by zero is undefined.
    quot(a, b);
    /// The remainder that belongs to `yl.quot`, with the sign of `a`.
    rem(a, b);
    /// The upper half of the product of integers.
    mulhi(a, b);
    /// The sum of integers, which stops at the limits of the type.
    add_sat(a, b);
    /// The difference of integers, which stops at the limits of the type.
    sub_sat(a, b);
    /// The number of ones.
    popcnt(x);
    /// The number of zeros above the highest one.
    clz(x);
    /// The number of zeros below the lowest one.
    ctz(x);
    /// The bits in the opposite order.
    bitrev(x);
    /// Upper bits of `a:b`, as one number of twice the width, shifted to the left by `c`
    /// modulo the width.
    fshl(a, b, c);
    /// Rotates the bits to the left. The number is taken modulo the width.
    rotl(x, by);
    /// `a` where `cond` is true, else `b`. Both are computed.
    select(cond, a, b);
    /// The bytes in the opposite order.
    bswap(x);
    /// Half of the sum, rounded down, without overflow.
    avg_floor(a, b);
    /// Half of the sum, rounded up, without overflow.
    avg_ceil(a, b);
    /// The distance of two integers, as a type without sign.
    abs_diff(a, b);
    /// `c` and the sum of the products of the four bytes of the words `a` and `b`.
    ///
    /// The bytes of an i32 have a sign, those of a u32 have none. The sum wraps, and is a
    /// u32 if both words are.
    dot4(a, b, c);
    /// `c` and the sum of the products of the two halves of the words `a` and `b`, which
    /// are of type i32. The halves have a sign, and the sum wraps.
    dot2(a, b, c);
    /// The lowest bits of `x`, in their order, at the places where `mask` has ones.
    pdep(x, mask);
    /// The bits of `x` where `mask` has ones, moved to the lowest places.
    pext(x, mask);
    /// A hash of 32 or 64 bits. Different numbers have different ones.
    mix(x);
    /// A random number from 0 up to 1, exclusive: f32 from 32 random bits, or f64 from 64.
    uniform(bits);
    /// The lane of a vector that each element of `index` names. The index has any shape,
    /// and names lanes that exist.
    lookup(table, index);
    /// The lanes of a vector where `mask` is true, moved to the front, and then zeros.
    compress(x, mask);
    /// The first lanes of a vector, moved to the places where `mask` is true. Others are
    /// zero. This undoes `yl.compress`.
    expand(x, mask);

    /// `a * b + c`, rounded once.
    fma(a, b, c);
    /// The magnitude of `a` with the sign of `b`.
    copysign(a, b);
    /// The square root.
    sqrt(x);
    /// Rounds down.
    floor(x);
    /// Rounds up.
    ceil(x);
    /// Rounds to the nearest integer, and to the even one of two.
    round(x);
    /// Rounds toward zero.
    trunc(x);
    /// The exponential.
    exp(x);
    /// The power of two.
    exp2(x);
    /// The natural logarithm.
    log(x);
    /// The binary logarithm.
    log2(x);
    /// The sine, exact to about two units in the last place for all angles. With
    /// `math="fast"` this holds up to 2^20, and to 2^40 in f64. Beyond it loses digits, and
    /// from about 2^24 and 2^51 on the result means nothing.
    sin(x);
    /// The cosine, with the limits of `yl.sin`.
    cos(x);
    /// The hyperbolic tangent.
    tanh(x);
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

/// Defines functions of operands, which give two values.
macro_rules! pairs {
    ($($(#[$doc:meta])* $name:ident($($arg:ident),*);)*) => {
        $(
            $(#[$doc])*
            #[pyfunction]
            pub fn $name(py: Python<'_>, $($arg: Any<'_, '_>),*) -> PyResult<(Value, Value)> {
                let (a, b) = apply(py, [$($arg),*], |t, [$($arg),*]| t.$name($($arg),*))?;

                Ok((Value(a), Value(b)))
            }
        )*
    };
}

pairs! {
    /// The lower and the upper half of the product. The lower one has no sign.
    mul_wide(a, b);
    /// The lower and the upper half of the product without carries, which combines its
    /// parts by exclusive or.
    clmul(a, b);
    /// `a + b + carry`, and the carry for the next word of a longer number.
    add_carry(a, b, carry);
    /// `a - b - borrow`, and the borrow for the next word of a longer number.
    sub_borrow(a, b, borrow);
    /// Two random numbers with mean 0 and variance 1, from two words of 32 random bits.
    normal(a, b);
}

/// `a` to the power of `b`, as `a ** b`.
///
/// `positive=True` states that `a` is greater than zero. This allows a faster way,
/// which gives NaN for others, and which some devices need.
#[pyfunction]
#[pyo3(signature = (a, b, positive=false))]
pub fn pow(py: Python<'_>, a: Any<'_, '_>, b: Any<'_, '_>, positive: bool) -> PyResult<Value> {
    apply(py, [a, b], |t, [a, b]| {
        if positive {
            t.pow_positive(a, b)
        } else {
            t.pow(a, b)
        }
    })
    .map(Value)
}

/// `x / 2**by` for a constant `by`, rounded to the nearest integer, and up in the middle
/// of two. The result wraps at the width.
#[pyfunction]
pub fn round_shift(py: Python<'_>, x: Any<'_, '_>, by: u32) -> PyResult<Value> {
    apply(py, [x], |t, [x]| t.round_shift(x, by)).map(Value)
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
    let zero = 0i32.into_pyobject(py)?.into_any();
    let key = key.unwrap_or_else(|| [zero.clone(), zero]);
    let [a, b, c, d] = counter.each_ref();
    let [k, l] = key.each_ref();

    let words = apply(py, [a, b, c, d, k, l], |t, [a, b, c, d, k, l]| {
        t.philox([a, b, c, d], [k, l])
    })?;

    Ok(words.map(Value).into())
}

/// Sorts several values at each place: the first result has the least of them there.
/// NaN stay among them, but at any place.
#[pyfunction]
#[pyo3(signature = (*vals))]
pub fn sort<'py>(py: Python<'py>, vals: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyTuple>> {
    let out = trace::with(py, |t| Ok(t.sort(&operands(t, vals)?)?))?;

    PyTuple::new(py, out.into_iter().map(Value))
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
    apply(py, [x, y.unwrap_or(x)], |t, [x, other]| {
        t.shuffle(x, &lanes, y.map(|_| other))
    })
    .map(Value)
}
