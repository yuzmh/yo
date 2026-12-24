//! Functions of integers and lanes, made of operations.
//!
//! As in [`math`](crate::math), each appends operations that every device has. The
//! forms are those that LLVM and the drivers of GPUs turn into one instruction where
//! the processor has it, so there is no operation for them.

use crate::{Builder, Flags, Op, Scalar, Val, math};

/// The first constants of `mix`, and the ones that Philox adds to its key.
const GOLDEN: [i64; 2] = [0x9E37_79B9, 0xBB67_AE85];

/// The factors of Philox.
const PHILOX: [i64; 2] = [0xD251_1F53, 0xCD9E_8D57];

/// Appends an operation whose second operand is a constant.
fn with(b: &mut Builder, op: Op, x: Val, c: i64) -> Val {
    let c = b.int(b.ty(x), c);

    b.binary(op, x, c)
}

/// The bytes in the opposite order. The elements have whole bytes.
pub fn bswap(b: &mut Builder, x: Val) -> Val {
    let bits = b.ty(x).elem().bits();
    assert!(bits.is_multiple_of(8), "{bits} bits are no whole bytes");

    if bits == 8 {
        return x;
    }

    // Halves change places, then their halves, down to bytes.
    let mut size = bits / 2;
    let by = b.int(b.ty(x), i64::from(size));
    let mut out = b.elem(Op::Fshl, &[x, x, by], Flags::NONE);

    while size > 8 {
        size /= 2;

        // Every other group of this size.
        let mask = u64::MAX / (u64::MAX >> (64 - 2 * size)) * (u64::MAX >> (64 - size));
        let mask = b.bits(b.ty(x), mask);

        let low = b.binary(Op::And, out, mask);
        let low = with(b, Op::Shl, low, i64::from(size));
        let high = with(b, Op::LShr, out, i64::from(size));
        let high = b.binary(Op::And, high, mask);
        out = b.binary(Op::Or, low, high);
    }

    out
}

/// Half of the sum of two integers, without overflow. A rest of 1/2 is rounded up or down.
pub fn average(b: &mut Builder, x: Val, y: Val, signed: bool, up: bool) -> Val {
    let shift = if signed { Op::AShr } else { Op::LShr };
    let differ = b.binary(Op::Xor, x, y);

    if b.ty(x).elem() == Scalar::BOOL {
        // Rounded toward the greater number, which is 0 with a sign and 1 without.
        let op = if up == signed { Op::And } else { Op::Or };
        return b.binary(op, x, y);
    }

    let half = with(b, shift, differ, 1);

    if up {
        let ones = b.binary(Op::Or, x, y);
        b.binary(Op::Sub, ones, half)
    } else {
        let both = b.binary(Op::And, x, y);
        b.binary(Op::Add, both, half)
    }
}

/// The distance of two integers, as a number without sign.
pub fn distance(b: &mut Builder, x: Val, y: Val, signed: bool) -> Val {
    let (min, max) = if signed {
        (Op::SMin, Op::SMax)
    } else {
        (Op::UMin, Op::UMax)
    };
    let least = b.binary(min, x, y);
    let most = b.binary(max, x, y);

    b.binary(Op::Sub, most, least)
}

/// The quotient of an integer and `2^by`, rounded to nearest, and up if that is a tie.
/// `by` is from 0 to the width, exclusive.
pub fn round_shift(b: &mut Builder, x: Val, by: u32, signed: bool) -> Val {
    if by == 0 {
        return x;
    }

    // The last bit that is lost decides.
    let shift = if signed { Op::AShr } else { Op::LShr };
    let out = with(b, shift, x, i64::from(by));
    let last = with(b, Op::LShr, x, i64::from(by - 1));
    let last = with(b, Op::And, last, 1);

    b.binary(Op::Add, out, last)
}

/// The lower and the upper half of a product.
pub fn wide_mul(b: &mut Builder, x: Val, y: Val, signed: bool) -> [Val; 2] {
    let upper = if signed { Op::MulHiS } else { Op::MulHiU };

    [Op::Mul, upper].map(|op| b.binary(op, x, y))
}

/// The lower and the upper half of a product without carries.
pub fn wide_clmul(b: &mut Builder, x: Val, y: Val) -> [Val; 2] {
    [Op::ClMul, Op::ClMulHi].map(|op| b.binary(op, x, y))
}

/// The sum of two integers and a Boolean, and the Boolean to add to the next word of a
/// longer number.
pub fn add_carry(b: &mut Builder, x: Val, y: Val, carry: Val) -> [Val; 2] {
    let one = b.cast(Op::Zext, carry, b.ty(x).elem());
    let sum = b.binary(Op::Add, x, y);
    let first = b.binary(Op::Ult, sum, x);
    let out = b.binary(Op::Add, sum, one);
    let second = b.binary(Op::Ult, out, one);

    [out, b.binary(Op::Or, first, second)]
}

/// The difference `x - y - borrow`, and the Boolean to subtract from the next word.
pub fn sub_borrow(b: &mut Builder, x: Val, y: Val, borrow: Val) -> [Val; 2] {
    let one = b.cast(Op::Zext, borrow, b.ty(x).elem());
    let rest = b.binary(Op::Sub, x, y);
    let first = b.binary(Op::Ult, x, y);
    let out = b.binary(Op::Sub, rest, one);
    let second = b.binary(Op::Ult, rest, one);

    [out, b.binary(Op::Or, first, second)]
}

/// The sum of the two products of the halves of `x` and `y`, which have 16 bits and a
/// sign. Elements have 32 bits, and the sum wraps.
pub fn dot2(b: &mut Builder, x: Val, y: Val) -> Val {
    let [low, high] = [16, 0].map(|up| {
        let [x, y] = [x, y].map(|v| {
            let v = with(b, Op::Shl, v, up);
            with(b, Op::AShr, v, 16)
        });

        b.binary(Op::Mul, x, y)
    });

    b.binary(Op::Add, low, high)
}

/// A number in which every bit of `x` changes about half of all bits. Different numbers
/// give different results. Elements have 32 or 64 bits.
pub fn mix(b: &mut Builder, x: Val) -> Val {
    // The finishers of MurmurHash3 and SplitMix64, which start with a sum so that zero
    // does not stay zero.
    let (first, steps) = match b.ty(x).elem().bits() {
        32 => (GOLDEN[0], [(16, 0x85EB_CA6B), (13, 0xC2B2_AE35), (16, 1)]),

        64 => (
            0x9E37_79B9_7F4A_7C15_u64 as i64,
            [
                (30, 0xBF58_476D_1CE4_E5B9_u64 as i64),
                (27, 0x94D0_49BB_1331_11EB_u64 as i64),
                (31, 1),
            ],
        ),

        bits => panic!("{bits} bits have no hash"),
    };

    let mut out = with(b, Op::Add, x, first);

    for (shift, factor) in steps {
        let high = with(b, Op::LShr, out, shift);
        out = b.binary(Op::Xor, out, high);

        if factor != 1 {
            out = with(b, Op::Mul, out, factor);
        }
    }

    out
}

/// Four random words of 32 bits for each counter and key: Philox4x32-10 by Salmon and
/// others. Any two results with another counter or key are independent, so nothing has
/// to be kept between calls.
pub fn philox(b: &mut Builder, counter: [Val; 4], key: [Val; 2]) -> [Val; 4] {
    let [mut x0, mut x1, mut x2, mut x3] = counter;
    let mut key = key;

    for round in 0..10 {
        if round > 0 {
            key = [0, 1].map(|k| with(b, Op::Add, key[k], GOLDEN[k]));
        }

        let [first, second] = [(x0, PHILOX[0]), (x2, PHILOX[1])].map(|(x, factor)| {
            let factor = b.int(b.ty(x), factor);
            wide_mul(b, x, factor, false)
        });

        let next0 = b.binary(Op::Xor, second[1], x1);
        let next2 = b.binary(Op::Xor, first[1], x3);
        x0 = b.binary(Op::Xor, next0, key[0]);
        x1 = second[0];
        x2 = b.binary(Op::Xor, next2, key[1]);
        x3 = first[0];
    }

    [x0, x1, x2, x3]
}

/// A number from 0 up to 1, exclusive, from random bits. Every result is a multiple of
/// `2^-24`, or of `2^-53` for elements of 64 bits, and all are equally likely.
pub fn uniform(b: &mut Builder, bits: Val) -> Val {
    let (elem, digits) = match b.ty(bits).elem().bits() {
        32 => (Scalar::F32, 24),
        64 => (Scalar::F64, 53),
        width => panic!("{width} bits are too few or too many"),
    };
    let width = elem.bits();

    if elem == Scalar::F32 {
        // The integer has no sign and fits into the mantissa.
        let v = with(b, Op::LShr, bits, i64::from(width - digits));
        let v = b.cast(Op::SToF, v, elem);
        let unit = b.real(b.ty(v), 2f64.powi(-24));

        return b.binary(Op::FMul, v, unit);
    }

    // Few processors convert 64 bits. The upper 52 become a mantissa from 1 to 2, and
    // the last one is added as a half of its unit.
    let v = with(b, Op::LShr, bits, 12);
    let v = with(b, Op::Or, v, 1023 << 52);
    let v = b.cast(Op::Bitcast, v, elem);
    let ty = b.ty(v);
    let one = b.real(ty, 1.0);
    let v = b.binary(Op::FSub, v, one);

    let last = with(b, Op::LShr, bits, 11);
    let last = with(b, Op::Shl, last, 63);
    let unit = b.real(ty, 2f64.powi(-53));
    let unit = b.cast(Op::Bitcast, unit, Scalar::I64);
    let zero = b.int(b.ty(last), 0);
    let some = b.binary(Op::Ne, last, zero);
    let more = b.select(some, unit, zero);
    let more = b.cast(Op::Bitcast, more, elem);

    b.binary(Op::FAdd, v, more)
}

/// Two independent random numbers of single precision with mean 0 and variance 1, from
/// two words of random bits: the method of Box and Muller.
pub fn normal(b: &mut Builder, bits: [Val; 2]) -> [Val; 2] {
    let [u, v] = bits.map(|x| uniform(b, x));

    // From 0, exclusive, to 1, so that the logarithm is finite.
    let one = b.real(b.ty(u), 1.0);
    let u = b.binary(Op::FSub, one, u);
    let log = b.unary(Op::Log, u);
    let minus = b.real(b.ty(u), -2.0);
    let square = b.binary(Op::FMul, log, minus);
    let size = b.unary(Op::Sqrt, square);

    let turn = b.binary(Op::FAdd, v, v);

    [math::cospi, math::sinpi].map(|f| {
        let side = f(b, turn, Flags::NONE);
        b.binary(Op::FMul, size, side)
    })
}

/// Sorts the elements of several values with the network of Batcher: the first result
/// has the least of them at each place. `less` compares, as [`Op::Ult`].
///
/// If a NaN is among the numbers, their order is unspecified, but none is lost.
pub fn sort(b: &mut Builder, vals: &mut [Val], less: Op) {
    let n = vals.len();
    let mut run = 1;

    while run < n {
        let mut step = run;

        while step > 0 {
            for first in (step % run..n).step_by(2 * step) {
                for x in first..(first + step).min(n.saturating_sub(step)) {
                    let y = x + step;

                    // Only elements of the same merged run are in the wrong order.
                    if x / (2 * run) == y / (2 * run) {
                        exchange(b, vals, x, y, less);
                    }
                }
            }

            step /= 2;
        }

        run *= 2;
    }
}

/// Orders two values.
fn exchange(b: &mut Builder, vals: &mut [Val], x: usize, y: usize, less: Op) {
    let (v, w) = (vals[x], vals[y]);
    let wrong = b.binary(less, w, v);

    vals[x] = b.select(wrong, w, v);
    vals[y] = b.select(wrong, v, w);
}

/// A vector of lanes of `x`, and of `y` for numbers from the count of lanes of `x` on.
pub fn shuffle(b: &mut Builder, x: Val, y: Val, lanes: &[u32]) -> Val {
    let n = b.ty(x).lanes();
    let lanes: Vec<Val> = (lanes.iter())
        .map(|&k| {
            if k < n {
                b.lane(x, k)
            } else {
                b.lane(y, k - n)
            }
        })
        .collect();

    b.vector(&lanes)
}

/// The opposite of [`Builder::compress`]: the first lanes go to the places where a mask
/// is true, in their order. All others are zero.
pub fn expand(b: &mut Builder, v: Val, mask: Val) -> Val {
    let from = rank(b, mask);
    let out = b.lookup(v, from);
    let none = b.bits(b.ty(v), 0);

    b.select(mask, out, none)
}

/// For each lane of a mask, how many lanes before it are true.
pub fn rank(b: &mut Builder, mask: Val) -> Val {
    let ones = b.cast(Op::Zext, mask, Scalar::I32);
    let ty = b.ty(ones);
    let zero = b.bits(ty, 0);

    // Sums over distances of 1, 2, 4 and so on.
    let mut out = before(b, ones, zero, 1);
    let mut step = 1;

    while step < ty.lanes() {
        let more = before(b, out, zero, step);
        out = b.binary(Op::Add, out, more);
        step *= 2;
    }

    out
}

/// Moves lanes up by `step`, after zeros.
fn before(b: &mut Builder, v: Val, zero: Val, step: u32) -> Val {
    let n = b.ty(v).lanes();
    let lanes: Vec<u32> = (0..n)
        .map(|k| if k < step { n } else { k - step })
        .collect();

    shuffle(b, v, zero, &lanes)
}
