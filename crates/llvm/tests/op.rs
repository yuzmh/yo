//! Every operation on elements, on the values where mistakes hide.

mod jit;

use yo_yl::{Access, Builder, Class, Flags, Func, Inst, Op, Param, Scalar, Ty, Val, eval, word};

/// The operations that work on each element.
fn elementwise() -> impl Iterator<Item = Op> {
    Op::ALL.iter().copied().filter(|op| op.has(Class::ELEM))
}

/// Integers at and around the limits.
fn ints(bits: u32) -> Vec<u64> {
    let mask = Scalar::int(bits).mask();
    let half = 1u64 << (bits - 1);
    let near = [0, 1, 2, 3, 5, 7, 100, half - 1, half, half + 1, half / 2];
    let far = [mask, mask - 1, mask / 3, 0x5A5A_1234_8F0F_C3D2];

    let mut out: Vec<u64> = near.iter().chain(&far).map(|v| v & mask).collect();
    out.sort_unstable();
    out.dedup();

    out
}

/// Numbers with every special case, as bits.
fn reals(elem: Scalar) -> Vec<u64> {
    let vals = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1.5,
        2.5,
        -2.5,
        3.0,
        0.1,
        127.5,
        -128.7,
        255.9,
        65504.0,
        2147483648.0,
        -2147483904.0,
        1e10,
        1.8446744073709552e19,
        1e-7,
        1e-40,
        1e38,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let mut b = Builder::new("");

    vals.iter()
        .map(|&v| {
            let c = b.real(Ty::scalar(elem), v);
            b.func().bits(c).unwrap()
        })
        .collect()
}

fn edges(elem: Scalar) -> Vec<u64> {
    if elem.is_float() {
        reals(elem)
    } else {
        ints(elem.bits())
    }
}

/// Reads words, and gives them the type of an operand.
fn operand(b: &mut Builder, ptr: Val, at: Val, ty: Ty) -> Val {
    let word = b.load(ty.with(Scalar::I64), ptr, at);
    let v = b.resize(word, false, Scalar::int(ty.elem().bits()));

    b.cast(Op::Bitcast, v, ty.elem())
}

/// A kernel that computes one operation for each lane of vectors, or on scalars.
fn kernel(op: Op, from: Scalar, to: Scalar, lanes: u32) -> Func {
    let mut b = Builder::new("op");
    let count = op.arity();
    let ptrs: Vec<Val> = (0..count)
        .map(|k| b.param(Param::ptr(&format!("x{k}"), Scalar::I64, Access::Read)))
        .collect();
    let out = b.param(Param::ptr("y", Scalar::I64, Access::Write));

    let i = b.group_id(0);
    let n = b.int(Ty::I32, i64::from(lanes));
    let at = b.elem(Op::Mul, &[i, n], Flags::NSW | Flags::NUW);
    let args: Vec<Val> = (0..count)
        .map(|k| {
            let elem = if op == Op::Select && k == 0 {
                Scalar::BOOL
            } else {
                from
            };
            operand(&mut b, ptrs[k], at, Ty::vector(elem, lanes))
        })
        .collect();

    let v = b.push(Inst::new(op, Ty::vector(to, lanes), &args));
    let v = b.cast(Op::Bitcast, v, Scalar::int(to.bits()));
    let v = b.resize(v, false, Scalar::I64);
    b.store(out, at, v);

    b.finish()
}

/// All combinations of the edges of the operands, up to a whole number of vectors.
fn table(op: Op, from: Scalar) -> Vec<Vec<u64>> {
    let mut edge = edges(from);
    if op.arity() == 3 && op != Op::Select {
        edge.retain(|v| v % 3 != 1);
    }

    let mut rows = vec![Vec::new()];
    for k in 0..op.arity() {
        let vals = if op == Op::Select && k == 0 {
            vec![0, 1]
        } else {
            edge.clone()
        };
        rows = (rows.iter())
            .flat_map(|row: &Vec<u64>| {
                vals.iter().map(|&v| {
                    let mut row = row.clone();
                    row.push(v);
                    row
                })
            })
            .collect();
    }
    while !rows.len().is_multiple_of(8) {
        rows.push(rows[0].clone());
    }

    rows
}

fn bytes(words: impl Iterator<Item = u64>) -> Vec<u8> {
    words.flat_map(u64::to_le_bytes).collect()
}

/// Whether two results are the same. Functions such as `exp` may differ in the last
/// places, and all NaN are equal.
fn same(op: Op, elem: Scalar, a: u64, b: u64) -> bool {
    if !elem.is_float() || a == b {
        return a == b;
    }

    let sign = 1u64 << (elem.bits() - 1);
    let infinite = match elem {
        Scalar::F16 => 0x7C00,
        Scalar::F32 => 0x7F80_0000,
        _ => 0x7FF0_0000_0000_0000,
    };
    let nan = |v: u64| v & !sign > infinite;
    if nan(a) || nan(b) {
        // The sign of a NaN is visible only to those that change it.
        return nan(a) && nan(b);
    }

    op >= Op::Exp && op <= Op::Pow && a & sign == b & sign && a.abs_diff(b) <= 2
}

fn check(op: Op, from: Scalar, to: Scalar) {
    let rows = table(op, from);
    let mut mem: Vec<Vec<u8>> = (0..op.arity())
        .map(|k| bytes(rows.iter().map(|row| row[k])))
        .collect();
    mem.push(vec![0; rows.len() * 8]);

    for lanes in [1, 8] {
        let f = kernel(op, from, to, lanes);
        let grid = [rows.len() as u32 / lanes, 1, 1];

        for passes in jit::LEVELS {
            // This includes rows without a result, which must not stop the process.
            let out = jit::run(&f, passes, grid, &mem, &[]);
            let words = out[op.arity()].chunks(8);

            for (row, word) in rows.iter().zip(words) {
                let got = u64::from_le_bytes(word.try_into().unwrap());
                let Some(want) = eval(op, from, to, row) else {
                    continue;
                };
                assert!(
                    same(op, to, got, want),
                    "{op:?} {from} to {to}, {lanes} lanes, {passes}: \
                     {row:x?} gives {got:#x}, not {want:#x}"
                );
            }
        }
    }
}

#[test]
fn integers_agree() {
    for op in elementwise().filter(|op| op.has(Class::INT) && !op.has(Class::CAST)) {
        for bits in [1, 2, 4, 7, 8, 16, 32, 33, 64] {
            if op.is_dot() && bits != 32 {
                continue;
            }

            let from = Scalar::int(bits);
            let to = if op.has(Class::CMP) {
                Scalar::BOOL
            } else {
                from
            };
            check(op, from, to);
        }
    }
}

#[test]
fn floats_agree() {
    for op in elementwise().filter(|op| op.has(Class::FLOAT) && !op.has(Class::CAST)) {
        for from in [Scalar::F32, Scalar::F64] {
            let to = if op.has(Class::CMP) {
                Scalar::BOOL
            } else {
                from
            };
            check(op, from, to);
        }
    }
}

#[test]
fn choices_agree() {
    let types = [
        Scalar::int(3),
        Scalar::I32,
        Scalar::BF16,
        Scalar::F16,
        Scalar::F32,
    ];
    for elem in types {
        check(Op::Select, elem, elem);
    }
}

#[test]
fn conversions_agree() {
    let ints = [1, 4, 8, 13, 16, 32, 64].map(Scalar::int);
    for from in ints {
        for to in ints {
            if from.bits() < to.bits() {
                check(Op::Zext, from, to);
                check(Op::Sext, from, to);
            } else if from.bits() > to.bits() {
                check(Op::Trunc, from, to);
            }
        }
        for real in [Scalar::F32, Scalar::F64] {
            check(Op::SToF, from, real);
            check(Op::UToF, from, real);
            check(Op::FToS, real, from);
            check(Op::FToU, real, from);
        }
    }

    for (a, b) in [
        (Scalar::F16, Scalar::F32),
        (Scalar::F32, Scalar::F64),
        (Scalar::F16, Scalar::F64),
    ] {
        check(Op::FCast, a, b);
        if b != Scalar::F64 || a != Scalar::F16 {
            check(Op::FCast, b, a);
        }
    }
    for (a, b) in [
        (Scalar::F16, Scalar::I16),
        (Scalar::BF16, Scalar::I16),
        (Scalar::BF16, Scalar::F16),
        (Scalar::F32, Scalar::I32),
        (Scalar::F64, Scalar::I64),
    ] {
        check(Op::Bitcast, a, b);
        check(Op::Bitcast, b, a);
    }
}

#[test]
fn moves_of_lanes_agree() {
    let types = [1, 4, 7, 8, 16, 32, 33, 64].map(Scalar::int);

    for elem in types.into_iter().chain([Scalar::F32, Scalar::F64]) {
        for lanes in [2, 3, 5, 8, 11, 16, 32, 64] {
            move_lanes(elem, lanes);
        }
    }
}

/// Compares lookups by several kinds of indices, and the compression of lanes.
fn move_lanes(elem: Scalar, lanes: u32) {
    let ty = Ty::vector(elem, lanes);
    let mut b = Builder::new("lanes");
    let x = b.param(Param::ptr("x", Scalar::I64, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I64, Access::Write));

    let i = b.group_id(0);
    let n = b.int(Ty::I32, 64);
    let from = b.binary(Op::Mul, i, n);
    let v = operand(&mut b, x, from, ty);
    let raw = b.load(ty.with(Scalar::I64), x, from);
    let zero = b.bits(ty.with(Scalar::I64), 0);
    let mask = b.binary(Op::Slt, raw, zero);

    let mut out = vec![b.compress(v, mask), word::expand(&mut b, v, mask)];

    for (count, index) in [
        (1, 32),
        (3, 8),
        (8, 8),
        (8, 16),
        (16, 32),
        (16, 16),
        (32, 8),
    ] {
        let raw = b.load(Ty::vector(Scalar::I64, count), x, from);
        let most = b.int(b.ty(raw), lanes.into());
        let at = b.binary(Op::URem, raw, most);
        let at = b.resize(at, false, Scalar::int(index));
        out.push(b.lookup(v, at));
    }

    let rows = b.int(Ty::I32, 9);
    let mut to = b.binary(Op::Mul, from, rows);

    for v in out {
        let v = b.cast(Op::Bitcast, v, Scalar::int(elem.bits()));
        let v = b.resize(v, false, Scalar::I64);
        b.store(y, to, v);
        to = b.binary(Op::Add, to, n);
    }

    let f = b.finish();
    let bytes = [
        jit::noise(8 * 64 * 4, u64::from(lanes)),
        vec![0; 8 * 64 * 4 * 9],
    ];
    jit::compare(&f, [4, 1, 1], &bytes, &[]);
}

#[test]
fn reductions_agree() {
    use Op::*;

    for op in [
        Add, Mul, And, Or, Xor, UMin, UMax, SMin, SMax, FAdd, FMul, FMin, FMax,
    ] {
        let types: &[Scalar] = if op.has(Class::INT) {
            &[
                Scalar::BOOL,
                Scalar::int(4),
                Scalar::I8,
                Scalar::I32,
                Scalar::I64,
            ]
        } else {
            &[Scalar::F32, Scalar::F64]
        };
        for &elem in types {
            for lanes in [1, 2, 3, 7, 8, 16, 31, 64, 127] {
                reduce(op, elem, lanes);
            }
        }
    }
}

/// Compares the combination of all lanes. Sums and products get numbers for which every
/// order gives the same.
fn reduce(op: Op, elem: Scalar, lanes: u32) {
    let ty = Ty::vector(elem, lanes);
    let mut b = Builder::new("reduce");
    let x = b.param(Param::ptr("x", Scalar::I64, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I64, Access::Write));
    let i = b.group_id(0);
    let n = b.int(Ty::I32, i64::from(lanes));
    let at = b.binary(Op::Mul, i, n);
    let v = operand(&mut b, x, at, ty);
    let v = b.reduce(op, v, 1);
    let v = b.cast(Op::Bitcast, v, Scalar::int(elem.bits()));
    let v = b.resize(v, false, Scalar::I64);
    b.store(y, i, v);

    let simple = matches!(op, Op::FAdd | Op::FMul);
    let mut c = Builder::new("");
    let vals = if simple {
        [1.0, 2.0, -1.0, 1.0, 1.0, 1.0, 0.5]
            .map(|v| {
                let v = c.real(Ty::scalar(elem), v);
                c.func().bits(v).unwrap()
            })
            .to_vec()
    } else {
        let mut vals = edges(elem);
        // One of each kind of NaN is enough, and results have only one.
        vals.rotate_left(1);
        vals
    };
    let count = 6 * lanes as usize;
    let words = (0..count).map(|k| vals[(k * 5 + k / 7) % vals.len()]);
    let f = b.finish();
    jit::compare(&f, [6, 1, 1], &[bytes(words), vec![0; 48]], &[]);
}
