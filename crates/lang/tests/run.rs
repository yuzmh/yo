//! What kernels compute, as the interpreter of Yolang runs them.

use yo_lang::{
    Argument, Arith, DType, Fault, Guard, Loop, Num, Operand, Param, Pointer, Res, Trace, Value,
};
use yo_yl::{Arg, Flags, Machine, verify};

/// Runs a kernel once, which gets one array with the elements `x`. Returns these after it.
fn run(dtype: DType, x: &[Num], body: impl Fn(&Trace, Pointer) -> Res<()>) -> Vec<Num> {
    let params = [Param::ptr("x", dtype)];
    let mut sizes = Vec::new();

    let func = loop {
        let t = Trace::new("run", Flags::NONE);
        let args = t.params(&params, &[dtype], &[], &sizes).unwrap();
        let Argument::Pointer(p) = args[0] else {
            panic!("this is an array")
        };
        body(&t, p).unwrap();

        let traced = t.finish();
        if traced.missing.is_empty() {
            break traced.func;
        }
        sizes.extend(traced.missing);
    };
    verify(&func).unwrap_or_else(|e| panic!("{e}\n{func}"));

    let size = dtype.bits() as usize / 8;
    let bytes = |v: &Num| dtype.encode(*v).unwrap().to_le_bytes()[..size].to_vec();
    let mut machine = Machine::new(vec![x.iter().flat_map(bytes).collect()]);

    let extents = sizes.iter().map(|_| Arg::Bits(x.len() as u64));
    let args: Vec<Arg> = [Arg::Mem(0, 0)].into_iter().chain(extents).collect();
    machine.run(&func, [1; 3], &args).unwrap();

    let number = |bytes: &[u8]| {
        let mut bits = [0; 8];
        bits[..size].copy_from_slice(bytes);
        dtype.decode(u64::from_le_bytes(bits))
    };

    machine.mem[0].chunks(size).map(number).collect()
}

/// Returns the values that a kernel computes, which have the type `dtype`.
fn list(dtype: DType, count: usize, f: impl Fn(&Trace) -> Res<Vec<Value>>) -> Vec<Num> {
    let zeros = vec![Num::Int(0); count];

    run(dtype, &zeros, |t, p| {
        let vals = f(t)?;
        assert_eq!(vals.len(), count);

        for (k, v) in vals.into_iter().enumerate() {
            assert_eq!(v.dtype, dtype);
            t.store(p, k as i32, v)?;
        }

        Ok(())
    })
}

/// Returns one value that a kernel computes.
fn one(dtype: DType, f: impl Fn(&Trace) -> Res<Value>) -> Num {
    list(dtype, 1, |t| Ok(vec![f(t)?]))[0]
}

fn ints<const N: usize>(list: [i128; N]) -> Vec<Num> {
    list.map(Num::Int).to_vec()
}

#[test]
fn integers_divide_as_in_python() {
    let edges = |dtype: DType| {
        let (min, max) = dtype.limits();
        [min, min + 1, min + 7, 0, 1, 2, 3, 8, max - 1, max]
    };

    for dtype in [DType::I8, DType::U8, DType::I32, DType::U64, DType::I64] {
        let (min, _) = dtype.limits();

        for a in edges(dtype) {
            let divisors = edges(dtype).into_iter().chain(edges(dtype).map(|b| -b));
            let fits = |b: &i128| dtype.encode(Num::Int(*b)).is_ok();

            for b in divisors.filter(|b| *b != 0 && fits(b) && !(a == min && *b == -1)) {
                // The divisor is a constant of the host, and one that hides from the trace.
                let out = run(dtype, &ints([a, b, 0, 0]), |t, p| {
                    let (x, y) = (t.load(p, 0)?, t.load(p, 1)?);
                    let same = t.eq(t.floor_div(x, y)?, t.floor_div(x, Num::Int(b))?)?;
                    t.assume(same)?;
                    let same = t.eq(t.modulo(x, y)?, t.modulo(x, Num::Int(b))?)?;
                    t.assume(same)?;

                    t.store(p, 2, t.floor_div(x, y)?)?;
                    t.store(p, 3, t.modulo(x, y)?)
                });

                let quot = a.div_euclid(b) - i128::from(b < 0 && a.rem_euclid(b) != 0);
                assert_eq!(out[2..], ints([quot, a - quot * b]), "{dtype}: {a} and {b}");
            }
        }
    }
}

#[test]
fn casts_stop_or_wrap() {
    let float = |to, v: f64| one(to, |t| t.cast(t.cast(v, DType::F64)?, to));

    assert_eq!(float(DType::I32, f64::NAN), Num::Int(0));
    assert_eq!(float(DType::I32, -1e10), Num::Int(i32::MIN.into()));
    assert_eq!(float(DType::I8, 1e10), Num::Int(127));
    assert_eq!(float(DType::U8, -7.5), Num::Int(0));
    assert_eq!(float(DType::I64, f64::INFINITY), Num::Int(i64::MAX.into()));
    assert_eq!(float(DType::U64, f64::INFINITY), Num::Int(u64::MAX.into()));

    let int = |to, from, v: i128| one(to, |t| t.cast(t.cast(Num::Int(v), from)?, to));

    assert_eq!(int(DType::U8, DType::I32, 300), Num::Int(44));
    assert_eq!(int(DType::I64, DType::I8, -3), Num::Int(-3));
    assert_eq!(
        int(DType::I64, DType::U32, 0xFFFF_FFFF),
        Num::Int(0xFFFF_FFFF)
    );
    assert_eq!(int(DType::U32, DType::I32, -1), Num::Int(0xFFFF_FFFF));

    // A NaN is no zero.
    let some = one(DType::I32, |t| {
        t.cast(
            t.cast(t.cast(f64::NAN, DType::F32)?, DType::U1)?,
            DType::I32,
        )
    });
    assert_eq!(some, Num::Int(1));
}

/// A large integer does not become a double on its way to a narrower float.
#[test]
fn numbers_are_rounded_once() {
    for v in [
        0,
        -1,
        (1 << 60) + (1 << 36) + 1,
        i128::from(u64::MAX),
        -(1 << 80),
    ] {
        let single = one(DType::F32, |t| t.cast(Num::Int(v), DType::F32));
        assert_eq!(single, Num::Real(f64::from(v as f32)), "{v}");

        let double = one(DType::F64, |t| t.cast(Num::Int(v), DType::F64));
        assert_eq!(double, Num::Real(v as f64), "{v}");
    }

    // With 8 digits, the first number is a tie, and the second is above it.
    let brain = |v: i64| one(DType::BF16, |t| t.cast(v, DType::BF16));
    assert_eq!(brain((1 << 60) + (1 << 52)), brain(1 << 60));
    assert_eq!(
        brain((1 << 60) + (1 << 52) + 1),
        brain((1 << 60) + (1 << 53))
    );
}

/// The type of all operands is found in any order.
#[test]
fn several_types_join_in_any_order() {
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let out = one(DType::I16, |t| {
            let all = [
                t.cast(200, DType::U8)?,
                t.cast(-100, DType::I8)?,
                t.cast(1000, DType::I16)?,
            ];
            let v = t.vec(&order.map(|k| all[k].into()))?;

            t.reduce(v, Arith::Add, None, false)
        });
        assert_eq!(out, Num::Int(1100), "{order:?}");
    }
}

#[test]
fn rotations_keep_the_type() {
    let turn =
        |dtype, x: i128, by: Operand| one(dtype, |t| t.rotl(t.cast(Num::Int(x), dtype)?, by));

    assert_eq!(turn(DType::U8, 129, 1.into()), Num::Int(3));
    // The amount is taken modulo the width.
    assert_eq!(turn(DType::U8, 129, (-7).into()), Num::Int(3));
    assert_eq!(turn(DType::U8, 129, 257.into()), Num::Int(3));
    assert_eq!(turn(DType::I8, 1, 7.into()), Num::Int(-128));

    // Its type does not matter.
    for by in [DType::I32, DType::U64, DType::U8] {
        let out = one(DType::U8, |t| {
            t.rotl(t.cast(129, DType::U8)?, t.cast(9, by)?)
        });
        assert_eq!(out, Num::Int(3), "{by}");
    }

    let out = one(DType::U32, |t| {
        let (a, b) = (t.cast(1, DType::U32)?, t.cast(0x8000_0000_u32, DType::U32)?);
        t.fshl(a, b, t.cast(-31, DType::I32)?)
    });
    assert_eq!(out, Num::Int(3));
}

#[test]
fn a_shuffle_takes_the_same_vector_twice() {
    let out = list(DType::I32, 3, |t| {
        let v = t.iota_lanes(4)?;
        let v = t.shuffle(v, &[1, 7, 4], Some(v.into()))?;

        (0..3).map(|k| t.lane(v, k)).collect()
    });

    assert_eq!(out, ints([1, 3, 0]));
}

/// Each variable gets its type from the next one, so each trial finds one more.
#[test]
fn types_wander_through_many_variables() {
    let out = run(DType::F64, &[Num::Real(0.5), Num::Int(0)], |t, p| {
        let vars = t.for_loop(Loop::new(0, 20), [0.into(); 12], |_, mut vars| {
            vars.rotate_left(1);
            vars[11] = t.load(p, 0)?.into();
            Ok(vars)
        })?;

        t.store(p, 1, vars[0])
    });

    assert_eq!(out[1], Num::Real(0.5));
}

/// Variables start as numbers, and become tiles or values of another type.
#[test]
fn loops_nest() {
    let out = run(DType::I32, &ints([0; 4]), |t, p| {
        let [sum, last] = t.for_loop(Loop::new(0, 3), [0.into(), 7.into()], |i, [sum, _]| {
            let [sum] = t.for_loop(Loop::new(0, i), [sum], |j, [sum]| {
                let [more] = t.branch(
                    t.eq(j, 1)?,
                    || Ok([t.iota(&[4])?.into()]),
                    || Ok([100.into()]),
                )?;

                Ok([t.add(sum, more)?.into()])
            })?;

            Ok([sum, i])
        })?;

        t.store(p, t.iota(&[4])?, t.add(sum, last)?)
    });

    // The inner loop runs for j = 0; 0, 1.
    assert_eq!(out, ints([202, 203, 204, 205]));
}

#[test]
fn loops_that_never_run_keep_the_start() {
    let out = list(DType::I32, 3, |t| {
        let [a] = t.for_loop(Loop::new(5, 5), [3.into()], |i, _| Ok([i]))?;
        let [b] = t.for_loop(Loop::new(5, -5), [4.into()], |i, _| Ok([i]))?;
        let [c] = t.while_loop(
            [5.into()],
            |[c]| t.lt(c, 0),
            |[c]| Ok([t.add(c, 1)?.into()]),
        )?;

        [a, b, c]
            .map(|x| t.cast(x, DType::I32))
            .into_iter()
            .collect()
    });

    assert_eq!(out, ints([3, 4, 5]));
}

/// A counter near the limit of its type stops.
#[test]
fn loops_end_at_the_limit() {
    let out = one(DType::I32, |t| {
        let l = Loop::new(i32::MAX - 3, i32::MAX).step(2);
        let [n] = t.for_loop(l, [0.into()], |_, [n]| Ok([t.add(n, 1)?.into()]))?;

        t.cast(n, DType::I32)
    });

    assert_eq!(out, Num::Int(2));
}

#[test]
fn guards_leave_out_what_is_outside() {
    let x = ints([10, 11, 12, 13, 14, 15]);

    // The size is that of the array, and the index is negative or too large.
    let out = run(DType::I32, &x, |t, p| {
        let i = t.sub(t.iota(&[6])?, 2)?;
        let v = t.load_with(p, i, None, Guard::INSIDE, Some((-1).into()))?;
        t.store(p, t.iota(&[6])?, v)
    });
    assert_eq!(out, ints([-1, -1, 10, 11, 12, 13]));

    // A vector at a scalar index has neighbors.
    for wide in [DType::I32, DType::I64] {
        let out = run(DType::I32, &x, |t, p| {
            let i = t.cast(4, wide)?;
            let v = t.load_with(p, i, Some(4), Guard::INSIDE, Some(7.into()))?;
            t.store(p, 0, v)?;
            t.store_with(p, t.cast(-3, wide)?, v, Guard::INSIDE)
        });
        assert_eq!(out, ints([7, 15, 7, 7, 14, 15]), "{wide}");
    }
}

/// Vectors in memory have their extent, and a tile of indices one more axis.
#[test]
fn memory_of_vectors() {
    let out = run(DType::I32, &ints([0; 8]), |t, p| {
        let box_ = t.private(DType::I32, Some(4), 2)?;
        t.store(box_, t.iota(&[2])?, t.iota(&[2, 4])?)?;

        // The second vector is there, but the third is not.
        let v = t.load_with(box_, 1, None, Guard::INSIDE, None)?;
        let w = t.load_with(box_, 2, None, Guard::INSIDE, Some(t.size(box_)?.into()))?;
        t.store(p, 0, v)?;
        t.store(p, 4, w)?;

        let mask = t.gt(t.iota(&[2])?, 0)?;
        let other = t.load_with(box_, t.iota(&[2])?, None, Guard::mask(mask), Some(9.into()))?;
        t.store(p, 6, t.reduce(other, Arith::Add, None, false)?)
    });

    assert_eq!(out, ints([4, 5, 6, 7, 2, 2, 58, 2]));
}

#[test]
fn shapes_change_and_combine() {
    // [[0, 1, 2], [3, 4, 5]]
    let out = run(DType::I32, &ints([0; 6]), |t, p| {
        let v = t.scan(t.iota(&[2, 3])?, Arith::Add, 0)?;
        t.store(p, t.transpose(t.iota(&[3, 2])?)?, v)
    });
    // Sums are 0, 1, 2, 3, 5, 7.
    assert_eq!(out, ints([0, 3, 1, 5, 2, 7]));

    // Extents of 1 at every place.
    let out = list(DType::I32, 2, |t| {
        let v = t.iota(&[1, 3, 1])?;
        let a = t.reduce(v, Arith::Max, Some(&[0, -1]), true)?;
        assert_eq!(t.dims(a)?, [1, 3, 1]);
        let b = t.reduce(v, Arith::Add, Some(&[1]), false)?;
        assert_eq!(t.dims(b)?, [1, 1]);

        Ok(vec![
            t.reduce(a, Arith::Add, None, false)?,
            t.reduce(b, Arith::Add, None, false)?,
        ])
    });
    assert_eq!(out, ints([3, 3]));
}

#[test]
fn a_nan_is_ignored_and_kept() {
    let nan = f64::NAN;
    let out = list(DType::F64, 4, |t| {
        let x = t.cast(nan, DType::F64)?;

        Ok(vec![
            t.min(x, 1)?,
            t.max(1, x)?,
            t.select(t.eq(x, x)?, t.cast(1, DType::F64)?, 2)?,
            t.select(t.ne(x, x)?, t.cast(1, DType::F64)?, 2)?,
        ])
    });

    assert_eq!(out, [1.0, 1.0, 2.0, 1.0].map(Num::Real));
}

/// A block that fails is as if it were never there.
#[test]
fn a_kernel_goes_on_after_a_fault() {
    let fail = || Fault::value("enough");

    let out = run(DType::I32, &ints([0; 4]), |t, p| {
        let i = t.load(p, 0)?;
        let yes = t.eq(i, 0)?;

        assert!(t.for_loop(Loop::new(0, 3), [], |_, []| fail()).is_err());
        t.store(p, 0, 1)?;
        assert!(t.while_loop([], |[]| Ok(yes), |[]| fail()).is_err());
        t.store(p, 1, 2)?;
        assert!(t.branch(yes, || Ok([]), fail).is_err());
        t.store(p, 2, 3)?;

        // The sides have no common type.
        let float = t.cast(0.5, DType::F32)?;
        assert!(
            t.branch(yes, || Ok([float.into()]), || Ok([i.into()]))
                .is_err()
        );
        t.store(p, 3, 4)
    });

    assert_eq!(out, ints([1, 2, 3, 4]));
}
