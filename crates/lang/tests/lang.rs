//! Types, shapes, scopes and errors of the language. The interpreter of Yolang runs what
//! has to be computed in the tests of `yo`.

use yo_lang::{
    Arith, DType, Elem, Fault, Generic, Generics, Guard, Lanes, Loop, Num, Operand, Param, Pick,
    Range, Res, Trace,
};
use yo_yl::{Flags, verify};

fn trace() -> Trace {
    Trace::new("test", Flags::NONE)
}

/// Returns the text of an error of the wrong type.
fn wrong_type<T>(out: Res<T>) -> String {
    match out {
        Err(Fault::Type(text)) => text,
        Err(Fault::Value(text)) => panic!("a wrong value: {text}"),
        _ => panic!("this is an error"),
    }
}

/// Returns the text of an error of the wrong value.
fn wrong_value<T>(out: Res<T>) -> String {
    match out {
        Err(Fault::Value(text)) => text,
        Err(Fault::Type(text)) => panic!("a wrong type: {text}"),
        _ => panic!("this is an error"),
    }
}

#[test]
fn types_join_if_nothing_is_lost() -> Res<()> {
    let t = trace();
    let of = |dtype| t.cast(1, dtype);

    for (a, b, out) in [
        (DType::I8, DType::I32, Some(DType::I32)),
        (DType::U8, DType::I16, Some(DType::I16)),
        (DType::I16, DType::F32, Some(DType::F32)),
        (DType::U32, DType::I32, None),
        (DType::I32, DType::F32, None),
    ] {
        let sum = t.add(of(a)?, of(b)?).ok().map(|v| v.dtype);
        assert_eq!(sum, out, "{a} and {b}");
    }

    // Numbers take the type of the other side, if it has them.
    assert_eq!(t.add(of(DType::U8)?, 200)?.dtype, DType::U8);
    assert!(t.add(of(DType::U8)?, 256).is_err());

    let text = wrong_type(t.add(of(DType::I32)?, 0.5));
    assert!(text.contains("yl.f32"), "{text}");

    Ok(())
}

#[test]
fn shapes_broadcast() -> Res<()> {
    let t = trace();
    let a = t.iota(&[4, 1])?;
    let b = t.iota(&[3])?;

    let sum = t.add(a, b)?;
    assert_eq!(t.dims(sum)?, [4, 3]);
    assert_eq!(t.dims(t.transpose(sum)?)?, [3, 4]);
    assert_eq!(t.dims(t.reshape(sum, &[2, -1])?)?, [2, 6]);
    assert_eq!(
        t.dims(t.reduce(sum, Arith::Add, Some(&[-1]), true)?)?,
        [4, 1]
    );
    assert!(t.dims(t.reduce(sum, Arith::Max, None, false)?)?.is_empty());

    assert!(t.add(t.iota(&[4])?, b).is_err());
    assert!(t.reshape(sum, &[5, -1]).is_err());
    assert!(t.reduce(sum, Arith::Add, Some(&[2]), false).is_err());

    Ok(())
}

#[test]
fn vectors_have_lanes() -> Res<()> {
    let t = trace();
    let v = t.vec(&[1.into(), 2.5.into(), 3.into()])?;

    assert_eq!((v.dtype, t.lanes(v)?), (DType::F32, 3));
    assert_eq!(t.lanes(t.lane(v, -1)?)?, 1);
    assert_eq!(t.lanes(t.shuffle(v, &[2, 1], None)?)?, 2);

    assert!(t.lane(v, 3).is_err());
    let text = wrong_value(t.splat(1, 65));
    assert_eq!(text, "vectors have 2 to 64 lanes, not 65");

    Ok(())
}

#[test]
fn values_stay_in_their_block() -> Res<()> {
    let t = trace();
    let i = t.group_id(0)?;

    let mut inner = None;
    let [_] = t.branch(
        t.gt(i, 3)?,
        || {
            let v = t.add(i, 1)?;
            inner = Some(v);

            Ok([v.into()])
        },
        || Ok([i.into()]),
    )?;

    assert!(t.add(inner.expect("the side was traced"), 1).is_err());
    assert!(t.check(i).is_ok());

    // Nor does a value fit into another kernel.
    assert!(trace().add(i, 1).is_err());

    Ok(())
}

#[test]
fn loops_find_the_types_of_variables() -> Res<()> {
    let t = trace();
    let x = t.pointer("x", DType::F64, None)?;
    let n = t.scalar("n", DType::I32, Range::ALL)?;

    // The variable starts as a number, and becomes an f64.
    let [sum] = t.for_loop(Loop::new(0, n).step(2), [0.into()], |k, [sum]| {
        Ok([t.add(sum, t.load(x, k)?)?.into()])
    })?;
    assert_eq!(sum.dtype(), DType::F64);
    t.store(x, 0, sum)?;

    let text = wrong_value(t.for_loop(Loop::new(0, n).step(0), [], |_, []| Ok([])));
    assert!(text.ends_with("a loop has a positive step"), "{text}");
    assert!(t.condition(sum).is_err());

    assert!(verify(&t.finish().func).is_ok());

    Ok(())
}

/// What a program can get wrong is a [`Fault`], and no panic.
#[test]
fn mistakes_are_faults() -> Res<()> {
    let t = trace();
    let x = t.pointer("x", DType::F32, None)?;
    let v = t.iota(&[2, 3])?;

    // The product of the extents does not fit into 64 bits. Twice 2^63 + 3 is 6 then.
    assert!(t.reshape(v, &[1 << 40, 1 << 40]).is_err());
    assert!(t.reshape(v, &[2, i64::MAX, 3]).is_err());
    assert!(t.reshape(v, &[-1, 1 << 40, 1 << 40]).is_err());
    assert!(t.reshape(v, &[3 << 32, 1 << 31, 3 << 30, 2]).is_err());
    assert!(t.permute(v, &[i64::MIN, 0]).is_err());

    // Only some operations combine many elements.
    let text = wrong_value(t.reduce(v, Arith::Sub, None, false));
    assert_eq!(
        text,
        "- does not combine elements: use add, mul, min, max, and, or or xor"
    );
    assert!(t.scan(v, Arith::Lt, 0).is_err());
    assert!(t.sub_reduce(1, Arith::Quot).is_err());
    assert!(t.atomic(x, 0, 1, Some(Arith::Div)).is_err());

    // Integers divide by zero in no way.
    for f in [Trace::quot, Trace::rem, Trace::floor_div, Trace::modulo] {
        assert_eq!(wrong_value(f(&t, v, 0)), "division by zero");
    }

    // Vectors in memory have as many lanes as others.
    for n in [0, 1, 65] {
        let text = wrong_value(t.private(DType::F32, Some(n), 4));
        assert_eq!(text, format!("vectors have 2 to 64 lanes, not {n}"));
    }

    // Values exist already.
    let text = wrong_value(t.scalar("late", DType::F32, Range::ALL));
    assert_eq!(text, "parameters come before anything else in a kernel");
    assert!(t.pointer("late", DType::F32, None).is_err());

    Ok(())
}

#[test]
fn a_loop_has_limited_variables() -> Res<()> {
    let t = trace();
    let i = t.group_id(0)?;

    let next = |vars: [Operand; 200]| -> Res<[Operand; 200]> {
        let mut out = vars;
        for x in &mut out {
            *x = t.add(*x, i)?.into();
        }
        Ok(out)
    };

    let many = "at most 124 variables can change in a loop or condition of the kernel, not 200";
    let start = [0.into(); 200];
    assert_eq!(
        wrong_value(t.for_loop(Loop::new(0, 3), start, |_, vars| next(vars))),
        many
    );
    assert_eq!(
        wrong_value(t.while_loop(start, |[a, ..]| t.lt(a, i), next)),
        many
    );
    assert_eq!(
        wrong_value(t.branch(t.gt(i, 0)?, || next(start), || Ok(start))),
        many
    );

    Ok(())
}

#[test]
fn errors_name_the_variable() -> Res<()> {
    let t = trace();
    let i = t.group_id(0)?;
    let x = t.cast(0.5, DType::F32)?;

    // The variable starts as a real number, and becomes an integer.
    let text = wrong_type(t.for_loop(Loop::new(0, 3), [0.5.into()], |k, _| Ok([k])));
    assert!(text.starts_with("`variable 0`"), "{text}");

    let text = wrong_type(t.branch(t.gt(i, 0)?, || Ok([x.into()]), || Ok([i.into()])));
    assert!(text.starts_with("`variable 0`"), "{text}");
    assert!(text.contains("f32 and i32 do not mix"), "{text}");

    Ok(())
}

#[test]
fn threads_come_first() -> Res<()> {
    let late = "yl.group comes first, and only once";

    // Not inside of a block.
    let t = trace();
    let yes = t.scalar("yes", DType::U1, Range::ALL)?;
    let out = t.branch(yes, || t.group(4, None).map(|()| []), || Ok([]));
    assert_eq!(wrong_value(out), late);
    t.group(4, None)?;
    assert_eq!(wrong_value(t.group(4, None)), late);

    let t = trace();
    let out = t.for_loop(Loop::new(0, 3), [], |_, []| t.group(4, None).map(|()| []));
    assert_eq!(wrong_value(out), late);

    // Not after a tile, even one of constants.
    let t = trace();
    t.broadcast_to(1, &[4])?;
    assert_eq!(wrong_value(t.group(4, None)), late);

    // The vectors among the parameters were there before.
    let t = trace();
    let elem = Elem::from(DType::F32).vec(Lanes::Is(4));
    t.params(&[Param::scalar("a", elem)], &[], &[], &[])?;
    t.group(4, None)
}

#[test]
fn a_finished_trace_is_empty() -> Res<()> {
    let t = trace();
    let i = t.group_id(0)?;
    let clone = t.clone();
    t.finish();

    assert!(clone.add(i, 1).is_err());
    assert!(clone.group_id(0).is_ok());

    Ok(())
}

#[test]
fn blocks_that_fail_give_their_error() {
    let t = trace();
    let out = t.for_loop(Loop::new(0, 3), [], |_, []| Fault::value("enough"));

    assert_eq!(wrong_value(out), "enough");
}

#[test]
fn memory_has_types_and_guards() -> Res<()> {
    let t = trace();
    let x = t.pointer("x", DType::U8, None)?;
    let v = t.pointer("v", DType::F32, Some(4))?;
    let i = t.range(8, 0)?;

    assert_eq!(t.dims(t.load(v, i)?)?, [8, 4]);
    assert!(t.load(x, 0.5).is_err());
    assert!(t.store(x, i, 0.5).is_err());
    t.store_with(x, i, 7, Guard::mask(t.lt(i, 3)?))?;
    t.store_with(x, i, 7, Guard::INSIDE)?;

    // The extent of `x` has to become a parameter.
    let missing = t.finish().missing;
    assert_eq!(missing.len(), 1);
    assert_eq!(missing[0].0, 0);

    Ok(())
}

#[test]
fn ranges_fit_their_type() {
    assert!(Range::new(0, 255).check(DType::U8).is_ok());

    let text = wrong_value(Range::new(0, 256).check(DType::U8));
    assert_eq!(text, "0 to 256 is no range of u8, which has 0 to 255");
    let text = wrong_type(Range::new(0, 1).check(DType::F32));
    assert_eq!(text, "only integers have min and max, not f32");
}

#[test]
fn parameters_come_first() -> Res<()> {
    let params = [
        Param::ptr("x", Elem::var(0).vec(Lanes::Var(1))),
        Param::scalar("a", Elem::var(0).vec(Lanes::Var(1))),
        Param::constant("B"),
        Param::ranged("n", DType::I32, 0, 9),
    ];

    let t = trace();
    let types = [Pick::Type(DType::F32), Pick::Int(4)];
    let args = t.params(&params, &[DType::F32], &types, &[])?;
    assert_eq!(args.len(), 4);

    // The array, four lanes and the number.
    let func = t.finish().func;
    let names: Vec<&str> = func.params.iter().map(|p| &p.name[..]).collect();
    assert_eq!(names, ["x", "a.0", "a.1", "a.2", "a.3", "n"]);

    Ok(())
}

#[test]
fn arguments_agree_on_type_parameters() {
    let generics = Generics(vec![Generic::of("T", DType::FLOAT), Generic::int("N")]);
    let elem = Elem::var(0).vec(Lanes::Var(1));
    let mut picks = generics.unknown();
    let mut meet = |name, dtype, lanes| elem.meet(&generics, &mut picks, name, dtype, lanes);

    assert_eq!(meet("x", Some(DType::F32), Some(4)), Ok(()));
    assert_eq!(
        meet("y", Some(DType::F64), Some(4)),
        Err("`y` has f64, but `T` is f32".into())
    );
    assert_eq!(
        meet("z", None, Some(8)),
        Err("`z` has 8 lanes, but `N` is 4".into())
    );
    assert_eq!(
        generics.finish(&picks),
        Ok(vec![Pick::Type(DType::F32), Pick::Int(4)])
    );

    // A number is no type.
    let texts = [Elem::var(1), Elem::var(0).vec(Lanes::Var(0)), Elem::var(2)]
        .map(|elem| generics.check("x", &elem).unwrap_err());
    assert_eq!(
        texts,
        [
            "`x` needs a type, but `N` is a number",
            "`x` needs a number, but `T` is a type",
            "`x` has the type parameter 2, which does not exist"
        ]
    );
    assert_eq!(generics.check("x", &elem), Ok(()));

    let none = generics.finish(&generics.unknown()).unwrap_err();
    assert_eq!(
        none,
        "no argument tells the type `T`: give it by name, as in T=yl.f32"
    );
}

#[test]
fn types_have_a_range() {
    assert_eq!(DType::I8.range(), (Num::Int(-128), Num::Int(127)));
    assert_eq!(DType::U1.range(), (Num::Int(0), Num::Int(1)));

    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let (least, most) = dtype.range();
        assert_eq!(dtype.decode(dtype.encode(most)), most);
        assert_eq!(least.real(), -most.real());

        // The next greater bits are infinity.
        let next = dtype.decode(dtype.encode(most) + 1);
        assert_eq!(next, Num::Real(f64::INFINITY));
    }
}
