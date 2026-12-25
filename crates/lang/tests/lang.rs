//! Types, shapes, scopes and errors of the language. The interpreter of Yolang runs what
//! has to be computed in the tests of `yo`.

use yo_lang::{
    Arith, DType, Elem, Fault, Generic, Generics, Guard, Lanes, Loop, Param, Pick, Range, Res,
    Trace,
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
        Ok(_) => panic!("this is an error"),
    }
}

/// Returns the text of an error of the wrong value.
fn wrong_value<T>(out: Res<T>) -> String {
    match out {
        Err(Fault::Value(text)) => text,
        Err(Fault::Type(text)) => panic!("a wrong type: {text}"),
        Ok(_) => panic!("this is an error"),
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
        assert_eq!(DType::join(a, b), out, "{a} and {b}");
    }

    // Numbers take the type of the other side, if it has them.
    assert_eq!(t.add(of(DType::U8)?, 200)?.dtype, DType::U8);
    assert!(t.add(of(DType::U8)?, 256).is_err());

    let text = wrong_value(t.add(of(DType::I32)?, 0.5));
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

#[test]
fn blocks_that_fail_end_the_kernel() {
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

    let none = generics.finish(&generics.unknown()).unwrap_err();
    assert_eq!(
        none,
        "no argument tells the type `T`: give it by name, as in T=yl.f32"
    );
}
