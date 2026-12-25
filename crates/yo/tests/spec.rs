//! Kernels in the typed language, launched on every device.

use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

use yo::{Device, Given, Level, Program, Result, Tensor, open};
use yo_lang::{Arith, DType, Elem, Generic, Guard, Lanes, Loop, Num, Param};

/// Runs a test on the reference and the CPU.
fn each(f: impl Fn(&Device) -> Result<()>) {
    for name in ["ref", "cpu"] {
        let device = open(name, Level::Balanced).unwrap();
        f(&device).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// Returns the text of an error.
fn wrong<T>(out: Result<T>) -> String {
    match out {
        Err(e) => e.0,
        Ok(_) => panic!("this is an error"),
    }
}

/// Returns `y[i] = a * x[i] + B`, for floats.
fn scale() -> Program {
    Program::new(
        "scale",
        vec![Generic::of("T", DType::FLOAT)],
        vec![
            Param::ptr("x", Elem::var(0)),
            Param::ptr("y", Elem::var(0)),
            Param::scalar("a", Elem::var(0)),
            Param::constant("B"),
        ],
        |t, args| {
            let i = t.range(4, 0)?;
            let v = t.mul(t.load(args.ptr("x")?, i)?, args.value("a")?)?;

            t.store(args.ptr("y")?, i, t.add(v, args.num("B")?)?)
        },
    )
    .unwrap()
}

#[test]
fn a_variant_for_each_type_and_constant() {
    each(|device| {
        let scale = scale();

        for (dtype, plus) in [
            (DType::F32, Num::Int(1)),
            (DType::F64, Num::Int(1)),
            (DType::F64, Num::Real(1.0)),
            (DType::F64, Num::Int(1)),
        ] {
            let x = Tensor::new(device, &[1.0f32, 2.0, 3.0, 4.0], &[4])?.cast(dtype)?;
            let y = Tensor::empty(device, &[4], dtype)?;
            let args = [(&x).into(), (&y).into(), 0.5.into(), plus.into()];

            scale.launch([1, 1, 1], &args, &[])?;
            let out = y.cast(DType::F32)?.to_vec::<f32>()?;
            assert_eq!(out, [1.5, 2.0, 2.5, 3.0]);
        }

        // An integer is another constant than the real number of the same value.
        let stats = scale.spec().stats();
        assert_eq!((stats.hits, stats.misses, stats.variants), (1, 3, 3));

        scale.spec().clear();
        assert_eq!(scale.spec().stats().variants, 0);

        Ok(())
    });
}

#[test]
fn arrays_that_overlap_have_their_own_variant() {
    each(|device| {
        let scale = scale();
        let x = Tensor::new(device, &[1.0f32, 2.0, 3.0, 4.0], &[4])?;

        for _ in 0..2 {
            scale.launch(
                [1, 1, 1],
                &[(&x).into(), (&x).into(), 2.into(), 0.into()],
                &[],
            )?;
        }

        assert_eq!(x.to_vec::<f32>()?, [4.0, 8.0, 12.0, 16.0]);
        let variants = scale.spec().variants();
        assert_eq!(variants.len(), 1);
        assert_ne!(variants[0].key.overlap, 0);

        Ok(())
    });
}

#[test]
fn arrays_with_gaps_are_copied_and_written_back() {
    each(|device| {
        let scale = scale();
        let x = Tensor::new(device, &[1.0f32, 2.0, 3.0, 4.0], &[4, 1])?.broadcast_to(&[4, 2])?;
        let y = Tensor::zeros(device, &[4, 2], DType::F32)?;
        let args = [
            (&x.slice(1, 1, 1)?).into(),
            (&y.slice(1, 1, 1)?).into(),
            2.into(),
            1.into(),
        ];

        scale.launch([1, 1, 1], &args, &[])?;
        assert_eq!(y.to_vec::<f32>()?, [0.0, 3.0, 0.0, 5.0, 0.0, 7.0, 0.0, 9.0]);

        Ok(())
    });
}

#[test]
fn compiled_ahead() {
    each(|device| {
        let runs = Arc::new(AtomicU32::new(0));
        let count = runs.clone();
        let fill = Program::new(
            "fill",
            vec![Generic::of("T", &[])],
            vec![Param::ptr("y", Elem::var(0)), Param::constant("V")],
            move |t, args| {
                count.fetch_add(1, Ordering::Relaxed);
                let v = t.cast(args.num("V")?, args.dtype("T")?)?;

                t.store(args.ptr("y")?, t.range(64, 0)?, v)
            },
        )?;

        let v = fill.compile(device, &[("T", Given::Type(DType::U8)), ("V", 7.into())])?;
        assert_eq!(v.key.dtypes, [DType::U8]);
        assert!(v.key.aligned);

        let y = Tensor::empty(device, &[64], DType::U8)?;
        fill.launch([1, 1, 1], &[(&y).into(), 7.into()], &[])?;
        assert_eq!(y.to_vec::<u8>()?, [7; 64]);
        assert_eq!(runs.load(Ordering::Relaxed), 1);

        let text = wrong(fill.compile(device, &[("V", 7.into())]));
        assert!(text.contains("give the type of `y`"), "{text}");
        let text = wrong(fill.compile(device, &[("T", Given::Type(DType::U8))]));
        assert!(text.contains("the constant `V` is missing"), "{text}");
        let text = wrong(fill.compile(device, &[("W", 7.into())]));
        assert!(text.contains("there is no parameter `W`"), "{text}");

        Ok(())
    });
}

#[test]
fn vectors_with_any_number_of_lanes() {
    each(|device| {
        let shift = Program::new(
            "shift",
            vec![Generic::int("N")],
            vec![
                Param::ptr("x", Elem::from(DType::I32).vec(Lanes::Var(0))),
                Param::scalar("by", Elem::from(DType::I32).vec(Lanes::Var(0))),
            ],
            |t, args| {
                let x = args.ptr("x")?;
                let i = t.group_id(0)?;
                let v = t.mul(t.load(x, i)?, args.int::<i64>("N")?)?;

                t.store(x, i, t.add(v, args.value("by")?)?)
            },
        )?;

        let x = Tensor::new(device, &[1, 2, 3, 4, 5, 6, 7, 8], &[2, 4])?;
        let by = Given::Nums([10, 20, 30, 40].map(Num::from).to_vec());
        shift.launch([2, 1, 1], &[(&x).into(), by], &[])?;
        assert_eq!(x.to_vec::<i32>()?, [14, 28, 42, 56, 30, 44, 58, 72]);

        let by = Given::Nums(vec![Num::Int(1); 3]);
        let text = wrong(shift.launch([2, 1, 1], &[(&x).into(), by], &[]));
        assert_eq!(text, "kernel `shift`: `by` has 3 lanes, but `N` is 4");

        Ok(())
    });
}

#[test]
fn loops_and_reductions() {
    each(|device| {
        let sums = Program::new(
            "sums",
            vec![],
            vec![
                Param::ptr("x", DType::I32),
                Param::ptr("y", DType::I32),
                Param::ranged("n", DType::I32, 0, 100),
            ],
            |t, args| {
                let row = t.mul(t.group_id(0)?, 4)?;
                let at = t.add(row, t.range(4, 1)?)?;

                let [sum] =
                    t.for_loop(Loop::new(0, args.value("n")?), [0.into()], |_, [sum]| {
                        let v = t.load_with(args.ptr("x")?, at, None, Guard::INSIDE, None)?;

                        Ok([t.add(sum, t.reduce(v, Arith::Add, None, false)?)?.into()])
                    })?;

                t.store(args.ptr("y")?, t.group_id(0)?, sum)
            },
        )?;

        // The last row has gaps, where a guarded load gives zeros.
        let x = Tensor::new(device, &[1, 2, 3, 4, 5, 6], &[6])?;
        let y = Tensor::empty(device, &[2], DType::I32)?;
        let args = |n: i32| [(&x).into(), (&y).into(), n.into()];
        sums.launch([2, 1, 1], &args(3), &[])?;
        assert_eq!(y.to_vec::<i32>()?, [30, 33]);

        let text = wrong(sums.launch([2, 1, 1], &args(101), &[]));
        assert_eq!(text, "kernel `sums`: `n`: 101 is not from 0 to 100");
        let text = wrong(sums.launch([1, 1 << 30, 1], &args(1), &[]));
        assert!(
            text.contains("indices each have more than 2^31 - 1"),
            "{text}"
        );

        Ok(())
    });
}

#[test]
fn wrong_arguments_never_reach_the_device() {
    each(|device| {
        let scale = scale();
        let x = Tensor::empty(device, &[4, 4], DType::F32)?;
        let y = Tensor::empty(device, &[4], DType::F64)?;
        let n = Tensor::empty(device, &[4], DType::I32)?;
        let gaps = x.permute(&[1, 0])?;

        let launch = |x: &Tensor, y: &Tensor, a: Given, b: Given| {
            wrong(scale.launch([1, 1, 1], &[x.into(), y.into(), a, b], &[]))
        };

        let text = launch(&x, &y, 1.into(), 1.into());
        assert_eq!(text, "kernel `scale`: `y` has f64, but `T` is f32");
        let text = launch(&n, &n, 1.into(), 1.into());
        assert!(
            text.contains("`T` takes") && text.ends_with("not i32"),
            "{text}"
        );
        let text = launch(&x, &x, (&x).into(), 1.into());
        assert!(text.contains("`a`: "), "{text}");
        let text = wrong(scale.launch([1, 1, 1], &[(&x).into()], &[]));
        assert_eq!(text, "kernel `scale`: takes 4 arguments, not 1");
        assert_eq!(scale.spec().stats().variants, 0);

        // Only the kernel tells whether it writes one of them.
        let text = launch(&gaps, &x, 1.into(), 1.into());
        assert!(text.contains("take a copy"), "{text}");

        // An error of the body names the kernel, and leaves no variant.
        let bad = Program::new(
            "bad",
            vec![],
            vec![Param::ptr("x", DType::F32)],
            |t, args| t.store(args.ptr("y")?, 0, 0),
        )?;
        let text = wrong(bad.launch([1, 1, 1], &[(&x).into()], &[]));
        assert_eq!(text, "kernel `bad`: there is no array `y`");
        assert_eq!(bad.spec().stats().variants, 0);

        Ok(())
    });

    let none = Program::new(
        "none",
        vec![],
        vec![Param::ptr("x", Elem::var(1))],
        |_, _| Ok(()),
    );
    assert!(wrong(none).contains("type parameter 1, which does not exist"));
}
