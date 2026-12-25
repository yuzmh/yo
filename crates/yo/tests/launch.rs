//! Arrays, compilation and launches on the reference device.

use std::sync::Arc;

use yo::{Arg, Array, Device, Level, access, open, overlaps};
use yo_yl::{Access, Builder, Flags, Func, Op, Param, ParamKind, Scalar, Space, Ty};

fn device() -> Device {
    open("ref", Level::Balanced).unwrap()
}

/// Returns `y[i] = x[i] + n`, for a tile of eight elements in each group.
fn shift(noalias: bool, align: u32) -> Func {
    let mut b = Builder::new("shift");
    let mut pointer = |name| {
        let mut p = Param::ptr(name, Scalar::I32, Access::ReadWrite);
        p.kind = ParamKind::Ptr {
            access: Access::ReadWrite,
            noalias,
            align,
        };

        b.param(p)
    };
    let (x, y) = (pointer("x"), pointer("y"));
    let n = b.param(Param::ranged("n", Scalar::I32, -5, 5));

    let t = b.tile(Scalar::I32, &[8]);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, 8);
    let base = b.elem(Op::Mul, &[i, size], Flags::NSW);
    let base = b.splat(base, t);
    let lane = b.iota(t);
    let at = b.elem(Op::Add, &[base, lane], Flags::NSW);

    let v = b.load(t, x, at);
    let n = b.splat(n, t);
    let v = b.binary(Op::Add, v, n);
    b.store(y, at, v);

    b.finish()
}

fn numbers(device: &Device, vals: &[i32]) -> Array {
    let out = device.array(Scalar::I32, vals.len()).unwrap();
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    out.write(&bytes).unwrap();

    out
}

fn contents(array: &Array) -> Vec<i32> {
    let mut out = vec![0; array.bytes()];
    array.read(&mut out).unwrap();

    (out.as_chunks().0.iter())
        .map(|&b| i32::from_le_bytes(b))
        .collect()
}

#[test]
fn launches_run_each_group() {
    let vals: Vec<i32> = (0..24).collect();

    for level in [Level::None, Level::Balanced] {
        let device = open("ref", level).unwrap();
        let x = numbers(&device, &vals);
        let y = numbers(&device, &[0; 24]);

        let kernel = device.compile(&shift(true, 4)).unwrap();
        let args = [Arg::Array(&x), Arg::Array(&y), Arg::Bits(3)];
        kernel.launch([2, 1, 1], &args).unwrap();

        let want: Vec<i32> = vals
            .iter()
            .map(|v| if *v < 16 { v + 3 } else { 0 })
            .collect();
        assert_eq!(contents(&y), want);

        kernel.launch([0, 1, 1], &args).unwrap();
        assert_eq!(contents(&y), want);
    }
}

#[test]
fn names_lead_to_one_device() {
    let device = device();

    assert!(device.is(&open("ref", Level::Balanced).unwrap()));
    assert!(!device.is(&open("ref", Level::None).unwrap()));
    assert!(open("tpu", Level::Balanced).is_err_and(|e| e.0.contains("`tpu`")));
}

/// These names are refused before anything looks for a card.
#[test]
fn wrong_names_are_refused() {
    for name in [
        "tpu",
        "rocm:",
        "rocm:x",
        "rocm:01",
        "rocm:-1",
        "rocm1",
        "rocm:4294967296",
    ] {
        let e = open(name, Level::Balanced).err().unwrap();
        assert!(e.0.starts_with("no device"), "{name}: {e}");
    }
}

#[test]
fn kernels_are_compiled_once() {
    let device = device();
    let kernel = device.compile(&shift(true, 4)).unwrap();

    assert!(Arc::ptr_eq(
        &kernel,
        &device.compile(&shift(true, 4)).unwrap()
    ));
    assert!(!Arc::ptr_eq(
        &kernel,
        &device.compile(&shift(false, 4)).unwrap()
    ));

    assert!(kernel.text().contains("kernel shift") && kernel.bytes() > 0);
    assert_eq!(kernel.source().params.len(), 3);
}

#[test]
fn wrong_arguments_are_refused() {
    let device = device();
    let kernel = device.compile(&shift(true, 32)).unwrap();
    let x = numbers(&device, &[1; 24]);
    let y = numbers(&device, &[2; 24]);

    let fails = |grid, args: &[Arg<'_>], text: &str| {
        let e = kernel.launch(grid, args).unwrap_err();
        assert!(e.0.contains(text), "{e}");
    };
    let (a, b, n) = (Arg::Array(&x), Arg::Array(&y), Arg::Bits(1));
    let one = [1, 1, 1];

    fails(one, &[a, b], "takes 3 arguments, not 2");
    fails(one, &[a, n, n], "`y` takes an array");
    fails(one, &[a, b, a], "`n` takes a number");
    fails([1 << 31, 1, 1], &[a, b, n], "too large");
    fails(
        one,
        &[a, b, Arg::Bits(6)],
        "`n` is 6, which is not in -5..=5",
    );
    fails(one, &[a, b, Arg::Bits(1 << 40)], "wider than i32");
    fails(one, &[a, a, n], "`x` and `y` overlap");

    let part = x.slice(1, 8).unwrap();
    fails(one, &[Arg::Array(&part), b, n], "not aligned to 32 bytes");

    let floats = device.array(Scalar::F32, 24).unwrap();
    fails(one, &[Arg::Array(&floats), b, n], "holds i32, not f32");

    let other = open("ref", Level::None).unwrap();
    let far = numbers(&other, &[0; 24]);
    fails(one, &[Arg::Array(&far), b, n], "on another device");

    assert_eq!(contents(&y), [2; 24]);
}

#[test]
fn accesses_out_of_bounds_end_the_launch() {
    let device = device();
    let kernel = device.compile(&shift(true, 4)).unwrap();
    let (x, y) = (numbers(&device, &[1; 12]), numbers(&device, &[2; 12]));

    let args = [Arg::Array(&x), Arg::Array(&y), Arg::Bits(0)];
    let e = kernel.launch([2, 1, 1], &args).unwrap_err();
    assert!(e.0.contains("out of bounds"), "{e}");

    // The memory is still there.
    assert_eq!(contents(&x), [1; 12]);
}

#[test]
fn arrays_share_memory_with_their_slices() {
    let device = device();
    let x = numbers(&device, &[1, 2, 3, 4, 5]);
    let part = x.slice(1, 3).unwrap();
    part.fill(7).unwrap();
    assert_eq!(contents(&x), [1, 7, 7, 7, 5]);

    let last = x.slice(4, 1).unwrap();
    let none = x.slice(2, 0).unwrap();
    assert!(x.overlaps(&part) && !part.overlaps(&last) && !part.overlaps(&none));
    assert_eq!(overlaps([&x, &part, &last].into_iter()), 0b011);

    drop(x);
    assert_eq!(contents(&part), [7, 7, 7]);
    assert!(part.slice(2, 2).is_err() && part.slice(usize::MAX, 2).is_err());
    assert!(part.write(&[0; 4]).is_err());
}

#[test]
fn narrow_elements_fill_whole_words() {
    let device = device();

    for bits in [1, 2, 4] {
        let x = device.array(Scalar::int(bits), 40).unwrap();
        x.fill(1).unwrap();

        let mut out = vec![0; x.bytes()];
        x.read(&mut out).unwrap();
        let ones: u32 = out.iter().map(|b| b.count_ones()).sum();
        assert_eq!((x.bytes(), ones), (40 * bits as usize / 8, 40));

        assert!(x.slice(32 / bits as usize, 1).is_ok() && x.slice(1, 1).is_err());
    }

    assert!(device.array(Scalar::I64, usize::MAX / 4).is_err());
}

#[test]
fn uses_of_parameters_are_found() {
    let mut b = Builder::new("uses");
    let [x, y, z] =
        ["x", "y", "z"].map(|name| b.param(Param::ptr(name, Scalar::I32, Access::ReadWrite)));
    b.param(Param::ptr("none", Scalar::I32, Access::ReadWrite));
    b.param(Param::scalar("n", Scalar::I32));

    let local = b.alloc(Space::Private, Scalar::I32, 1);
    let i = b.int(Ty::I32, 0);
    let v = b.load(Ty::I32, x, i);
    b.store(local, i, v);
    b.store(y, i, v);
    b.store(z, i, v);
    b.load(Ty::I32, z, i);

    let want = [Access::Read, Access::Write, Access::ReadWrite].map(Some);
    let got = access(&b.finish());
    assert_eq!(got[..3], want);
    assert_eq!(got[3..], [None, None]);
}

#[test]
fn threads_need_a_device_that_has_them() {
    let mut b = Builder::new("threads");
    b.func_mut().threads = 8;
    let e = device().compile(&b.finish()).err().unwrap();

    assert!(e.0.contains("at most 1 threads, not 8"), "{e}");
}
