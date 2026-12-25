//! Kernels for certain sizes: which ones get them, when, and that no result changes.

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use yo::{Args, Device, Given, Kernel, Level, Program, Result, Tensor, open};
use yo_lang::{Arith, DType, Elem, Generic, Guard, Loop, Param, Res, Trace};

#[allow(dead_code, reason = "other tests count what it did")]
mod card;

fn cpu() -> Device {
    open("cpu", Level::Balanced).unwrap()
}

type Body = fn(&Trace, &Args<'_>) -> Res<()>;

/// Returns a kernel with the arrays `x`, `y` and `w`, whose elements have one type.
fn program(name: &str, body: Body) -> Program {
    let params = ["x", "y", "w"].map(|name| Param::ptr(name, Elem::var(0)));

    Program::new(name, vec![Generic::of("T", &[])], params.into(), body).unwrap()
}

/// Reads around a ring.
fn ring(t: &Trace, args: &Args<'_>) -> Res<()> {
    let (x, y) = (args.ptr("x")?, args.ptr("y")?);
    let i = t.range(8, 0)?;
    let at = t.modulo(t.sub(i, 3)?, t.size(x)?)?;

    t.store(y, i, t.load(x, at)?)
}

/// Applies the filter `w`, whose elements are summed in order.
fn filter(t: &Trace, args: &Args<'_>) -> Res<()> {
    let [x, y, w] = ["x", "y", "w"].map(|name| args.ptr(name));
    let (x, y, w) = (x?, y?, w?);
    let i = t.range(8, 0)?;
    let zero = t.broadcast_to(t.cast(0, args.dtype("T")?)?, &[8])?;

    let [sum] = t.for_loop(Loop::new(0, t.size(w)?), [zero.into()], |k, [sum]| {
        let v = t.load_with(x, t.add(i, k)?, None, Guard::INSIDE, None)?;

        Ok([t.add(sum, t.mul(v, t.load(w, k)?)?)?.into()])
    })?;

    t.store(y, i, sum)
}

/// Sums tiles in a loop, where the order within a tile is open.
fn sums(t: &Trace, args: &Args<'_>) -> Res<()> {
    let [x, y, w] = ["x", "y", "w"].map(|name| args.ptr(name));
    let (x, y, w) = (x?, y?, w?);
    let i = t.range(8, 0)?;
    let zero = t.cast(0, args.dtype("T")?)?;

    let [sum] = t.for_loop(Loop::new(0, t.size(w)?), [zero.into()], |k, [sum]| {
        let v = t.mul(t.load(x, i)?, t.load(w, k)?)?;

        Ok([t.add(sum, t.reduce(v, Arith::Add, None, false)?)?.into()])
    })?;

    t.store(y, t.group_id(0)?, sum)
}

/// Exchanges rows and columns, and scales by an element that a remainder finds.
fn turn(t: &Trace, args: &Args<'_>) -> Res<()> {
    let [x, y, w] = ["x", "y", "w"].map(|name| args.ptr(name));
    let (x, y, w) = (x?, y?, w?);
    let (i, j) = (t.group_id(0)?, t.group_id(1)?);
    let from = t.add(t.mul(j, t.grid(0)?)?, i)?;
    let to = t.add(t.mul(i, t.grid(1)?)?, j)?;
    let by = t.load(w, t.modulo(from, t.size(w)?)?)?;

    t.store(y, to, t.mul(t.load(x, from)?, by)?)
}

/// Adds elements, and checks bounds.
fn plain(t: &Trace, args: &Args<'_>) -> Res<()> {
    let (x, y) = (args.ptr("x")?, args.ptr("y")?);
    let i = t.range(8, 0)?;
    let v = t.load_with(x, i, None, Guard::INSIDE, None)?;

    t.store_with(y, i, t.add(v, 1)?, Guard::INSIDE)
}

/// Returns numbers of a type, with the special ones of floats among them.
fn numbers(device: &Device, len: usize, dtype: DType) -> Result<Tensor> {
    let special = [
        0.0,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e-310,
        f64::MIN_POSITIVE,
        1e308,
        1e-45,
        3.0e38,
        6e-8,
        65504.0,
    ];

    let number = |k: usize| match k % 5 {
        3 if dtype.is_float() => special[k / 5 % special.len()],
        _ => (k * 37 % 101) as f64 / if dtype.is_float() { 7.0 } else { 1.0 },
    };
    let all: Vec<f64> = (0..len).map(number).collect();

    Tensor::new(device, &all, &[len])?.cast(dtype)
}

/// Returns the bits of all elements. NaNs count as one, since LLVM leaves their bits open.
fn bits(x: &Tensor) -> Result<Vec<u64>> {
    let wide = |v: f64| if v.is_nan() { u64::MAX } else { v.to_bits() };

    Ok(if x.dtype().is_float() {
        let all = x.cast(DType::F64)?.to_vec::<f64>()?;
        all.into_iter().map(wide).collect()
    } else {
        let all = x.cast(DType::I64)?.to_vec::<i64>()?;
        all.into_iter().map(|v| v as u64).collect()
    })
}

/// Launches a kernel for all sizes and the one for these, and compares what they write.
fn compare(program: &Program, grid: [u32; 3], lens: [usize; 3], dtype: DType) -> Result<()> {
    let device = cpu();
    let [x, w] = [lens[0], lens[2]].map(|len| numbers(&device, len, dtype));
    let y = Tensor::zeros(&device, &[lens[1]], dtype)?;
    let args = [(&x?).into(), (&y).into(), (&w?).into()];

    let launch = program.prepare(grid, &args, &[])?;
    launch.run()?;
    let want = bits(&y)?;

    let kernel = launch.compile()?;
    assert!(!Arc::ptr_eq(&kernel, &launch.variant().kernel), "{lens:?}");

    y.assign(&Tensor::zeros(&device, &[lens[1]], dtype)?)?;
    launch.run()?;
    let name = &program.spec().name;
    assert_eq!(bits(&y)?, want, "{name} {dtype} {grid:?} {lens:?}");

    Ok(())
}

const TYPES: [DType; 10] = [
    DType::U8,
    DType::I8,
    DType::I16,
    DType::U32,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
];

#[test]
fn results_are_the_same() {
    let [ring, filter, sums, turn] = [
        program("ring", ring),
        program("filter", filter),
        program("sums", sums),
        program("turn", turn),
    ];

    for dtype in TYPES {
        for len in [1, 2, 3, 7, 8, 16, 50, 64, 1000] {
            compare(&ring, [9, 1, 1], [len, 72, 1], dtype).unwrap();
        }

        for len in [1, 2, 3, 5, 8, 16] {
            compare(&filter, [9, 1, 1], [70, 72, len], dtype).unwrap();
            compare(&sums, [9, 1, 1], [72, 9, len], dtype).unwrap();
        }

        for (w, h) in [(1, 1), (1, 9), (8, 8), (13, 5), (64, 3), (16, 32)] {
            let len = w * h;
            let grid = [w as u32, h as u32, 1];
            compare(&turn, grid, [len, len, 6], dtype).unwrap();
        }
    }
}

/// Returns the names of the sizes of all kernels.
fn sized(program: &Program) -> Vec<Vec<(String, u64)>> {
    let all = program.spec().variants().into_iter();

    all.flat_map(|v| v.sized()).map(|fit| fit.sizes).collect()
}

/// Compiles the kernel for sizes, or returns nothing if they are not worth one.
fn compile(
    program: &Program,
    device: &Device,
    grid: [u32; 3],
    lens: [usize; 3],
) -> Option<Arc<Kernel>> {
    let arrays = lens.map(|len| Tensor::zeros(device, &[len], DType::F32).unwrap());
    let args: Vec<Given> = arrays.iter().map(Given::from).collect();

    let launch = program.prepare(grid, &args, &[]).unwrap();
    let kernel = launch.compile().unwrap();

    (!Arc::ptr_eq(&kernel, &launch.variant().kernel)).then_some(kernel)
}

#[test]
fn only_sizes_that_gain_are_constants() {
    let device = cpu();
    let size = |name: &str, n| (name.to_owned(), n);

    let ring = program("ring", ring);
    let kernel = compile(&ring, &device, [8, 1, 1], [50, 64, 7]).unwrap();
    assert_eq!(sized(&ring), [[size("x.size", 50)]]);
    // The parameters stay, but nothing uses the length.
    assert_eq!(kernel.source().params.len(), 4);
    assert!(kernel.func().to_string().contains("50"));

    // The grid and other lengths are no part of it.
    compile(&ring, &device, [4, 1, 1], [50, 32, 9]).unwrap();
    assert_eq!(ring.spec().stats().sized, 1);

    // A long loop gains nothing.
    let filter = program("filter", filter);
    compile(&filter, &device, [8, 1, 1], [64, 64, 5]).unwrap();
    assert!(compile(&filter, &device, [8, 1, 1], [64, 64, 17]).is_none());
    assert_eq!(sized(&filter), [[size("w.size", 5)]]);

    let turn = program("turn", turn);
    compile(&turn, &device, [8, 4, 1], [32, 32, 3]).unwrap();
    // The product with the extent of the rows is the same for a whole row.
    assert_eq!(sized(&turn), [[size("w.size", 3), size("grid(1)", 4)]]);

    let plain = program("plain", plain);
    assert!(compile(&plain, &device, [8, 1, 1], [64, 64, 1]).is_none());
}

#[test]
fn some_devices_and_kernels_have_none() {
    let lens = [50, 64, 1];

    for (name, level) in [("ref", Level::Balanced), ("cpu", Level::None)] {
        let device = open(name, level).unwrap();
        assert!(compile(&program("ring", ring), &device, [8, 1, 1], lens).is_none());
    }

    let ring = program("ring", ring).sized(false);
    assert!(compile(&ring, &cpu(), [8, 1, 1], lens).is_none());
}

/// Launches a kernel for some time, and returns the greatest number of kernels for sizes.
fn repeat(program: &Program, time: Duration, len: impl Fn(usize) -> usize) -> usize {
    let device = cpu();
    let x = Tensor::zeros(&device, &[4096], DType::F32).unwrap();
    let y = Tensor::zeros(&device, &[4096], DType::F32).unwrap();
    let start = Instant::now();
    let mut most = 0;

    for k in 0.. {
        let part = x.slice(0, 0, len(k)).unwrap();
        let args = [(&part).into(), (&y).into(), (&x).into()];
        program.launch([512, 1, 1], &args, &[]).unwrap();

        // Slow computers may drop the kernel after few launches, so each one looks.
        most = most.max(program.spec().stats().sized);

        if start.elapsed() > time || most > 0 && k > 1000 {
            break;
        }
    }

    most
}

#[test]
fn sizes_that_come_back_get_a_kernel() {
    let ring = program("ring", ring);
    assert_eq!(repeat(&ring, Duration::from_secs(20), |_| 1000), 1);

    // The launches did not wait for it.
    let stats = ring.spec().stats();
    assert_eq!((stats.misses, stats.variants), (1, 1));

    ring.spec().clear();
    assert_eq!(ring.spec().stats().sized, 0);
}

/// A card runs kernels later, so the time between launches counts, and no kernel is on trial.
#[test]
fn cards_have_them_too() {
    let device = Device::new("card", Level::Balanced, Arc::new(card::Card::new()));
    let ring = program("ring", ring);
    let all: Vec<i32> = (0..50).collect();
    let x = Tensor::new(&device, &all, &[50]).unwrap();
    let y = Tensor::zeros(&device, &[64], DType::I32).unwrap();
    let args = [(&x).into(), (&y).into(), (&x).into()];
    let start = Instant::now();

    while ring.spec().stats().sized == 0 && start.elapsed() < Duration::from_secs(20) {
        ring.launch([8, 1, 1], &args, &[]).unwrap();
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(sized(&ring), [[("x.size".into(), 50)]]);

    y.assign(Tensor::zeros(&device, &[64], DType::I32).unwrap())
        .unwrap();
    ring.launch([8, 1, 1], &args, &[]).unwrap();
    let want: Vec<i32> = (0..64).map(|i| (i - 3i32).rem_euclid(50)).collect();
    assert_eq!(y.to_vec::<i32>().unwrap(), want);
}

#[test]
fn sizes_that_change_get_none() {
    let ring = program("ring", ring);
    let half = Duration::from_millis(500);

    assert_eq!(repeat(&ring, half, |k| 1 + k % 4000), 0);
}

#[test]
fn few_kernels_exist_at_once() {
    let ring = program("ring", ring);

    for len in 1..=20 {
        compile(&ring, &cpu(), [8, 1, 1], [len, 64, 1]).unwrap();
        assert_eq!(ring.spec().stats().sized, len.min(8));
    }
}

#[test]
fn checks_of_launches_stay() {
    let device = cpu();
    let ring = program("ring", ring);
    let x = Tensor::zeros(&device, &[64], DType::F32).unwrap();
    let args = [(&x).into(), (&x).into(), (&x).into()];

    let launch = ring.prepare([8, 1, 1], &args, &[]).unwrap();
    launch.compile().unwrap();
    launch.run().unwrap();

    let e = ring.launch([1 << 30, 1, 1], &args, &[]).unwrap_err();
    assert!(e.0.contains("more than 2^31 - 1"), "{e}");
}

#[test]
fn threads_launch_while_kernels_change() {
    let ring = program("ring", ring);

    thread::scope(|s| {
        for k in 0..3 {
            let ring = &ring;

            s.spawn(move || {
                let device = cpu();
                let len = 500 + k;
                let all: Vec<i32> = (0..len).collect();
                let x = Tensor::new(&device, &all, &[len as usize]).unwrap();
                let y = Tensor::zeros(&device, &[4096], DType::I32).unwrap();
                let args = [(&x).into(), (&y).into(), (&x).into()];
                let start = Instant::now();

                while start.elapsed() < Duration::from_millis(200) {
                    ring.launch([512, 1, 1], &args, &[]).unwrap();
                }

                let want: Vec<i32> = (0..4096).map(|i| (i - 3i32).rem_euclid(len)).collect();
                assert_eq!(y.to_vec::<i32>().unwrap(), want);
            });
        }
    });
}
