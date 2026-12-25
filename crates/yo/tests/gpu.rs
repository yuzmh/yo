//! Tensors on a graphics card, against those of the CPU.
//!
//! All numbers are small integers, whatever their type is, so that no order of additions
//! rounds. The card checks each access, and that threads and groups wait for one another.

use std::{env, fs, process, sync::Arc};

use card::Card;
use yo::{At, DType, Device, Level, Num, Result, Tensor, max, open};

mod card;

const DTYPES: [DType; 9] = [
    DType::F32,
    DType::I32,
    DType::U8,
    DType::F16,
    DType::U1,
    DType::I64,
    DType::U4,
    DType::F64,
    DType::U2,
];

fn cards() -> [Device; 2] {
    [Level::None, Level::Balanced].map(|level| Device::new("card", level, Arc::new(Card::new())))
}

/// Numbers that look random, and are the same in each run.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);

        (self.0 >> 33) as usize % n
    }

    /// Returns an extent. Those around the sides of tiles are frequent.
    fn extent(&mut self, most: usize) -> usize {
        let near = [
            1, 2, 3, 16, 17, 32, 33, 64, 128, 129, 256, 300, 512, 1000, 1025, 5000,
        ];

        loop {
            let n = near[self.below(near.len())];
            if n <= most {
                return n;
            }
        }
    }

    fn shape(&mut self, rank: usize) -> Vec<usize> {
        let most = [100_000, 100_000, 300, 40][rank];

        (0..rank).map(|_| self.extent(most)).collect()
    }
}

/// Returns numbers from 0 to 3, or fewer if the type has not as many.
fn numbers(device: &Device, shape: &[usize], seed: u64, dtype: DType) -> Result<Tensor> {
    let end = 1 << dtype.bits().min(2);

    Tensor::ints(device, shape, [0, end], seed, dtype)
}

/// Compares a result on both devices.
fn check(what: &str, f: impl Fn(&Device) -> Result<Tensor>) {
    let cpu = open("cpu", Level::Balanced).unwrap();
    let want = f(&cpu).unwrap();
    let numbers = want.numbers().unwrap();

    for card in cards() {
        let got = f(&card).unwrap();
        assert_eq!(got.shape(), want.shape(), "{what}");
        assert!(got.numbers().unwrap() == numbers, "{what}");
    }
}

#[test]
fn maps_of_any_order() {
    let mut random = Random(1);

    for k in 0..27 {
        let dtype = DTYPES[k % DTYPES.len()];
        let rank = 1 + random.below(3);
        let shape = random.shape(rank);
        let axis = random.below(rank);
        let what = format!("{shape:?} of {dtype}, axis {axis}");

        check(&format!("map, {what}"), |d| {
            let x = numbers(d, &shape, 1, dtype)?;
            let y = numbers(d, &shape, 2, dtype)?;

            max(&x.mul(&y)?, &x)
        });

        check(&format!("transposed, {what}"), |d| {
            numbers(d, &shape, 1, dtype)?.transpose()?.renew()
        });

        check(&format!("broadcast, {what}"), |d| {
            let mut few = shape.clone();
            few[axis] = 1;

            numbers(d, &shape, 1, dtype)?.mul(&numbers(d, &few, 2, dtype)?)
        });

        check(&format!("compared, {what}"), |d| {
            numbers(d, &shape, 1, dtype)?.lt(&numbers(d, &shape, 2, dtype)?)
        });
    }
}

#[test]
fn combinations_of_any_axes() {
    let mut random = Random(2);

    for k in 0..27 {
        let dtype = DTYPES[k % DTYPES.len()];
        let rank = 1 + random.below(3);
        let shape = random.shape(rank);
        let set = 1 + random.below((1 << rank) - 1);
        let axes: Vec<isize> = (0..rank as isize).filter(|a| set >> a & 1 == 1).collect();
        let what = format!("{shape:?} of {dtype}, axes {axes:?}");

        check(&format!("sum, {what}"), |d| {
            numbers(d, &shape, 1, dtype)?.sum(axes.clone())
        });
        check(&format!("max, {what}"), |d| {
            numbers(d, &shape, 1, dtype)?.max(axes.clone())
        });
        check(&format!("argmax, {what}"), |d| {
            numbers(d, &shape, 1, dtype)?.argmax(axes[0])
        });
        check(&format!("transposed sum, {what}"), |d| {
            numbers(d, &shape, 1, dtype)?.transpose()?.sum(axes.clone())
        });
        check(&format!("running sum, {what}"), |d| {
            numbers(d, &shape, 1, dtype)?.cumsum(axes[0])
        });
    }
}

#[test]
fn costly_elements_have_short_kernels() {
    let card = Arc::new(Card::new());
    let device = Device::new("card", Level::Balanced, card.clone());

    for n in [9, 1000, 1 << 18] {
        let noise = |seed| Tensor::uniform(&device, &[n], [0.0, 1.0], seed, DType::F32).unwrap();
        let differ = noise(1).ne(noise(2)).unwrap();

        assert_eq!(differ.any(..).unwrap().item().unwrap(), Num::Bool(true));
        noise(3).exp().unwrap().eval().unwrap();
    }

    assert!(card.longest() < 500, "{} instructions", card.longest());
}

#[test]
fn large_combinations_in_stages() {
    for n in [100_000, 1 << 18] {
        check(&format!("sum of {n}"), |d| {
            numbers(d, &[n], 1, DType::F32)?.sum(..)
        });
        check(&format!("running sum of {n}"), |d| {
            numbers(d, &[n], 1, DType::F32)?.cumsum(0)
        });
        check(&format!("three columns of {n}"), |d| {
            numbers(d, &[n / 3, 3], 1, DType::F32)?.sum(0)
        });
    }
}

#[test]
fn products_of_matrices() {
    let mut random = Random(3);
    let dtypes = DTYPES.map(|t| if t.bits() < 8 { DType::I16 } else { t });

    for k in 0..27 {
        let dtype = dtypes[k % dtypes.len()];
        let [batch, m, inner, n] = [3, 130, 130, 130].map(|most| random.extent(most));
        let what = format!("{batch} x {m} x {inner} x {n} of {dtype}");

        check(&what, |d| {
            let a = numbers(d, &[batch, m, inner], 1, dtype)?;
            a.matmul(&numbers(d, &[inner, n], 2, dtype)?)
        });

        check(&format!("transposed, {what}"), |d| {
            let a = numbers(d, &[inner, m, batch], 1, dtype)?.transpose()?;
            a.matmul(&numbers(d, &[batch, n, inner], 2, dtype)?.permute(&[0, 2, 1])?)
        });
    }
}

#[test]
fn views_and_writes() {
    for dtype in DTYPES {
        check(&format!("every third column of {dtype}"), |d| {
            let x = numbers(d, &[70, 100], 1, dtype)?;
            let some = [
                At::Range {
                    start: 3,
                    stop: isize::MAX,
                    step: 2,
                },
                At::Range {
                    start: -2,
                    stop: 1,
                    step: -3,
                },
            ];
            x.index(&some)?.assign(1)?;
            x.index(&some)?
                .copy()?
                .assign(&numbers(d, &[1], 2, dtype)?)?;

            Ok(x)
        });

        check(&format!("taken rows of {dtype}"), |d| {
            let at = Tensor::ints(d, &[200], [0, 70], 3, DType::I32)?;
            numbers(d, &[70, 33], 1, dtype)?.take(&at, 0)
        });

        check(&format!("filled {dtype}"), |d| {
            let x = Tensor::ones(d, &[100_000], dtype)?;
            x.slice(0, 77, 1000)?.fill(0)?;

            Ok(x)
        });
    }
}

#[test]
fn elements_move_between_devices() {
    let path = env::temp_dir().join(format!("yo-card-{}.npy", process::id()));
    let cpu = open("cpu", Level::Balanced).unwrap();

    for dtype in DTYPES {
        for card in cards() {
            let want = numbers(&cpu, &[50, 77], 1, dtype).unwrap();
            let numbers = want.numbers().unwrap();

            let there = want.to(&card).unwrap();
            let back = there.transpose().unwrap().to(&cpu).unwrap();
            let back = back.transpose().unwrap();
            assert!(back.numbers().unwrap() == numbers, "{dtype}");

            if dtype.bits() >= 8 || dtype == DType::U1 {
                there.save(&path).unwrap();
                let read = Tensor::load(&card, &path).unwrap();
                assert!(read.numbers().unwrap() == numbers, "{dtype}");
            }
        }
    }

    fs::remove_file(path).unwrap();
}
