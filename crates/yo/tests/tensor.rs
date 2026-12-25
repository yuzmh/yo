//! Tensors against plain loops: elements, views, laziness and writes.

use std::{env, fs, process};

use yo::{Arg, At, Axes, DType, Device, Fun, Level, Num, Tensor, open};
use yo_yl::{Access, Builder, Param, Scalar, Ty};

/// Returns the devices, each with and without the optimizer.
fn devices() -> Vec<Device> {
    (["ref", "cpu"].iter())
        .flat_map(|name| [Level::None, Level::Balanced].map(|level| open(name, level).unwrap()))
        .collect()
}

fn line(device: &Device, shape: &[usize]) -> Tensor {
    let len: usize = shape.iter().product();
    let data: Vec<f32> = (0..len).map(|k| k as f32).collect();

    Tensor::new(device, &data, shape).unwrap()
}

#[test]
fn expressions_become_one_result() {
    for device in devices() {
        for n in [1, 3, 1000, 1024, 5000] {
            let a = line(&device, &[n]);
            let b = Tensor::full(&device, &[n], 2.0, DType::F32).unwrap();

            let c = &a * &b + 1.0;
            assert!(c.is_pending());

            let want: Vec<f32> = (0..n).map(|k| k as f32 * 2.0 + 1.0).collect();
            assert_eq!(c.to_vec::<f32>().unwrap(), want);

            let sum = (&a * &b + 1.0).sum(..).unwrap();
            let total: f64 = want.iter().map(|&v| f64::from(v)).sum();
            assert_eq!(sum.item().unwrap(), Num::Real(f64::from(total as f32)));
        }
    }
}

#[test]
fn combinations_follow_the_axes() {
    for device in devices() {
        for shape in [[3, 5, 7], [2, 200, 3], [40, 1, 130], [1, 70, 70]] {
            let x = line(&device, &shape);

            for set in 1..8usize {
                let axes: Vec<isize> = (0..3).filter(|k| set >> k & 1 == 1).collect();
                let got = x.sum(axes.clone()).unwrap().to_vec::<f32>().unwrap();

                let kept: Vec<usize> = (0..3).filter(|k| set >> k & 1 == 0).collect();
                let len: usize = kept.iter().map(|&k| shape[k]).product();
                let mut want = vec![0.0; len];

                for i in 0..shape.iter().product::<usize>() {
                    let index = [
                        i / shape[1] / shape[2],
                        i / shape[2] % shape[1],
                        i % shape[2],
                    ];
                    let at = kept.iter().fold(0, |at, &k| at * shape[k] + index[k]);
                    want[at] += i as f32;
                }

                for (a, b) in got.iter().zip(&want) {
                    assert!(
                        (a - b).abs() <= b.abs() * 1e-5,
                        "{shape:?} {axes:?}: {a} {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn views_share_memory_and_pending_tensors_do_not() {
    for device in devices() {
        let x = line(&device, &[4, 6]);
        let before = &x + 1.0;

        let part = x
            .index(&[
                At::Range {
                    start: 3,
                    stop: isize::MIN,
                    step: -2,
                },
                At::One(-1),
            ])
            .unwrap();
        assert_eq!(part.to_vec::<f32>().unwrap(), [23.0, 11.0]);

        part.fill(-1.0).unwrap();
        assert_eq!(x.to_vec::<f32>().unwrap()[23], -1.0);
        assert_eq!(x.to_vec::<f32>().unwrap()[11], -1.0);

        // The sum was made before the write.
        assert_eq!(before.to_vec::<f32>().unwrap()[23], 24.0);
    }
}

#[test]
fn writes_that_overlap_their_source_use_a_copy() {
    for device in devices() {
        let x = line(&device, &[3000]);
        let [low, high] = [0, 1].map(|start| x.slice(0, start, 2999).unwrap());
        high.assign(&low).unwrap();

        let want: Vec<f32> = (0..3000).map(|k| (k as f32 - 1.0).max(0.0)).collect();
        assert_eq!(x.to_vec::<f32>().unwrap(), want);

        let step = &low * 2.0;
        high.apply(Fun::Add, &step).unwrap();
        assert_eq!(x.to_vec::<f32>().unwrap()[2999], 2998.0 + 2.0 * 2997.0);
        assert_eq!(step.to_vec::<f32>().unwrap()[2998], 2.0 * 2997.0);
    }
}

#[test]
fn launches_do_not_change_earlier_expressions() {
    let mut b = Builder::new("clear");
    let y = b.param(Param::ptr("y", Scalar::F32, Access::ReadWrite));
    let i = b.group_id(0);
    let v = b.real(Ty::F32, 9.0);
    b.store(y, i, v);
    let func = b.finish();

    for device in devices() {
        let x = line(&device, &[8]);
        let twice = &x * 2.0;
        let more = &twice + 1.0;

        let kernel = device.compile(&func).unwrap();
        let array = x.array().unwrap();
        kernel.launch([8, 1, 1], &[Arg::Array(&array)]).unwrap();

        assert_eq!(x.to_vec::<f32>().unwrap(), [9.0; 8]);
        assert_eq!(more.to_vec::<f32>().unwrap()[7], 15.0);
    }
}

#[test]
fn products_of_matrices() {
    for device in devices() {
        for (m, k, n) in [(2, 3, 4), (65, 7, 17), (5, 600, 33), (1, 9, 5), (9, 5, 1)] {
            let a = line(&device, &[m, k]).cast(DType::I32).unwrap();
            let b = line(&device, &[k, n]).cast(DType::I32).unwrap();
            let got = a.matmul(&b).unwrap().to_vec::<i32>().unwrap();

            for i in 0..m {
                for j in 0..n {
                    let each = |l: usize| ((i * k + l) * (l * n + j)) as i32;
                    let want = (0..k).map(each).fold(0, i32::wrapping_add);
                    assert_eq!(got[i * n + j], want, "{m} {k} {n}: {i} {j}");
                }
            }
        }
    }
}

#[test]
fn running_sums() {
    for device in devices() {
        for shape in [[3, 5000], [5000, 3], [200, 70], [1, 100_000]] {
            let x = line(&device, &shape).cast(DType::I32).unwrap();

            for axis in 0..2 {
                let got = x.cumsum(axis as isize).unwrap().to_vec::<i32>().unwrap();
                let mut want: Vec<i32> = (0..(shape[0] * shape[1]) as i32).collect();
                let step = [shape[1], 1][axis];

                for i in 0..want.len() {
                    let is_first = [i / shape[1], i % shape[1]][axis] == 0;
                    if !is_first {
                        want[i] = want[i].wrapping_add(want[i - step]);
                    }
                }
                assert!(got == want, "{shape:?} {axis} on {}", device.name());
            }
        }
    }
}

/// Returns the text of an error.
fn error<T>(result: yo::Result<T>) -> String {
    result.err().expect("this is wrong").0
}

#[test]
fn indices_follow_the_rules_of_numpy() {
    for device in devices() {
        let x = line(&device, &[4, 1, 6]);
        let read = |at: &[At]| {
            let part = x.index(at).unwrap();

            (part.shape().to_vec(), part.to_vec::<f32>().unwrap())
        };

        assert_eq!(
            read(&[At::One(1), At::Rest, At::from(-2..)]),
            (vec![1, 2], vec![10.0, 11.0])
        );
        assert_eq!(
            read(&[At::from(-1), At::New, At::from(..), At::from(..-4)]),
            (vec![1, 1, 2], vec![18.0, 19.0])
        );
        assert_eq!(read(&[At::from(7..9)]).0, [0, 1, 6]);

        let back = At::Range {
            start: isize::MAX,
            stop: isize::MIN,
            step: -5,
        };
        assert_eq!(read(&[At::One(0), At::One(0), back]).1, [5.0, 0.0]);

        let list = Tensor::new(&device, &[-1, 0], &[2]).unwrap();
        assert_eq!(
            read(&[At::from(1..3), At::One(0), At::from(&list)]),
            (vec![2, 2], vec![11.0, 6.0, 17.0, 12.0])
        );
    }

    let x = line(&open("ref", Level::Balanced).unwrap(), &[2, 3]);
    let wrong = |at: &[At]| error(x.index(at));
    assert!(wrong(&[At::All, At::All, At::One(0)]).contains("too many for 2 axes"));
    assert!(wrong(&[At::One(-3)]).contains("-3 is not within 2 elements"));
    assert!(wrong(&[At::Rest, At::Rest]).contains("one ... at most"));

    let none = At::Range {
        start: 0,
        stop: 1,
        step: 0,
    };
    assert!(wrong(&[none]).contains("the step is not zero"));
}

#[test]
fn tensors_are_cut_and_joined() {
    for device in devices() {
        let x = line(&device, &[4, 6]);

        for parts in [x.split(3, 1).unwrap(), x.split_at(&[2, -2], -1).unwrap()] {
            assert!(parts.iter().all(|part| part.shape() == [4, 2]));
            let whole = Tensor::concat(&parts, 1).unwrap();
            assert_eq!(whole.to_vec::<f32>().unwrap(), x.to_vec::<f32>().unwrap());
        }

        let both = Tensor::stack(&[x.clone(), &x + 1.0], -1).unwrap();
        assert_eq!(both.shape(), [4, 6, 2]);
        assert_eq!(both.to_vec::<f32>().unwrap()[..4], [0.0, 1.0, 1.0, 2.0]);

        let flat = x.transpose().unwrap().flatten().unwrap();
        assert_eq!(flat.to_vec::<f32>().unwrap()[..3], [0.0, 6.0, 12.0]);
    }

    let x = line(&open("ref", Level::Balanced).unwrap(), &[4, 6]);
    assert!(error(x.split(4, 1)).contains("6 elements have no 4 equal parts"));
    assert!(error(x.split(0, 0)).contains("4 elements have no 0 equal parts"));
    assert!(error(x.split_at(&[1], 2)).contains("no axis 2 among 2"));
}

#[test]
fn masks_choose_what_a_write_replaces() {
    for device in devices() {
        let x = line(&device, &[3, 2]);
        x.assign_where(&x.gt(3.0).unwrap(), -1.0).unwrap();
        assert_eq!(x.to_vec::<f32>().unwrap(), [0.0, 1.0, 2.0, 3.0, -1.0, -1.0]);

        let rows = Tensor::new(&device, &[true, false, false], &[3]).unwrap();
        x.assign_where(&rows, &x * 10.0 + 5.0).unwrap();
        assert_eq!(x.to_vec::<f32>().unwrap()[..3], [5.0, 15.0, 2.0]);

        let short = Tensor::new(&device, &[true, false], &[2]).unwrap();
        assert!(error(x.assign_where(&short, 0)).contains("a mask of shape [2]"));
    }
}

#[test]
fn positions_of_the_least_and_greatest() {
    for device in devices() {
        let data = [3, 9, 1, 9, 0, 5, 7, 0];
        let x = Tensor::new(&device, &data, &[2, 2, 2]).unwrap();
        let read = |t: yo::Result<Tensor>| t.unwrap().to_vec::<i32>().unwrap();

        assert_eq!(read(x.argmax(..)), [1]);
        assert_eq!(read(x.argmin(-1)), [0, 0, 0, 1]);
        assert_eq!(read(x.argmax([0, 2])), [1, 1]);
        assert_eq!(x.argmax(Axes::from(..).keep(true)).unwrap().shape(), [1; 3]);

        assert_eq!(read(x.cumsum(None))[7], 34);
        assert_eq!(read(x.cumprod(0))[..5], [3, 9, 1, 9, 0]);
        assert_eq!(x.std(.., 0).unwrap().dtype(), DType::F32);
    }
}

#[test]
fn lines_and_random_numbers() {
    for device in devices() {
        let read = |t: Tensor| t.to_vec::<f32>().unwrap();
        let down = Tensor::range(&device, 9, 2, -3).unwrap();
        assert_eq!(down.to_vec::<i32>().unwrap(), [9, 6, 3]);
        assert_eq!(
            read(Tensor::range(&device, 0, 1.0, 0.25).unwrap()),
            [0.0, 0.25, 0.5, 0.75]
        );
        assert_eq!(
            read(Tensor::linspace(&device, 1.0, 2.0, 3).unwrap()),
            [1.0, 1.5, 2.0]
        );

        let shape = [20_000];
        let normal = |seed: Option<u64>| {
            Tensor::normal(&device, &shape, [1.0, 2.0], seed, DType::F32).unwrap()
        };
        let x = normal(Some(3));
        let (mean, std) = (x.mean(..).unwrap(), x.std(.., 0).unwrap());
        assert!((mean.item().unwrap().real() - 1.0).abs() < 0.06);
        assert!((std.item().unwrap().real() - 2.0).abs() < 0.06);
        assert_eq!(read(x), read(normal(Some(3))));
        assert_ne!(read(normal(None)), read(normal(None)));

        let x = Tensor::uniform(&device, &shape, [2.0, 4.0], 1, DType::F32).unwrap();
        assert!(read(x).iter().all(|v| (2.0..=4.0).contains(v)));

        let x = Tensor::ints(&device, &shape, [1, 2], 1, DType::U1).unwrap();
        assert!(x.to_vec::<bool>().unwrap().into_iter().all(|v| v));

        let wrong = Tensor::uniform(&device, &shape, [0.0, 1.0], 1, DType::I32);
        assert!(error(wrong).contains("i32 holds no fractions"));
    }
}

#[test]
fn operators_take_numbers_on_both_sides() {
    for device in devices() {
        let x = Tensor::new(&device, &[1, 2, 5], &[3]).unwrap();
        let read = |t: Tensor| t.to_vec::<i32>().unwrap();

        assert_eq!(read(10 - &x), [9, 8, 5]);
        assert_eq!(read((&x << 2) | 1), [5, 9, 21]);
        assert_eq!(read(-&x & 6), [6, 6, 2]);
        assert_eq!(read(x.modulo(-3).unwrap()), [-2, -1, -1]);
        assert_eq!(
            x.ge(2).unwrap().to_vec::<bool>().unwrap(),
            [false, true, true]
        );
        assert_eq!((1.0 / &x).to_vec::<f32>().unwrap(), [1.0, 0.5, 0.2]);
    }
}

#[test]
fn results_have_memory_of_their_own() {
    for device in devices() {
        let x = line(&device, &[4]);
        let one = x.slice(0, 1, 1).unwrap();

        for same in [
            x.renew().unwrap(),
            x.pow(1).unwrap(),
            one.cumsum(0).unwrap(),
        ] {
            same.fill(9.0).unwrap();
            assert_eq!(x.to_vec::<f32>().unwrap(), [0.0, 1.0, 2.0, 3.0]);
        }
    }
}

#[test]
fn devices_do_not_mix() {
    let [a, b] = ["ref", "cpu"].map(|name| open(name, Level::Balanced).unwrap());
    let (x, y) = (line(&a, &[2, 2]), line(&b, &[2, 2]));

    // A kernel of the wrong device must not stay for later expressions.
    assert!(error(x.assign(&y * 3.0)).contains("`to`"));
    assert!(error(x.matmul(&(&y * 3.0))).contains("`to`"));
    assert_eq!((&x * 3.0).to_vec::<f32>().unwrap(), [0.0, 3.0, 6.0, 9.0]);

    let far = y.to(&a).unwrap();
    assert_eq!((far + &x).to_vec::<f32>().unwrap(), [0.0, 2.0, 4.0, 6.0]);
}

#[test]
fn elements_move_between_types_of_the_host() {
    let folder = env::temp_dir().join(format!("yo-tensor-{}", process::id()));
    fs::create_dir_all(&folder).unwrap();
    let path = folder.join("x.npy");

    for device in devices() {
        for dtype in DType::ALL.map(|(_, dtype)| dtype) {
            let x = Tensor::ints(&device, &[3, 11], [0, 2], 5, dtype).unwrap();
            let want = x.numbers().unwrap();

            let (name, same) = x.to_numpy().unwrap();
            let bytes = same.read().unwrap();
            assert_eq!(bytes.len(), 33 * name[2..].parse::<usize>().unwrap());

            x.save(&path).unwrap();
            let back = Tensor::load(&device, &path).unwrap();
            assert_eq!(back.shape(), x.shape());
            assert_eq!(back.cast(dtype).unwrap().numbers().unwrap(), want);

            // Elements with gaps take bytes, too.
            let wide = Tensor::zeros(&device, &[11, 3], dtype).unwrap();
            (wide.transpose().unwrap())
                .write(&x.read().unwrap())
                .unwrap();
            assert_eq!(wide.transpose().unwrap().numbers().unwrap(), want);
        }
    }

    fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn shapes_and_diagonals_have_no_limit() {
    for device in devices() {
        let empty = Tensor::empty(&device, &[1 << 40, 1 << 40, 0], DType::F32).unwrap();
        assert!(empty.is_empty());

        for shift in [1 << 32, isize::MAX, isize::MIN] {
            let eye = Tensor::eye(&device, 3, 3, shift, DType::F32).unwrap();
            assert_eq!(eye.numbers().unwrap(), [Num::Real(0.0); 9]);
        }
    }
}
