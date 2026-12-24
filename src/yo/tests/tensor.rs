//! Tensors against plain loops: elements, views, laziness and writes.

use std::env;

use yo::{Arg, At, DType, Device, Fun, Level, Num, Tensor, open};
use yo_yl::{Access, Builder, Param, Scalar, Ty};

/// Returns the devices, each with and without the optimizer. A wrong shader can end the
/// desktop, so Vulkan takes part only with a driver in software.
fn devices() -> Vec<Device> {
    let mut names = vec!["ref", "cpu"];
    let driver = env::var("VK_DRIVER_FILES").unwrap_or_default();
    if driver.contains("lvp_icd") {
        names.push("vulkan:0");
    }

    (names.iter())
        .flat_map(|name| [Level::None, Level::Full].map(|level| open(name, level).unwrap()))
        .collect()
}

fn line(device: &Device, shape: &[usize]) -> Tensor {
    let len: usize = shape.iter().product();
    let data: Vec<f32> = (0..len).map(|k| k as f32).collect();

    Tensor::new_from(device, &data, shape).unwrap()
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

            let sum = (&a * &b + 1.0).sum(None, false).unwrap();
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
                let got = x.sum(Some(&axes), false).unwrap().to_vec::<f32>().unwrap();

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
                    count: 2,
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
            let other = Tensor::einsum("ab,bc->ca", &[a.clone(), b.clone()]).unwrap();
            let other = other.permute(&[1, 0]).unwrap().to_vec::<i32>().unwrap();

            for i in 0..m {
                for j in 0..n {
                    let each = |l: usize| ((i * k + l) * (l * n + j)) as i32;
                    let want = (0..k).map(each).fold(0, i32::wrapping_add);
                    assert_eq!(got[i * n + j], want, "{m} {k} {n}: {i} {j}");
                    assert_eq!(other[i * n + j], want);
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
