//! Functions of integers and lanes, against plain Rust.

use yo_yl::{Access, Arg, Builder, Flags, Func, Machine, Op, Param, Scalar, Ty, Val, verify, word};

/// Returns numbers that look random, after some at the limits.
fn numbers(count: usize, seed: u64) -> Vec<u64> {
    let mut x = seed;
    let edges = [0, 1, 2, 0x7F, 0x80, 0xFF, u64::MAX, u64::MAX >> 1, 1 << 63];

    let rest = std::iter::repeat_with(|| {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let y = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let y = (y ^ y >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);

        y ^ y >> 31
    });

    edges.into_iter().chain(rest).take(count).collect()
}

/// Runs a kernel that gives several values for operands of one type, one lane after
/// another, and returns the lanes of each.
fn run(
    elem: Scalar,
    args: &[Vec<u64>],
    body: impl Fn(&mut Builder, &[Val]) -> Vec<Val>,
) -> Vec<Vec<u64>> {
    let lanes = args[0].len() as u32;
    let (f, count) = kernel(elem, lanes, args.len(), body);
    verify(&f).unwrap_or_else(|e| panic!("{e}\n{f}"));

    let bytes: Vec<u8> = args.concat().iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = vec![0; count * lanes as usize * 8];

    let mut m = Machine::new(vec![bytes, out]);
    m.run(&f, [1, 1, 1], &[Arg::Mem(0, 0), Arg::Mem(1, 0)])
        .unwrap_or_else(|e| panic!("{e}\n{f}"));

    let words = m.mem[1]
        .as_chunks()
        .0
        .iter()
        .map(|&b| u64::from_le_bytes(b));
    let words: Vec<u64> = words.collect();

    words.chunks(lanes as usize).map(<[u64]>::to_vec).collect()
}

fn kernel(
    elem: Scalar,
    lanes: u32,
    count: usize,
    body: impl Fn(&mut Builder, &[Val]) -> Vec<Val>,
) -> (Func, usize) {
    let mut b = Builder::new("words");
    let x = b.param(Param::ptr("x", Scalar::I64, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I64, Access::Write));

    let args: Vec<Val> = (0..count as i64)
        .map(|k| {
            let at = b.int(Ty::I32, k * i64::from(lanes));
            let v = b.load(Ty::vector(Scalar::I64, lanes), x, at);
            let v = b.resize(v, false, Scalar::int(elem.bits()));

            b.cast(Op::Bitcast, v, elem)
        })
        .collect();

    let out = body(&mut b, &args);

    for (&v, k) in out.iter().zip(0..) {
        let at = b.int(Ty::I32, k * i64::from(lanes));
        let bits = Scalar::int(b.ty(v).elem().bits());
        let v = b.cast(Op::Bitcast, v, bits);
        let v = b.resize(v, false, Scalar::I64);
        b.store(y, at, v);
    }

    (b.finish(), out.len())
}

fn signed(bits: u32, v: u64) -> i128 {
    i128::from((v << (64 - bits)).cast_signed() >> (64 - bits))
}

/// Compares a function of two integers with one on wide numbers, for several widths.
fn check(
    signs: bool,
    body: impl Fn(&mut Builder, &[Val]) -> Vec<Val>,
    want: impl Fn(u32, i128, i128) -> Vec<i128>,
) {
    for bits in [8, 16, 32, 64] {
        let elem = Scalar::int(bits);
        let args = [1, 2].map(|seed| {
            let mut out = numbers(60, seed);
            out.rotate_left(seed as usize * 3);
            out.iter().map(|v| v & elem.mask()).collect::<Vec<_>>()
        });
        let out = run(elem, &args, &body);

        for k in 0..args[0].len() {
            let [x, y] = [0, 1].map(|j| {
                if signs {
                    signed(bits, args[j][k])
                } else {
                    i128::from(args[j][k])
                }
            });
            let got: Vec<u64> = out.iter().map(|lanes| lanes[k]).collect();
            let want: Vec<u64> = (want(bits, x, y).iter())
                .map(|&v| v as u64 & elem.mask())
                .collect();

            assert_eq!(got, want, "{x:x} and {y:x} of {bits} bits");
        }
    }
}

#[test]
fn averages_and_distances() {
    for signs in [false, true] {
        for up in [false, true] {
            check(
                signs,
                |b, v| vec![word::average(b, v[0], v[1], signs, up)],
                |_, x, y| vec![x + y + i128::from(up) >> 1],
            );
        }

        check(
            signs,
            |b, v| vec![word::distance(b, v[0], v[1], signs)],
            |_, x, y| vec![(x - y).abs()],
        );
        check(
            signs,
            |b, v| {
                [0, 1, 5]
                    .map(|by| word::round_shift(b, v[0], by, signs))
                    .to_vec()
            },
            |_, x, _| vec![x, x + 1 >> 1, x + 16 >> 5],
        );
    }
}

#[test]
fn longer_numbers() {
    for signs in [false, true] {
        check(
            signs,
            |b, v| word::wide_mul(b, v[0], v[1], signs).to_vec(),
            |bits, x, y| {
                // The product of 64 bits without sign needs all 128.
                let all = x.wrapping_mul(y);
                vec![all, (all.cast_unsigned() >> bits).cast_signed()]
            },
        );
    }

    for more in [0, 1] {
        check(
            false,
            |b, v| {
                let c = b.int(b.ty(v[0]).with(Scalar::BOOL), more);
                let [sum, over] = word::add_carry(b, v[0], v[1], c);
                let [rest, under] = word::sub_borrow(b, v[0], v[1], c);
                vec![sum, over, rest, under]
            },
            |bits, x, y| {
                let c = i128::from(more);
                let over = i128::from(x + y + c >> bits != 0);
                let under = i128::from(x - y - c < 0);
                vec![x + y + c, over, x - y - c, under]
            },
        );
    }
}

#[test]
fn bytes_and_halves() {
    check(
        false,
        |b, v| vec![word::bswap(b, v[0])],
        |bits, x, _| vec![((x as u64).swap_bytes() >> (64 - bits)).into()],
    );

    let args = [numbers(100, 5), numbers(100, 6)];
    let out = run(Scalar::I32, &args, |b, v| {
        let zero = b.int(b.ty(v[0]), 0);
        vec![b.elem(Op::SDot2, &[v[0], v[1], zero], Flags::NONE)]
    });

    for (k, &got) in out[0].iter().enumerate() {
        let [x, y] = [args[0][k], args[1][k]];
        let product = |by: u32| i32::from((x >> by) as i16) * i32::from((y >> by) as i16);
        let want = product(0).wrapping_add(product(16));

        assert_eq!(got as u32, want.cast_unsigned());
    }
}

/// The vectors that the authors of Philox publish.
#[test]
fn philox_agrees_with_its_authors() {
    let cases = [
        ([0; 6], [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8]),
        (
            [0xFFFF_FFFF; 6],
            [0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD],
        ),
        (
            [
                0x243F_6A88,
                0x85A3_08D3,
                0x1319_8A2E,
                0x0370_7344,
                0xA409_3822,
                0x299F_31D0,
            ],
            [0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1],
        ),
    ];

    for (args, want) in cases {
        let args = args.map(|v| vec![v]);
        let out = run(Scalar::I32, &args, |b, v| {
            word::philox(b, [v[0], v[1], v[2], v[3]], [v[4], v[5]]).to_vec()
        });

        assert_eq!(out.concat(), want);
    }
}

#[test]
fn hashes_mix() {
    // SplitMix64 starts with this number for the seed 0.
    let out = run(Scalar::I64, &[vec![0, 1]], |b, v| vec![word::mix(b, v[0])]);
    assert_eq!(out[0][0], 0xE220_A839_7B1D_CDAF);

    // One changed bit changes half of the bits, on average.
    for elem in [Scalar::I32, Scalar::I64] {
        let bits = elem.bits();
        let base = numbers(64, 9);
        let near: Vec<u64> = (base.iter().zip(0..))
            .map(|(v, k)| v ^ 1 << (k % bits))
            .collect();
        let out = run(elem, &[base, near], |b, v| {
            v.iter().map(|&v| word::mix(b, v)).collect()
        });

        let differ: u32 = (out[0].iter().zip(&out[1]))
            .map(|(a, b)| (a ^ b).count_ones())
            .sum();
        let part = f64::from(differ) / f64::from(64 * bits);
        assert!((0.46..0.54).contains(&part), "{elem}: {part}");
    }
}

#[test]
fn random_numbers_have_their_distribution() {
    let args = [numbers(4096, 3), numbers(4096, 4)];

    // As many as a vector has lanes, again and again.
    let run = |elem: Scalar, body: &dyn Fn(&mut Builder, &[Val]) -> Vec<Val>| {
        let mut out = vec![Vec::new(); 2];

        for k in (0..4096).step_by(64) {
            let part = args.each_ref().map(|a| a[k..k + 64].to_vec());

            for (all, more) in out.iter_mut().zip(run(elem, &part, body)) {
                all.extend(more);
            }
        }

        out
    };

    for (elem, digits) in [(Scalar::I32, 24), (Scalar::I64, 53)] {
        let out = run(elem, &|b, v| vec![word::uniform(b, v[0])]);

        for (&got, &x) in out[0].iter().zip(&args[0]) {
            let got = if elem == Scalar::I32 {
                f64::from(f32::from_bits(got as u32))
            } else {
                f64::from_bits(got)
            };
            let top = (x & elem.mask()) >> (elem.bits() - digits);

            assert_eq!(got, top as f64 / 2f64.powi(digits as i32));
        }
    }

    let out = run(Scalar::I32, &|b, v| word::normal(b, [v[0], v[1]]).to_vec());

    for lanes in &out {
        let vals: Vec<f64> = lanes
            .iter()
            .map(|&v| f32::from_bits(v as u32).into())
            .collect();
        let mean = vals.iter().sum::<f64>() / 4096.0;
        let square = vals.iter().map(|v| v * v).sum::<f64>() / 4096.0;

        assert!(mean.abs() < 0.06, "{mean}");
        assert!((square - 1.0).abs() < 0.1, "{square}");
    }
}

#[test]
fn networks_sort() {
    for n in 1..=17 {
        // By the principle of zeros and ones, few bits test most orders at once.
        let args: Vec<Vec<u64>> = (0..n).map(|k| numbers(64, k + 40)).collect();
        let out = run(Scalar::I8, &args, |b, v| {
            let mut out = v.to_vec();
            word::sort(b, &mut out, Op::Ult);
            out
        });

        for lane in 0..64 {
            let mut want: Vec<u64> = args.iter().map(|a| a[lane] & 0xFF).collect();
            want.sort_unstable();
            let got: Vec<u64> = out.iter().map(|a| a[lane]).collect();

            assert_eq!(got, want);
        }
    }
}

#[test]
fn lanes_move() {
    for n in [2, 3, 8, 13] {
        let args = [numbers(n, 7), numbers(n, 8)];
        let out = run(Scalar::I16, &args, |b, v| {
            let zero = b.bits(b.ty(v[1]), 0);
            let mask = b.binary(Op::Slt, v[1], zero);
            let front = b.compress(v[0], mask);

            let turned: Vec<u32> = (0..n as u32).map(|k| 2 * n as u32 - 1 - k).collect();
            let turned = word::shuffle(b, v[0], v[1], &turned);

            vec![front, word::expand(b, front, mask), turned]
        });

        let word = |k: usize| args[0][k] & 0xFFFF;
        let chosen: Vec<bool> = args[1].iter().map(|v| v >> 15 & 1 == 1).collect();
        let mut front: Vec<u64> = (0..n).filter(|&k| chosen[k]).map(word).collect();
        front.resize(n, 0);
        let back: Vec<u64> = (0..n)
            .map(|k| if chosen[k] { word(k) } else { 0 })
            .collect();
        let turned: Vec<u64> = args[1].iter().rev().map(|v| v & 0xFFFF).collect();

        assert_eq!(out, [front, back, turned]);
    }
}
