//! Facts against every execution of small integers.

use yo_ana::{Fact, Facts, live, strides, trips, uses};
use yo_yl::{
    Access, Arg, Blk, Builder, Class, Flags, Inst, Machine, Op, Param, Scalar, Ty, Val, eval,
};

/// Facts of many shapes: masks, ranges and constants.
fn samples(elem: Scalar) -> Vec<Fact> {
    let n = elem.mask() + 1;
    let mut out = vec![Fact::any(elem)];

    for a in 0..n {
        out.push(Fact::exact(elem, a));

        for b in (a..n).step_by(3) {
            out.push(Fact::range(elem, a, b));
        }

        for one in (0..n).filter(|one| one & a == 0).step_by(2) {
            out.push(Fact::bits(elem, a, one));
        }
    }

    out.push(Fact::srange(elem, -2, 1));
    out.push(Fact::srange(elem, -4, -1));
    out.retain(|f| !f.is_empty());

    out
}

#[test]
fn transfer_is_sound_for_every_small_integer() {
    let t = Scalar::int(4);
    let facts = samples(t);

    let admitted = |f: &Fact| (0..16).filter(|&v| f.admits(v)).collect();
    let values: Vec<Vec<u64>> = facts.iter().map(admitted).collect();

    for &op in Op::ALL {
        if !op.has(Class::ELEM | Class::INT) || op.arity() > 2 {
            continue;
        }

        let to = match op {
            Op::Zext | Op::Sext => Scalar::int(6),
            Op::Trunc => Scalar::int(2),
            Op::SToF | Op::UToF => Scalar::F32,
            _ if op.has(Class::CMP) => Scalar::BOOL,
            _ => t,
        };
        let rest: &[Fact] = if op.arity() == 1 { &facts[..1] } else { &facts };

        for (fa, va) in facts.iter().zip(&values) {
            for (fb, vb) in rest.iter().zip(&values) {
                let args = &[*fa, *fb][..op.arity()];
                let out = Fact::transfer(op, Flags::NONE, to, args);

                for &a in va {
                    for &b in vb {
                        let Some(v) = eval(op, t, to, &[a, b][..op.arity()]) else {
                            continue;
                        };

                        assert!(
                            out.admits(v),
                            "{op:?} {a} {b} = {v}\n{fa:?}\n{fb:?}\n{out:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn flags_narrow_ranges_soundly() {
    let t = Scalar::int(4);
    let facts = samples(t);
    let signed = |v: u64| (v as i64) << 60 >> 60;

    for op in [Op::Add, Op::Sub, Op::Mul, Op::Shl] {
        let wide = |a: i64, b: i64| match op {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Mul => a * b,
            _ => a << b,
        };

        for fa in &facts {
            for fb in &facts {
                let nsw = Fact::transfer(op, Flags::NSW, t, &[*fa, *fb]);
                let nuw = Fact::transfer(op, Flags::NUW, t, &[*fa, *fb]);

                for a in (0..16).filter(|&v| fa.admits(v)) {
                    for b in (0..16).filter(|&v| fb.admits(v)) {
                        // A distance has no sign, and is less than the width.
                        if op == Op::Shl && b >= 4 {
                            continue;
                        }

                        let v = wide(signed(a), signed(b));
                        assert!(!(-8..8).contains(&v) || nsw.admits(v as u64 & 15));

                        let v = wide(a as i64, b as i64);
                        assert!(!(0..16).contains(&v) || nuw.admits(v as u64));
                    }
                }
            }
        }
    }
}

#[test]
fn classes_are_sound_for_special_numbers() {
    let t = Scalar::F16;
    let vals = [
        0u16, 0x8000, 0x3C00, 0xBC00, 0x3800, 0xB800, 0x7C00, 0xFC00, 0x7E00, 1, 0x8001, 0x7BFF,
        0xFBFF, 0x4200, 0xC100,
    ]
    .map(u64::from);

    for &op in Op::ALL {
        if !op.has(Class::ELEM | Class::FLOAT) || op.arity() > 2 {
            continue;
        }

        let to = match op {
            Op::FCast => Scalar::BF16,
            Op::FToS | Op::FToU => Scalar::I8,
            _ if op.has(Class::CMP) => Scalar::BOOL,
            _ => t,
        };

        for a in vals {
            for b in vals {
                let Some(v) = eval(op, t, to, &[a, b][..op.arity()]) else {
                    continue;
                };

                // Join pairs of constants, so that sets have more than one class.
                for c in vals {
                    let fa = Fact::exact(t, a).join(&Fact::exact(t, c));
                    let args = [fa, Fact::exact(t, b)];
                    let out = Fact::transfer(op, Flags::NONE, to, &args[..op.arity()]);

                    assert!(
                        out.admits(v),
                        "{op:?} {a:#x} {b:#x} = {v:#x} not in {out:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn loops_keep_what_the_body_keeps() {
    let mut b = Builder::new("f");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let [zero, one, four, ten] = [0, 1, 4, 10].map(|v| b.int(Ty::I32, v));

    let mut counter = zero;
    let out = b.for_loop([zero, ten, one], &[zero, zero], Flags::NONE, |b, i, c| {
        counter = i;
        let even = b.binary(Op::Add, c[0], four);
        let mask = b.binary(Op::And, even, four);
        let dead = b.binary(Op::Add, c[1], one);

        vec![mask, dead]
    });

    b.store(x, zero, out[0]);
    let f = b.finish();

    let facts = Facts::new(&f);
    let i = facts.get(counter);
    assert_eq!((i.min, i.max), (0, 9));

    let owner = f.owner(out[0]);
    assert_eq!(trips(&f, owner), Some(10));

    let live = live(&f);
    assert!(live[out[0].idx()] && live[owner.idx()]);
    assert!(
        !live[out[1].idx()],
        "a counter that only counts itself is dead"
    );
    assert_eq!(uses(&f)[counter.idx()], 0);
}

#[test]
fn values_that_move_through_a_loop_are_unknown() {
    let mut b = Builder::new("f");
    let [zero, one, ten] = [0, 1, 10].map(|v| b.int(Ty::I32, v));

    // Each value takes the place of the next, so the last changes only late.
    let mut inner = Vec::new();
    let out = b.for_loop([zero, ten, one], &[zero; 5], Flags::NONE, |b, _, c| {
        inner = c.to_vec();
        let next = b.binary(Op::Add, c[0], one);

        vec![next, c[0], c[1], c[2], c[3]]
    });
    let facts = Facts::new(&b.finish());

    for v in inner.into_iter().chain(out) {
        assert!(facts.get(v).admits(1), "{v:?}: {:?}", facts.get(v));
    }
}

#[test]
fn partial_sums_and_products_may_overflow() {
    let mut b = Builder::new("f");
    let x = b.param(Param::scalar("x", Scalar::I32));

    // `inf - inf` and `inf * 0` give a NaN, though no element is infinite.
    let v = b.splat(x, Ty::vector(Scalar::I32, 8));
    let v = b.cast(Op::SToF, v, Scalar::F32);
    let reduced = [Op::FAdd, Op::FMul].map(|op| b.reduce(op, v, 1));
    let facts = Facts::new(&b.finish());

    for v in reduced {
        let nan = u64::from(f32::NAN.to_bits());
        assert!(facts.get(v).admits(nan), "{:?}", facts.get(v));
    }
}

#[test]
fn trips_cover_the_whole_range() {
    let mut b = Builder::new("f");
    let [min, max, one] = [i64::MIN, i64::MAX, 1].map(|v| b.int(Ty::I64, v));
    let zero = b.int(Ty::I32, 0);

    let up = b.for_loop([min, max, one], &[zero], Flags::NONE, |_, _, c| c.to_vec());
    let down = b.for_loop([max, min, one], &[zero], Flags::NONE, |_, _, c| c.to_vec());
    let f = b.finish();

    assert_eq!(trips(&f, f.owner(up[0])), Some(u64::MAX));
    assert_eq!(trips(&f, f.owner(down[0])), Some(0));
}

#[test]
fn indices_have_strides() {
    let mut b = Builder::new("f");
    let ty = b.tile(Scalar::I32, &[4, 8]);
    let i = b.iota(ty);

    let three = b.int(ty, 3);
    let j = b.binary(Op::Mul, i, three);

    let g = b.group_id(0);
    let g = b.splat(g, ty);
    let k = b.binary(Op::Add, j, g);

    let sq = b.binary(Op::Mul, i, i);
    let far = b.int(ty, 64);
    let far = b.elem(Op::Or, &[i, far], Flags::DISJOINT);
    let mixed = b.binary(Op::Or, i, g);
    let f = b.finish();

    assert_eq!(strides(&f, far), [8, 1, 0, 0].map(Some));
    assert_eq!(strides(&f, mixed), [None, None, Some(0), Some(0)]);

    assert_eq!(strides(&f, k), [24, 3, 0, 0].map(Some));
    assert_eq!(strides(&f, g), [Some(0); 4]);
    assert_eq!(strides(&f, sq), [None, None, Some(0), Some(0)]);
    assert_eq!(f.block(Blk::ENTRY).insts.first(), Some(&Val(0)));
}

#[test]
fn strides_of_shared_operands_take_little_time() {
    let mut b = Builder::new("chain");
    let ty = b.tile(Scalar::I32, &[8]);
    let mut v = b.iota(ty);

    for k in 0..200 {
        // Short chains are followed, and long ones are given up.
        if k == 3 {
            assert_eq!(strides(b.func(), v), [8, 0, 0, 0].map(Some));
        }

        v = b.binary(Op::Add, v, v);
    }

    assert_eq!(strides(b.func(), v), [None; 4]);
}

#[test]
fn rows_of_unknown_length_keep_their_columns() {
    let mut b = Builder::new("f");
    let pitch = b.param(Param::scalar("pitch", Scalar::I32));
    let [row, col, all] = [[4, 1], [1, 8], [4, 8]].map(|d| b.tile(Scalar::I32, &d));

    let rows = b.iota(row);
    let pitch = b.splat(pitch, row);
    let rows = b.binary(Op::Mul, rows, pitch);
    let rows = b.broadcast(rows, all);
    let cols = b.iota(col);
    let cols = b.broadcast(cols, all);
    let at = b.binary(Op::Add, rows, cols);

    assert_eq!(strides(b.func(), at), [None, Some(1), Some(0), Some(0)]);
}

/// Compares the strides of tiles with their elements, over many ways to arrange them.
#[test]
fn strides_agree_with_the_elements() {
    const SHAPES: [&[u32]; 9] = [
        &[24],
        &[2, 12],
        &[3, 8],
        &[8, 3],
        &[4, 6],
        &[2, 3, 4],
        &[4, 1, 6],
        &[6, 2, 2],
        &[2, 2, 3, 2],
    ];
    let mut found = 0;

    for (&from, &to) in SHAPES
        .iter()
        .flat_map(|a| SHAPES.iter().map(move |b| (a, b)))
    {
        for order in 0..4 {
            let mut b = Builder::new("f");
            let p = b.param(Param::ptr("p", Scalar::I32, Access::Write));

            let first = b.tile(Scalar::I32, &[24]);
            let flat = b.iota(first);
            let ty = b.tile(Scalar::I32, from);
            let mut v = b.push(Inst::new(Op::Reshape, ty, &[flat]));

            // Exchanges the outer dimensions, or the inner ones.
            if order > 0 && from.len() > 1 {
                let k = if order == 1 { 0 } else { from.len() - 2 };
                let mut dims = from.to_vec();
                dims.swap(k, k + 1);

                let ty = b.tile(Scalar::I32, &dims);
                let axes = (0..from.len()).fold(0, |c, d| {
                    let source = if d == k {
                        k + 1
                    } else if d == k + 1 {
                        k
                    } else {
                        d
                    };
                    c | (source as u32) << (4 * d)
                });
                v = b.push(Inst::new(Op::Permute, ty, &[v]).with_imm(axes));
            }

            let ty = b.tile(Scalar::I32, to);
            let v = b.push(Inst::new(Op::Reshape, ty, &[v]));
            let at = b.iota(ty);
            b.store(p, at, v);

            let f = b.finish();
            let mut m = Machine::new(vec![vec![0; 96]]);
            m.run(&f, [1; 3], &[Arg::Mem(0, 0)]).unwrap();

            let elems: Vec<i64> = (m.mem[0].as_chunks().0.iter())
                .map(|b| i64::from(i32::from_le_bytes(*b)))
                .collect();
            let steps = f.shape(ty).strides();

            for (k, &d) in to.iter().enumerate().filter(|(_, d)| **d > 1) {
                let step = steps[k] as usize;
                let mut gaps = (0..24)
                    .filter(|at| at / step % (d as usize) + 1 < d as usize)
                    .map(|at| elems[at + step] - elems[at]);

                let gap = gaps.next();
                let even = gaps.all(|g| Some(g) == gap);
                let got = strides(&f, v)[k];

                // Every stride is right, and none is missed that exists.
                assert_eq!(got, gap.filter(|_| even), "{from:?} {to:?} {k}\n{f}");
                found += usize::from(got.is_some());
            }
        }
    }

    assert!(found > 200, "{found}");
}
