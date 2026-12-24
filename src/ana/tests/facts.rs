//! Facts against every execution of small integers.

use yo_ana::{Fact, Facts, live, strides, trips, uses};
use yo_yl::{Access, Blk, Builder, Class, Flags, Op, Param, Scalar, Ty, Val, eval};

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
    let values: Vec<Vec<u64>> = facts
        .iter()
        .map(|f| (0..16).filter(|&v| f.admits(v)).collect())
        .collect();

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
        for (fa, va) in facts.iter().zip(&values) {
            let rest: &[Fact] = if op.arity() == 1 { &facts[..1] } else { &facts };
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
    let s = |v: u64| (v as i64) << 60 >> 60;
    for op in [Op::Add, Op::Sub, Op::Mul] {
        let wide = |a: i64, b: i64| match op {
            Op::Add => a + b,
            Op::Sub => a - b,
            _ => a * b,
        };
        for fa in &facts {
            for fb in &facts {
                let nsw = Fact::transfer(op, Flags::NSW, t, &[*fa, *fb]);
                let nuw = Fact::transfer(op, Flags::NUW, t, &[*fa, *fb]);
                for a in (0..16).filter(|&v| fa.admits(v)) {
                    for b in (0..16).filter(|&v| fb.admits(v)) {
                        let v = wide(s(a), s(b));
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
    let vals: Vec<u64> = [
        0u16, 0x8000, 0x3C00, 0xBC00, 0x3800, 0xB800, 0x7C00, 0xFC00, 0x7E00, 1, 0x8001, 0x7BFF,
        0xFBFF, 0x4200, 0xC100,
    ]
    .map(u64::from)
    .to_vec();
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
        for &a in &vals {
            for &b in &vals {
                // Join pairs of constants, so that sets have more than one class.
                for &c in &vals {
                    let fa = Fact::exact(t, a).join(&Fact::exact(t, c));
                    let args = [fa, Fact::exact(t, b)];
                    let out = Fact::transfer(op, Flags::NONE, to, &args[..op.arity()]);
                    let v = eval(op, t, to, &[a, b][..op.arity()]);
                    if let Some(v) = v {
                        assert!(
                            out.admits(v),
                            "{op:?} {a:#x} {b:#x} = {v:#x} not in {out:?}"
                        );
                    }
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
    let f = b.finish();
    assert_eq!(strides(&f, k), Some([24, 3, 0, 0]));
    assert_eq!(strides(&f, g), Some([0; 4]));
    assert_eq!(strides(&f, sq), None);
    assert_eq!(f.block(Blk::ENTRY).insts.first(), Some(&Val(0)));
}
