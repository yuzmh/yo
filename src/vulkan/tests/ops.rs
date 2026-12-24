//! Every operation on single elements, against the evaluation that defines it.

mod run;

use run::{Rng, compile, device, launch};
use yo_device::Device;
use yo_opt::lower;
use yo_vulkan::Vulkan;
use yo_yl::{Access, Builder, Flags, Func, Inst, Op, Param, Scalar, Ty, Val, eval};

/// Operands that are most likely to go wrong, and some others.
fn edges(elem: Scalar, more: usize) -> Vec<u64> {
    let mask = elem.mask();
    let sign = 1u64 << (elem.bits() - 1);
    let mut rng = Rng(u64::from(elem.bits()) + 77);

    let mut out = if elem.is_float() {
        let real = |v: f64| eval(Op::FCast, Scalar::F64, elem, &[v.to_bits()]).unwrap();
        let mut out: Vec<u64> = [
            0.0,
            1.0,
            0.5,
            1.5,
            2.5,
            3.0,
            0.1,
            1e3,
            65504.0,
            1e5,
            2147483648.0,
            4294967296.0,
            9.3e18,
            1.9e19,
            1e30,
            127.5,
            255.5,
            f64::INFINITY,
        ]
        .map(real)
        .to_vec();
        // The greatest and the least numbers, and the ones around the normal range.
        let one = real(1.0);
        let least = one & (one >> 1) & !(one >> 2);
        let step = one & one.wrapping_neg();
        out.extend([
            real(f64::INFINITY) - 1,
            1,
            2,
            3,
            step - 1,
            step,
            step + 1,
            least,
        ]);
        out.extend(out.clone().iter().map(|v| v | sign));
        out.push(real(f64::NAN));
        out
    } else {
        let mut out = vec![
            0,
            1,
            2,
            3,
            5,
            7,
            mask,
            mask - 1,
            sign,
            sign - 1,
            sign + 1,
            mask / 3,
        ];
        out.extend([u64::from(elem.bits()), u64::from(elem.bits() - 1)]);
        out
    };

    out.extend((0..more).map(|_| rng.next() >> 3));
    out.iter_mut().for_each(|v| *v &= mask);
    out.sort_unstable();
    out.dedup();

    out
}

/// Returns the type that holds an element in memory.
fn stored(elem: Scalar) -> Scalar {
    Scalar::int(elem.bits().next_power_of_two().max(8))
}

fn from_memory(b: &mut Builder, v: Val, elem: Scalar) -> Val {
    let v = b.resize(v, false, Scalar::int(elem.bits()));

    b.cast(Op::Bitcast, v, elem)
}

/// A kernel that applies an operation to an element of each buffer, and stores the
/// result.
fn kernel(op: Op, flags: Flags, from: Scalar, to: Scalar, arity: usize) -> Func {
    let mut b = Builder::new(&format!("{op:?}"));
    let ptrs: Vec<Val> = (0..=arity)
        .map(|k| {
            let elem = stored(if k == arity { to } else { from });
            let access = if k == arity {
                Access::Write
            } else {
                Access::Read
            };

            b.param(Param::ptr("p", elem, access))
        })
        .collect();

    let i = b.group_id(0);
    let args: Vec<Val> = (ptrs[..arity].iter())
        .map(|&p| {
            let v = b.load(Ty::scalar(stored(from)), p, i);
            from_memory(&mut b, v, from)
        })
        .collect();

    let out = b.push(Inst::new(op, Ty::scalar(to), &args).with_flags(flags));
    let out = b.cast(Op::Bitcast, out, Scalar::int(to.bits()));
    let out = b.resize(out, false, stored(to));
    b.store(ptrs[arity], i, out);

    b.finish()
}

fn pack(elem: Scalar, vals: &[u64]) -> Vec<u8> {
    let bytes = stored(elem).bits() as usize / 8;

    vals.iter()
        .flat_map(|v| v.to_le_bytes()[..bytes].to_vec())
        .collect()
}

fn unpack(elem: Scalar, bytes: &[u8]) -> Vec<u64> {
    let size = stored(elem).bits() as usize / 8;

    bytes
        .chunks_exact(size)
        .map(|c| {
            let mut word = [0; 8];
            word[..size].copy_from_slice(c);
            u64::from_le_bytes(word)
        })
        .collect()
}

/// Returns combinations of operands: all of them, unless they are too many.
fn cases(elem: Scalar, arity: usize) -> Vec<Vec<u64>> {
    let vals = edges(elem, if arity == 1 { 4000 } else { 60 });
    let mut out = vec![Vec::new(); arity];

    match arity {
        1 => out[0].clone_from(&vals),

        2 => {
            for &a in &vals {
                out[0].extend(vals.iter().map(|_| a));
                out[1].extend(&vals);
            }
        }

        _ => {
            let mut rng = Rng(3);
            for _ in 0..20_000 {
                out.iter_mut().for_each(|o| o.push(rng.pick(&vals)));
            }
        }
    }

    out
}

fn is_nan(elem: Scalar, bits: u64) -> bool {
    elem.is_float() && eval(Op::FNe, elem, Scalar::BOOL, &[bits, bits]) == Some(1)
}

/// Applies an operation on the device, and calls `check` with the operands, the
/// result and the expected one where it is defined.
fn apply(
    device: &Vulkan,
    (op, flags): (Op, Flags),
    (from, to): (Scalar, Scalar),
    check: &mut dyn FnMut(&[u64], u64, u64),
) {
    let arity = op.arity();
    let args = cases(from, arity);
    let f = lower(&kernel(op, flags, from, to, arity), device.caps());
    let n = args[0].len();

    let mut mem: Vec<Vec<u8>> = args.iter().map(|a| pack(from, a)).collect();
    mem.push(vec![0; n * stored(to).bits() as usize / 8]);
    let code = compile(device, &f);
    let out = launch(device, &*code, [n as u32, 1, 1], &mem, &[]);

    for (k, got) in unpack(to, &out[arity]).into_iter().enumerate() {
        let args: Vec<u64> = args.iter().map(|a| a[k]).collect();
        if let Some(want) = eval(op, from, to, &args) {
            check(&args, got, want);
        }
    }
}

/// Expects exact results. Any NaN is as good as another.
fn exact(device: &Vulkan, op: Op, flags: Flags, from: Scalar, to: Scalar) {
    let mut bad = 0;
    apply(device, (op, flags), (from, to), &mut |args, got, want| {
        if got != want && !(is_nan(to, got) && is_nan(to, want)) {
            bad += 1;

            if bad < 6 {
                println!("{op:?} {from} to {to}: {args:x?} gives {got:x}, not {want:x}");
            }
        }
    });

    assert!(bad == 0, "{op:?} from {from} to {to}: {bad} wrong results");
}

const INTS: &[Op] = &[
    Op::Add,
    Op::Sub,
    Op::Mul,
    Op::UDiv,
    Op::SDiv,
    Op::URem,
    Op::SRem,
    Op::MulHiU,
    Op::MulHiS,
    Op::And,
    Op::Or,
    Op::Xor,
    Op::Shl,
    Op::LShr,
    Op::AShr,
    Op::UMin,
    Op::UMax,
    Op::SMin,
    Op::SMax,
    Op::UAddSat,
    Op::USubSat,
    Op::SAddSat,
    Op::SSubSat,
    Op::Popcnt,
    Op::Clz,
    Op::Ctz,
    Op::BitRev,
    Op::Fshl,
    Op::Pdep,
    Op::Pext,
    Op::ClMul,
    Op::ClMulHi,
];

const FLOATS: &[Op] = &[
    Op::FAdd,
    Op::FSub,
    Op::FMul,
    Op::FDiv,
    Op::FMin,
    Op::FMax,
    Op::Fma,
    Op::FNeg,
    Op::FAbs,
    Op::CopySign,
    Op::Sqrt,
    Op::Floor,
    Op::Ceil,
    Op::Round,
    Op::FTrunc,
];

#[test]
fn integers() {
    let Some(device) = device() else { return };

    for bits in [1, 2, 4, 7, 8, 12, 16, 24, 32, 40, 64] {
        let elem = Scalar::int(bits);
        for &op in INTS {
            exact(device, op, Flags::NONE, elem, elem);
        }

        if bits == 32 {
            for op in [Op::UDot4, Op::SDot4, Op::USDot4, Op::SDot2] {
                exact(device, op, Flags::NONE, elem, elem);
            }
        }

        for op in [Op::Eq, Op::Ne, Op::Ult, Op::Ule, Op::Slt, Op::Sle] {
            exact(device, op, Flags::NONE, elem, Scalar::BOOL);
        }
    }
}

#[test]
fn floats() {
    let Some(device) = device() else { return };

    for elem in [Scalar::F32, Scalar::F16, Scalar::F64] {
        for &op in FLOATS {
            exact(device, op, Flags::NONE, elem, elem);
        }

        for op in [Op::FEq, Op::FNe, Op::FLt, Op::FLe] {
            exact(device, op, Flags::NONE, elem, Scalar::BOOL);
        }
    }
}

#[test]
fn conversions() {
    let Some(device) = device() else { return };
    let ints = [1, 4, 8, 13, 16, 32, 45, 64].map(Scalar::int);
    let floats = [Scalar::F16, Scalar::F32, Scalar::F64];

    for from in ints {
        for to in ints {
            if from.bits() < to.bits() {
                exact(device, Op::Zext, Flags::NONE, from, to);
                exact(device, Op::Sext, Flags::NONE, from, to);
            } else if from.bits() > to.bits() {
                exact(device, Op::Trunc, Flags::NONE, from, to);
            }
        }

        for to in floats {
            exact(device, Op::SToF, Flags::NONE, from, to);
            exact(device, Op::UToF, Flags::NONE, from, to);
            exact(device, Op::FToS, Flags::NONE, to, from);
            exact(device, Op::FToU, Flags::NONE, to, from);
        }
    }

    for from in floats {
        for to in floats.into_iter().filter(|&to| to != from) {
            exact(device, Op::FCast, Flags::NONE, from, to);
        }
    }
}
