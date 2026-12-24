//! The machine instructions that operations become on several processors of x86.

use llvr::{
    CodeGenLevel, Context, FileType, MachineOpts, PassOpts, Pipeline, Target, TargetMachine,
};
use yo_llvm::translate;
use yo_yl::{Access, Builder, Flags, Op, Param, Scalar, Ty, Val, word};

/// Processors with AVX2, with products of bytes, and with vectors of 512 bits. The last
/// also compresses bytes.
const ZEN: (&str, &str) = ("znver3", "+ssse3,+avx2");
const LAKE: (&str, &str) = ("alderlake", "+ssse3,+avx2,+avxvnni");
const WIDE: (&str, &str) = ("skylake-avx512", "+ssse3,+avx2,+avx512f,+avx512vl");
const LATE: (&str, &str) = ("znver5", "+ssse3,+avx2,+avx512f,+avx512vl,+avx512vbmi2");

/// Returns the code of a kernel that reads vectors of a type from three buffers, and
/// writes what `body` makes of them.
fn asm(
    (cpu, features): (&str, &str),
    ty: Ty,
    body: impl Fn(&mut Builder, [Val; 3]) -> Val,
) -> String {
    let mut b = Builder::new("asm");
    let ptrs = ["x", "y", "z"].map(|name| {
        let access = Access::ReadWrite;
        b.param(Param::ptr(name, ty.elem(), access))
    });

    let i = b.group_id(0);
    let lanes = b.int(Ty::I32, ty.lanes().into());
    let at = b.elem(Op::Mul, &[i, lanes], Flags::NSW | Flags::NUW);
    let args = ptrs.map(|p| b.load(ty, p, at));
    let out = body(&mut b, args);
    let out = b.cast(Op::Bitcast, out, ty.elem());
    b.store(ptrs[2], at, out);

    Target::init_all();

    let opts = MachineOpts {
        cpu,
        level: CodeGenLevel::Default,
        ..MachineOpts::default()
    };
    let machine = TargetMachine::new("x86_64-unknown-linux-gnu", &opts).unwrap();

    let ctx = Context::new();
    let mut module = translate(&ctx, &b.finish(), features).unwrap();
    module.set_triple(&machine.triple());
    machine.layout().apply(&mut module);

    // One copy of the loop is easier to read.
    let passes = PassOpts::new()
        .unroll(false)
        .interleave(false)
        .vectorize(false);

    Pipeline::from("default<O2>")
        .run(&mut module, Some(&machine), &passes)
        .unwrap();
    let text = machine.emit(&mut module, FileType::Asm).unwrap();

    String::from_utf8_lossy(&text).into_owned()
}

/// Expects each of the instructions as often as it says in one of the vectors that the
/// kernel computes.
fn expect(text: &str, want: &[(&str, usize)]) {
    for &(name, count) in want {
        let found = (text.lines())
            .map(|l| l.trim_start().trim_start_matches("{vex}").trim_start())
            .filter(|l| l.starts_with(name))
            .count();

        assert!(found == count, "{found} times {name}, not {count}:\n{text}");
    }
}

#[test]
fn products_of_bytes() {
    let ty = Ty::vector(Scalar::I32, 8);
    let dot = |op| move |b: &mut Builder, v: [Val; 3]| b.elem(op, &v, Flags::NONE);

    for op in [Op::UDot4, Op::SDot4, Op::USDot4] {
        let text = asm(ZEN, ty, dot(op));
        expect(&text, &[("vpmaddwd", 2), ("vpmulld", 0)]);
    }

    expect(
        &asm(LAKE, ty, dot(Op::USDot4)),
        &[("vpdpbusd", 1), ("vpmaddwd", 0)],
    );
    expect(
        &asm(LAKE, ty, dot(Op::SDot4)),
        &[("vpdpbusd", 2), ("vpmaddwd", 0)],
    );

    // Bytes of seven bits need one product of 16 bits.
    let small = |b: &mut Builder, [x, y, z]: [Val; 3]| {
        let mask = b.int(b.ty(x), 0x7F7F_7F7F);
        let x = b.binary(Op::And, x, mask);

        b.elem(Op::USDot4, &[x, y, z], Flags::NONE)
    };
    expect(&asm(ZEN, ty, small), &[("vpmaddubsw", 1), ("vpmaddwd", 1)]);

    expect(&asm(ZEN, ty, dot(Op::SDot2)), &[("vpmaddwd", 1)]);
    expect(&asm(LAKE, ty, dot(Op::SDot2)), &[("vpdpwssd", 1)]);
}

#[test]
fn bits() {
    let ty = Ty::scalar(Scalar::I64);
    let one = |op| move |b: &mut Builder, [x, y, _]: [Val; 3]| b.binary(op, x, y);

    expect(&asm(ZEN, ty, one(Op::Pdep)), &[("pdep", 1)]);
    expect(&asm(ZEN, ty, one(Op::Pext)), &[("pext", 1)]);

    // Both halves of one product, twice in a loop over vectors and once for the rest.
    let both = |b: &mut Builder, [x, y, _]: [Val; 3]| {
        let [low, high] = word::wide_clmul(b, x, y);
        b.binary(Op::Xor, low, high)
    };
    expect(&asm(ZEN, ty, both), &[("vpclmul", 3)]);

    let both = |b: &mut Builder, [x, y, _]: [Val; 3]| {
        let [low, high] = word::wide_mul(b, x, y, false);
        b.binary(Op::Xor, low, high)
    };
    expect(&asm(ZEN, ty, both), &[("mul", 1), ("imul", 0)]);
}

#[test]
fn bytes() {
    let words = Ty::vector(Scalar::I32, 8);
    let swap = |b: &mut Builder, [x, ..]: [Val; 3]| word::bswap(b, x);
    expect(&asm(ZEN, words, swap), &[("vpshufb", 1), ("vpor", 0)]);

    let bytes = Ty::vector(Scalar::I8, 32);
    let mean = |b: &mut Builder, [x, y, _]: [Val; 3]| word::average(b, x, y, false, true);
    expect(&asm(ZEN, bytes, mean), &[("vpavgb", 1), ("vpxor", 0)]);
}

#[test]
fn moves_of_lanes() {
    // Sixteen bytes, looked up by as many.
    let lookup = |b: &mut Builder, [x, y, _]: [Val; 3]| {
        let last = b.int(b.ty(y), i64::from(b.ty(x).lanes()) - 1);
        let at = b.binary(Op::And, y, last);
        b.lookup(x, at)
    };

    let text = asm(ZEN, Ty::vector(Scalar::I8, 16), lookup);
    expect(&text, &[("vpshufb", 1), ("vpextr", 0)]);
    let text = asm(ZEN, Ty::vector(Scalar::I32, 8), lookup);
    expect(&text, &[("vperm", 1), ("vpextr", 0)]);

    let compress = |b: &mut Builder, [x, y, _]: [Val; 3]| {
        let zero = b.bits(b.ty(y), 0);
        let mask = b.binary(Op::Slt, y, zero);
        b.compress(x, mask)
    };

    let words = Ty::vector(Scalar::I32, 8);
    let text = asm(ZEN, words, compress);
    expect(&text, &[("vperm", 1), ("vpextr", 0)]);
    expect(&asm(WIDE, words, compress), &[("vpcompressd", 1)]);
}

/// LLVM 23 crashes with some of these moves for vectors of 512 bits, and uses stores that
/// need an aligned place for others. No processor of that kind is needed to see it.
#[test]
fn moves_of_lanes_in_wide_registers() {
    let types = [8, 16, 32, 64].map(Scalar::int);

    for elem in types {
        for lanes in [2, 3, 8, 11, 16, 64] {
            let ty = Ty::vector(elem, lanes);

            for cpu in [WIDE, LATE] {
                let text = asm(cpu, ty, |b, [x, y, _]| {
                    let zero = b.bits(b.ty(y), 0);
                    let mask = b.binary(Op::Slt, y, zero);
                    b.compress(x, mask)
                });

                // A place that depends on a count has an index register.
                let wrong = (text.lines())
                    .filter(|l| l.contains("vmovdqa") || l.contains("vmovap"))
                    .any(|l| l.contains("mm") && l.contains("(%rsp,%"));
                assert!(!wrong, "{ty:?} on {}:\n{text}", cpu.0);
            }
        }
    }
}
