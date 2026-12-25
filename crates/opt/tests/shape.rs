//! What typical kernels become, and that they still compute the same.

#[path = "../benches/kern/mod.rs"]
mod kern;

use kern::{Sum, cpu, gpu, kernels};
use yo_device::Caps;
use yo_opt::{Level, optimize};
use yo_yl::{Arg, Blk, Func, Machine, Op, ParamKind, Scalar, verify};

/// Returns a kernel with a name, before and after it is optimized.
fn find(name: &str, caps: &Caps) -> (Func, Func) {
    let all = kernels();
    let (_, f) = all.into_iter().find(|k| k.0 == name).expect("a kernel");
    let (g, _) = optimize(&f, caps, Level::Balanced).unwrap();
    verify(&g).unwrap_or_else(|e| panic!("{e}\n{g}"));

    (f, g)
}

/// Returns how often an operation stands in a kernel.
fn count(f: &Func, op: Op) -> usize {
    let mut out = 0;
    f.walk(Blk::ENTRY, &mut |v| out += usize::from(f.inst(v).op == op));

    out
}

/// Bytes of each buffer, which is more than any kernel here touches.
const BYTES: usize = 1 << 19;

/// Runs a kernel on numbers that are the same each time, and returns the memory.
fn run(f: &Func, extent: u64, grid: [u32; 3]) -> Vec<Vec<u8>> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;

        state
    };

    let mut mem = Vec::new();
    let mut args = Vec::new();

    for p in &f.params {
        args.push(match p.kind {
            ParamKind::Ptr { .. } => {
                let bytes = if p.elem.is_float() {
                    let real = |r: u64| (r % 1000) as f32 / 250.0 + 0.125;
                    (0..BYTES / 4)
                        .flat_map(|_| real(next()).to_le_bytes())
                        .collect()
                } else {
                    // Few enough for an index into a buffer.
                    (0..BYTES).map(|_| next() as u8 & 0x3F).collect()
                };

                mem.push(bytes);
                Arg::Mem(mem.len() - 1, 0)
            }

            ParamKind::Scalar { .. } if p.elem == Scalar::BOOL => Arg::Bits(extent & 1),
            ParamKind::Scalar { .. } if p.elem.is_float() => Arg::Bits(1.75f32.to_bits().into()),
            ParamKind::Scalar { .. } => Arg::Bits(extent),
        });
    }

    let mut m = Machine::new(mem);
    m.run(f, grid, &args).unwrap_or_else(|e| panic!("{e}\n{f}"));

    m.mem
}

/// Compares the memory after two kernels. Relaxed arithmetic may round differently.
fn agree(f: &Func, a: &[Vec<u8>], b: &[Vec<u8>]) -> bool {
    let pointers = f
        .params
        .iter()
        .filter(|p| matches!(p.kind, ParamKind::Ptr { .. }));

    pointers.zip(a).zip(b).all(|((p, a), b)| {
        if !p.elem.is_float() {
            return a == b;
        }

        let reals = |m: &[u8]| -> Vec<f32> {
            m.as_chunks()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };

        reals(a)
            .iter()
            .zip(reals(b))
            .all(|(x, y)| (x - y).abs() <= 1e-3 * x.abs().max(1.0))
    })
}

#[test]
fn kernels_compute_the_same() {
    for (name, f) in kernels() {
        for caps in [
            cpu(),
            Caps {
                vector_bits: 128,
                ..cpu()
            },
        ] {
            let (g, _) = optimize(&f, &caps, Level::Balanced).unwrap();

            // The bounds are reached in the last case only, or never.
            for (extent, grid) in [
                (0, [1, 1, 1]),
                (32, [1, 1, 1]),
                (256, [1, 1, 1]),
                (300, [2, 1, 1]),
            ] {
                // Blocks of a matrix start in its rows.
                let extent = if name == "dot" {
                    extent / 256 * 256
                } else {
                    extent
                };
                let extent = if name == "transpose" {
                    extent.clamp(32, 256)
                } else {
                    extent
                };

                let want = run(&f, extent, grid);
                let got = run(&g, extent, grid);

                assert!(agree(&f, &want, &got), "{name} with {extent}\n{f}\n{g}");
            }
        }
    }
}

#[test]
fn blocks_of_a_product_stay_in_registers() {
    let (_, g) = find("matmul", &cpu());

    // One vector of the right side, and one element of the left for each row.
    assert_eq!(count(&g, Op::Alloc), 0, "{g}");
    assert_eq!(count(&g, Op::Load), 5, "{g}");
    assert_eq!(count(&g, Op::Splat), 4, "{g}");
    assert_eq!(Sum::new(&g).stores, 4.0, "{g}");

    let (_, g) = find("matmul", &gpu());
    assert_eq!(count(&g, Op::Alloc) + count(&g, Op::Barrier), 0, "{g}");
    // LLVM joins the iterations of so small a loop.
    assert_eq!(count(&g, Op::Load), 2, "{g}");

    // Each of 32 threads has 16 elements, from 4 rows and 4 neighbors in them. Four
    // iterations read together, and a second loop does what is left.
    let f = kern::matmul(32, 16);
    let (g, _) = optimize(&f, &gpu(), Level::Balanced).unwrap();
    assert_eq!(g.threads, 32, "{g}");
    assert_eq!(count(&g, Op::Loop), 2, "{g}");
    assert_eq!(count(&g, Op::Load), (4 + 1) * (4 + 4), "{g}");

    // Sums of products need no memory for the products.
    for caps in [cpu(), gpu()] {
        let (_, g) = find("gemm", &caps);
        assert_eq!(count(&g, Op::Alloc) + count(&g, Op::Barrier), 0, "{g}");
    }
}

#[test]
fn threads_combine_rows_as_a_subgroup() {
    for name in ["softmax", "norm"] {
        let (_, g) = find(name, &gpu());

        assert_eq!(g.subgroup, 32);
        assert_eq!(count(&g, Op::Alloc) + count(&g, Op::Barrier), 0, "{g}");
        assert_eq!(count(&g, Op::SubReduce), 8, "{g}");
    }

    let (_, g) = find("prefix", &gpu());
    assert_eq!(count(&g, Op::Alloc) + count(&g, Op::Barrier), 0, "{g}");
    assert_eq!(count(&g, Op::SubScan), 4, "{g}");
}

#[test]
fn threads_read_a_transposed_tile_in_place() {
    let (_, g) = find("transpose", &gpu());

    assert_eq!(count(&g, Op::Alloc) + count(&g, Op::Barrier), 0, "{g}");
    // Each thread has four elements that are neighbors where it writes.
    assert_eq!(g.threads, 64, "{g}");
    assert_eq!((count(&g, Op::Load), count(&g, Op::Store)), (4, 4), "{g}");
}

#[test]
fn threads_wait_only_for_memory_that_they_share() {
    // The sum reads in each iteration, and only writes in the end, elsewhere.
    let (_, g) = find("dot", &gpu());
    assert_eq!(count(&g, Op::Barrier), 0, "{g}");

    // These arrays may overlap, so all threads read before one writes.
    let (_, g) = find("axpy", &gpu());
    assert_eq!(count(&g, Op::Barrier), 1, "{g}");
}

#[test]
fn signs_are_compared_in_words() {
    for caps in [cpu(), gpu()] {
        let (_, g) = find("binary", &caps);

        // 256 products in each of 4 iterations need 8 words of both sides.
        assert!(g.len() < 120, "{g}");
        assert!(g.to_string().contains("popcnt"), "{g}");
        assert!(!g.to_string().contains("insert"), "{g}");
    }
}

/// The mean of a row is one product. Joined with each difference, it would be many.
#[test]
fn products_of_rows_stay_apart() {
    let (_, g) = find("norm", &cpu());

    g.walk(Blk::ENTRY, &mut |v| {
        if g.inst(v).op == Op::Fma {
            let [_, factor, sum] = g.args(v)[..] else {
                panic!("three operands");
            };

            assert!(g.bits(factor).is_none() || g.bits(sum).is_some(), "{g}");
        }
    });
}

/// Rows that are read again would need more registers than there are.
#[test]
fn long_loops_on_vectors_stay() {
    let loops = |name| count(&find(name, &cpu()).1, Op::Loop);

    // Three rows of squares, the fourth, and two for the results. The first sums are short.
    assert_eq!(loops("norm"), 4);

    // One for each version.
    assert_eq!(loops("bounds"), 2);
}
