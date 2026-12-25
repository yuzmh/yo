//! Tiles that are transposed in blocks of vectors, against their interpretation.

#[path = "../benches/kern/mod.rs"]
#[allow(dead_code, reason = "only the devices are used here")]
mod kern;

use yo_device::Caps;
use yo_opt::{Level, distribute, optimize};
use yo_yl::{Access, Arg, Blk, Builder, Func, Inst, Machine, Op, Param, ParamKind, Scalar, verify};

/// What takes the transposed tile.
#[derive(Clone, Copy, PartialEq, Debug)]
enum User {
    /// A store of each element to its own place.
    Store,

    /// A store where rows overlap, so that their order counts.
    Overlap,

    /// A sum with another tile, before the store.
    Sum,

    /// A write to the memory that was read, which comes after all reads.
    Same,
}

/// Exchanges dimensions of a tile from memory. Dimension `k` of the result is dimension
/// `order[k]` of the operand.
fn kernel(elem: Scalar, dims: &[u32], order: &[u32], user: User) -> Func {
    let mut b = Builder::new("flip");
    let [x, y] = ["x", "y"].map(|name| {
        let mut p = Param::ptr(name, elem, Access::ReadWrite);

        if let ParamKind::Ptr { noalias, .. } = &mut p.kind {
            *noalias = true;
        }

        b.param(p)
    });

    let index = b.tile(Scalar::I32, dims);
    let at = b.iota(index);
    let v = b.load(index.with(elem), x, at);

    let to: Vec<u32> = order.iter().map(|&k| dims[k as usize]).collect();
    let to = b.tile(elem, &to);
    let imm = (order.iter().enumerate()).fold(0, |all, (k, d)| all | d << (4 * k));
    let mut v = b.push(Inst::new(Op::Permute, to, &[v]).with_imm(imm));

    let mut at = b.iota(to.with(Scalar::I32));

    if user == User::Sum {
        let w = b.load(to, y, at);
        v = b.binary(Op::Xor, v, w);
    }

    if user == User::Overlap {
        // Each row starts one element after the one before.
        let row = b.func().shape(to).dims().last().copied().expect("a row");
        let row = b.int(to.with(Scalar::I32), i64::from(row));
        let (up, along) = (b.binary(Op::UDiv, at, row), b.binary(Op::URem, at, row));

        at = b.binary(Op::Add, up, along);
    }

    b.store(if user == User::Same { x } else { y }, at, v);

    b.finish()
}

fn run(f: &Func, bytes: usize) -> Vec<Vec<u8>> {
    let mem = [7, 11].map(|by| (0..bytes).map(|k| (k * by % 251) as u8).collect());
    let mut m = Machine::new(mem.into());

    m.run(f, [1, 1, 1], &[Arg::Mem(0, 0), Arg::Mem(1, 0)])
        .unwrap_or_else(|e| panic!("{e}\n{f}"));

    m.mem
}

/// Returns how many loads and stores have an index for each lane.
fn scattered(f: &Func) -> usize {
    let mut out = 0;

    f.walk(Blk::ENTRY, &mut |v| {
        let is_access = matches!(f.inst(v).op, Op::Load | Op::Store);
        out += usize::from(is_access && f.ty(f.args(v)[1]).is_vector());
    });

    out
}

#[test]
fn blocks_have_the_right_elements() {
    let shapes: [(&[u32], &[u32]); 9] = [
        (&[8, 8], &[1, 0]),
        (&[16, 24], &[1, 0]),
        (&[2, 4], &[1, 0]),
        (&[16, 3], &[1, 0]),
        (&[9, 16], &[1, 0]),
        (&[2, 16, 8], &[0, 2, 1]),
        (&[8, 3, 16], &[2, 1, 0]),
        (&[8, 3, 16], &[1, 2, 0]),
        (&[4, 8, 8], &[1, 2, 0]),
    ];
    let mut blocks = 0;

    for elem in [Scalar::I8, Scalar::I16, Scalar::I32, Scalar::I64] {
        for (dims, order) in shapes {
            for user in [User::Store, User::Overlap, User::Sum, User::Same] {
                let f = kernel(elem, dims, order, user);
                let bytes = (dims.iter().product::<u32>() * elem.bits() / 8) as usize;
                let want = run(&f, bytes);

                for bits in [64, 128, 256, 512] {
                    let caps = Caps {
                        vector_bits: bits,
                        ..kern::cpu()
                    };

                    let plain = distribute(&f, &caps).unwrap();
                    let (full, _) = optimize(&f, &caps, Level::Balanced).unwrap();
                    blocks += usize::from(plain.to_string().contains("extract"));

                    for g in [plain, full] {
                        verify(&g).unwrap_or_else(|e| panic!("{e}\n{g}"));
                        assert_eq!(run(&g, bytes), want, "{elem} {dims:?} {user:?} {bits}\n{g}");
                    }
                }
            }
        }
    }

    // Many of them have to use blocks.
    assert!(blocks > 100, "{blocks}");
}

#[test]
fn a_transposed_tile_reads_whole_rows() {
    let order = &[1, 0];

    // Its own store takes it from the registers, and others from memory.
    for (user, allocs) in [(User::Store, 0), (User::Overlap, 1), (User::Sum, 1)] {
        let f = kernel(Scalar::I32, &[16, 16], order, user);
        let g = distribute(&f, &kern::cpu()).unwrap();

        // Rows that overlap have an index for each lane in any case.
        if user != User::Overlap {
            assert_eq!(scattered(&g), 0, "{g}");
        }

        assert_eq!(g.to_string().matches("= alloc").count(), allocs, "{g}");
    }
}
