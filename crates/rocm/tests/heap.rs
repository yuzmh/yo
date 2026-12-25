//! The memory of a card, without a card.

#[path = "../src/heap.rs"]
mod heap;

use heap::Heap;
use yo_device::Mem;

/// The sizes that `heap` chooses.
const ALIGN: u64 = 256;
const BLOCK: u64 = 64 << 20;
const LARGE: u64 = 16 << 20;

/// A block of the size that an array wants.
fn grow(heap: &mut Heap, addr: u64, bytes: usize) {
    heap.add(addr, Heap::wants(bytes).unwrap()[0], bytes);
}

#[test]
fn blocks_are_divided_and_joined() {
    let mut heap = Heap::default();
    assert!(heap.alloc(1).is_none());
    grow(&mut heap, BLOCK, 1);

    let mems = [0, 1, 256, 257].map(|n| heap.alloc(n).unwrap());
    let starts = mems.map(|m| m.addr - BLOCK);
    assert_eq!(starts, [0, 256, 512, 768]);
    assert_eq!(heap.used(), 256 * 5);

    // The middle, then the neighbors on both sides.
    for k in [1, 0, 3, 2] {
        assert!(heap.release().is_empty());
        heap.free(mems[k]);
        heap.free(mems[k]);
    }

    assert_eq!(heap.used(), 0);
    assert_eq!(heap.release(), [BLOCK]);
    assert!(heap.alloc(1).is_none());
    assert_eq!(heap.blocks().count(), 0);
}

#[test]
fn the_smallest_range_is_taken() {
    let mut heap = Heap::default();
    grow(&mut heap, BLOCK, 1);

    let mems = [4096, 256, 512, 256].map(|n| heap.alloc(n).unwrap());
    heap.free(mems[0]);
    heap.free(mems[2]);

    assert_eq!(heap.alloc(300).unwrap().addr, mems[2].addr);
    assert_eq!(heap.alloc(600).unwrap().addr, mems[0].addr);
}

#[test]
fn neighboring_blocks_stay_apart() {
    let mut heap = Heap::default();
    let bytes = LARGE as usize;
    grow(&mut heap, BLOCK, bytes);
    grow(&mut heap, BLOCK + LARGE, bytes);

    let mems = [0, 1].map(|_| heap.alloc(bytes).unwrap());
    assert!(heap.alloc(bytes).is_none());
    heap.free(mems[1]);
    heap.free(mems[0]);

    assert!(heap.alloc(2 * bytes).is_none());
    assert_eq!(heap.release().len(), 2);
}

#[test]
fn small_arrays_leave_large_blocks_alone() {
    let mut heap = Heap::default();
    grow(&mut heap, BLOCK, LARGE as usize);

    assert!(heap.alloc(1).is_none());
    assert!(heap.alloc(LARGE as usize).is_some());
}

#[test]
fn addresses_and_ranges_are_checked() {
    let mut heap = Heap::default();
    grow(&mut heap, BLOCK, 1);
    let a = heap.alloc(1000).unwrap();
    let b = heap.alloc(1000).unwrap();

    assert_eq!(heap.at(a, 10, 990).unwrap(), a.addr + 10);
    assert!(heap.at(a, 10, 991).is_err());
    assert!(heap.at(a, usize::MAX, 2).is_err());

    assert!(heap.has(a.addr) && heap.has(a.addr + 1000));
    assert!(!heap.has(a.addr + 1001) && !heap.has(0) && !heap.has(BLOCK - 1));
    assert!(!heap.has(u64::MAX));

    heap.free(a);
    assert!(!heap.has(a.addr) && heap.has(b.addr));
    assert!(heap.at(a, 0, 1).is_err());

    // The same place, but another array.
    let c = heap.alloc(1000).unwrap();
    assert_eq!(c.addr, a.addr);
    assert!(heap.at(a, 0, 1).is_err());
    heap.free(a);
    assert!(heap.at(c, 0, 1).is_ok());
}

#[test]
fn huge_sizes_are_refused() {
    assert!(Heap::wants(usize::MAX).is_none());
    assert!(Heap::default().alloc(usize::MAX).is_none());
}

/// Many steps that a simple generator chooses, against a list of what is live.
#[test]
fn arrays_never_overlap() {
    let mut heap = Heap::default();
    let mut live: Vec<Mem> = Vec::new();
    let mut state = 1u64;
    let mut next = BLOCK;

    for _ in 0..20_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let random = (state >> 33) as usize;

        if random % 5 < 2 && !live.is_empty() {
            heap.free(live.swap_remove(random / 5 % live.len()));
            continue;
        }

        let bytes = if random % 50 == 3 {
            random % (3 * LARGE as usize)
        } else {
            random % 100_000
        };
        let mem = heap.alloc(bytes).unwrap_or_else(|| {
            grow(&mut heap, next, bytes);
            next += Heap::wants(bytes).unwrap()[0];
            heap.alloc(bytes).unwrap()
        });
        live.push(mem);

        if live.len() > 200 {
            heap.free(live.swap_remove(random % 200));
        }
    }

    live.sort_unstable_by_key(|m| m.addr);
    assert!(live.is_sorted_by(|a, b| a.addr + a.bytes as u64 <= b.addr));
    assert!(live.iter().all(|m| m.addr.is_multiple_of(ALIGN)));

    let blocks = heap.blocks().count();
    let gone = heap.release().len();
    live.into_iter().for_each(|m| heap.free(m));
    assert_eq!(gone + heap.release().len(), blocks);
}
