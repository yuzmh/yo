//! How launches divide a grid.

#[path = "../src/grid.rs"]
mod grid;
#[allow(dead_code, reason = "only the groups are used")]
#[path = "../src/unit.rs"]
mod unit;

use grid::{EXTRA, divide, tail};
use unit::Group;

/// Checks that blocks cover the grid with at most `waste` threads for each point.
fn covers(grid: [u32; 3], most: u32, waste: f64) {
    let (blocks, block) = divide(grid, Group::Free(most), 32).unwrap();
    assert!(block.iter().product::<u32>() <= most, "{grid:?} {block:?}");

    let total = |n: [u32; 3]| n.iter().map(|&n| f64::from(n)).product::<f64>();
    for k in 0..3 {
        assert!(blocks[k] * block[k] >= grid[k]);
        assert!((blocks[k] - 1) * block[k] < grid[k], "a block is empty");
    }
    let threads = total(blocks) * total(block);
    assert!(
        threads <= waste * total(grid),
        "{grid:?} {blocks:?} {block:?}"
    );
}

#[test]
fn blocks_cover_the_grid() {
    for most in [64, 256, 1024] {
        covers([1, 1, 1], most, 1.0);
        covers([1 << 20, 1, 1], most, 1.0);
        covers([1920, 1080, 1], most, 1.1);
        covers([300, 1000, 1], most, 1.1);
        covers([1, 1000, 7], most, 1.1);
        covers([5, 5, 5], most, 1.5);
        covers([i32::MAX as u32, 1, 1], most, 1.1);

        for n in 1..3000 {
            covers([n, 1, 1], most, 2.0);
        }
    }
}

#[test]
fn blocks_are_as_the_kernel_asks() {
    let free = |grid| divide(grid, Group::Free(256), 32).unwrap();
    assert_eq!(free([4096, 4, 1]), ([16, 4, 1], [256, 1, 1]));
    assert_eq!(free([16, 64, 2]), ([1, 4, 2], [16, 16, 1]));
    assert_eq!(free([300, 1, 1]), ([2, 1, 1], [160, 1, 1]));
    assert_eq!(free([4, 4, 100]), ([1, 1, 7], [4, 4, 15]));

    let fixed = |grid| divide(grid, Group::Fixed(64), 32);
    assert_eq!(fixed([10, 20, 30]), Some(([10, 20, 30], [64, 1, 1])));
    assert_eq!(fixed([1 << 26, 1, 1]), None);
    assert_eq!(divide([u32::MAX, 1, 1], Group::Free(256), 32), None);
}

#[test]
fn the_grid_lies_behind_the_parameters() {
    let words = tail([1, 2, 3], [4, 5, 6]);
    assert_eq!(words.len(), EXTRA);

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let halves: Vec<u32> = (bytes.chunks(4))
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();

    assert_eq!(halves, [1, 2, 3, 4, 5, 6]);
}
