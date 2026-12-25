//! From grid points to the threads of a launch.

use crate::unit::Group;

/// The words after the parameters: the extents of the grid, and those of a block.
pub(crate) const EXTRA: usize = 3;

/// Returns the grid and the block as they lie behind the parameters.
pub(crate) fn tail(grid: [u32; 3], block: [u32; 3]) -> [u64; EXTRA] {
    let half = |k: usize| if k < 3 { grid[k] } else { block[k - 3] };

    // The lower half of a word comes first in memory.
    [0, 2, 4].map(|k| u64::from(half(k)) | u64::from(half(k + 1)) << 32)
}

/// Chooses the blocks of a launch: how many there are, and the threads of each. `None` if
/// there are too many threads to count.
///
/// Where each grid point takes one thread, blocks are as large as they may be, but as equal
/// as possible, so that few threads are past the grid. Rows that need several blocks fill
/// whole subgroups of `wave` threads.
pub(crate) fn divide(grid: [u32; 3], group: Group, wave: u32) -> Option<([u32; 3], [u32; 3])> {
    let block = match group {
        Group::Fixed(n) => {
            grid[0].checked_mul(n)?;
            return Some((grid, [n, 1, 1]));
        }

        Group::Free(most) => {
            let mut room = most.max(1);

            grid.map(|n| {
                let count = n.div_ceil(room);
                let mut size = n.div_ceil(count);

                if count > 1 && room == most {
                    size = size.next_multiple_of(wave).min(room);
                }

                room /= size;

                size
            })
        }
    };

    let blocks = [0, 1, 2].map(|k| grid[k].div_ceil(block[k]));
    for (n, size) in blocks.iter().zip(block) {
        n.checked_mul(size)?;
    }

    Some((blocks, block))
}
