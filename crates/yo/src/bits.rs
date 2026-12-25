//! Elements as bytes of the host, with those of less than a byte packed.

/// Writes elements of 1 to 64 bits one after another, from the least bit on.
pub fn pack(items: impl Iterator<Item = u64>, bits: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(items.size_hint().0 * bits as usize / 8 + 1);

    if bits >= 8 {
        for v in items {
            out.extend_from_slice(&v.to_le_bytes()[..bits as usize / 8]);
        }

        return out;
    }

    let mut used = 8;
    for v in items {
        if used == 8 {
            out.push(0);
            used = 0;
        }

        if let Some(last) = out.last_mut() {
            *last |= (v as u8) << used;
        }
        used += bits;
    }

    out
}

/// Returns elements that [`pack`] wrote. The rest of the last byte gives more.
pub fn unpack(bytes: &[u8], bits: u32) -> impl Iterator<Item = u64> + '_ {
    let size = (bits as usize / 8).max(1);
    let each = 8 / bits.min(8);

    bytes.chunks_exact(size).flat_map(move |chunk| {
        let mut word = [0; 8];
        word[..size].copy_from_slice(chunk);
        let word = u64::from_le_bytes(word);
        let mask = u64::MAX >> (64 - bits);

        (0..each).map(move |k| word >> (k * bits) & mask)
    })
}
