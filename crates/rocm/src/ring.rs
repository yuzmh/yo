//! Memory of the host that copies go through.
//!
//! The card copies fastest from and to memory that the system cannot move. A [`Ring`] is a
//! row of such pieces that are used in turns: while the card copies one, the host fills or
//! empties another. An event behind the last copy of a piece tells when it is free again.

use std::ptr;

use yo_device::Result;

use crate::hip::{Event, Hip, Stream};

/// The bytes of a piece. Large copies take one after another.
pub(crate) const PIECE: usize = 2 << 20;

/// The number of pieces.
const COUNT: usize = 4;

/// The alignment of copies in a piece.
const ALIGN: usize = 64;

struct Piece {
    event: Event,

    /// Whether the event was recorded and nobody has waited for it yet.
    busy: bool,
}

/// Pieces of memory for one direction.
pub(crate) struct Ring {
    host: *mut u8,
    pieces: Vec<Piece>,

    /// The piece in use, and the bytes of it that are taken.
    now: usize,
    used: usize,
}

// SAFETY: the memory and the events belong to no thread.
unsafe impl Send for Ring {}

impl Ring {
    /// Reserves the memory on the current device.
    pub fn new(hip: &Hip) -> Result<Self> {
        let mut host = ptr::null_mut();
        // SAFETY: the pointer can be written.
        hip.check("no memory for copies", unsafe {
            (hip.fns.hipHostMalloc)(&mut host, PIECE * COUNT, 0)
        })?;

        let mut ring = Self {
            host: host.cast(),
            pieces: Vec::with_capacity(COUNT),
            now: 0,
            used: 0,
        };

        for _ in 0..COUNT {
            match hip.event() {
                Ok(event) => ring.pieces.push(Piece { event, busy: false }),

                Err(e) => {
                    ring.destroy(hip);
                    return Err(e);
                }
            }
        }

        Ok(ring)
    }

    /// Takes room for a copy of up to `want` bytes, and returns where it is and how much.
    ///
    /// The room is free until the next call after the copy was put into the stream. This
    /// waits for the card if it still uses all pieces.
    pub fn room(&mut self, hip: &Hip, stream: Stream, want: usize) -> Result<(*mut u8, usize)> {
        if self.used >= PIECE {
            self.turn(hip, stream)?;
        }

        self.wait(hip, self.now)?;

        let len = want.min(PIECE - self.used);
        // SAFETY: the offset is within the memory.
        let at = unsafe { self.host.add(self.now * PIECE + self.used) };
        self.used += len.next_multiple_of(ALIGN);

        Ok((at, len))
    }

    /// Ends the piece in use, behind the copies in the stream, and returns its number for
    /// [`wait`](Self::wait).
    pub fn turn(&mut self, hip: &Hip, stream: Stream) -> Result<usize> {
        let piece = &mut self.pieces[self.now];
        // SAFETY: both live as long as the card.
        hip.check("cannot mark the end of a copy", unsafe {
            (hip.fns.hipEventRecord)(piece.event, stream)
        })?;
        piece.busy = true;

        let old = self.now;
        self.now = (old + 1) % COUNT;
        self.used = 0;

        Ok(old)
    }

    /// Waits until the card does not use a piece any more.
    pub fn wait(&mut self, hip: &Hip, piece: usize) -> Result<()> {
        let piece = &mut self.pieces[piece];

        if piece.busy {
            // SAFETY: the event lives as long as the card.
            hip.check("a copy or an earlier launch failed", unsafe {
                (hip.fns.hipEventSynchronize)(piece.event)
            })?;
            piece.busy = false;
        }

        Ok(())
    }

    /// Gives everything back. The card must not use it any more.
    pub fn destroy(&mut self, hip: &Hip) {
        for piece in self.pieces.drain(..) {
            // SAFETY: the event exists, and nobody uses it after this.
            unsafe { (hip.fns.hipEventDestroy)(piece.event) };
        }

        // SAFETY: the memory comes from HIP, and nobody uses it after this.
        unsafe { (hip.fns.hipHostFree)(self.host.cast()) };
        self.host = ptr::null_mut();
    }
}

/// The number of pieces that a read has under way at once.
pub(crate) const AHEAD: usize = COUNT - 1;
