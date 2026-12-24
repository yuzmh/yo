//! Which accesses to memory wait for each other.
//!
//! The parts of a tile run in any order, and so do the threads of a group between two
//! barriers. Two accesses need an order if they may lead to the same element from
//! different parts, and one of them writes it. [`Wait`] notes what the threads did since
//! the last barrier, so that the pass adds one only where a new access needs it.
//!
//! A loop adds two questions. Whether its first accesses wait for those before it is
//! answered with a barrier before the loop, and whether they wait for the end of the
//! last iteration with one at the end of its body.

use yo_ana::{Alias, alias};
use yo_yl::{Func, Op, Scalar, Val};

/// What an access does to an element.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum How {
    Read,

    Write,

    /// Combines it with an atomic operation, and does not need the old element. The order
    /// of several makes no difference.
    Blend(Op),
}

/// Accesses of all parts to the memory behind one pointer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Touch {
    /// The pointer in the new kernel.
    pub(crate) ptr: Val,

    /// The tile of indices, if no two parts share an element of it. Another access with
    /// this index stays within each part.
    pub(crate) own: Option<Val>,

    /// The type of the elements, which an index counts.
    pub(crate) elem: Scalar,

    pub(crate) how: How,
}

impl Touch {
    /// Returns whether another part may touch the same element, so that both need an
    /// order. `f` has the pointers.
    pub(crate) fn meets(&self, other: &Self, f: &Func) -> bool {
        if self.how == other.how && self.how != How::Write {
            return false;
        }

        match alias(f, self.ptr, other.ptr) {
            Alias::No => false,
            Alias::Must => {
                let same = self.own == other.own && self.elem.bits() == other.elem.bits();

                self.own.is_none() || !same
            }

            Alias::May => true,
        }
    }
}

/// What the threads of a group did in a block.
#[derive(Clone, Default, Debug)]
pub(crate) struct Wait {
    /// The accesses since the last barrier.
    open: Vec<Touch>,

    /// The accesses before the first barrier that certainly runs.
    lead: Vec<Touch>,

    /// Whether there was such a barrier.
    sealed: bool,
}

impl Wait {
    /// Notes an access.
    pub(crate) fn add(&mut self, touch: Touch) {
        insert(&mut self.open, touch);

        if !self.sealed {
            insert(&mut self.lead, touch);
        }
    }

    /// Notes a barrier.
    pub(crate) fn seal(&mut self) {
        self.open.clear();
        self.sealed = true;
    }

    /// Returns whether an access has to wait for a barrier.
    pub(crate) fn needs(&self, touch: &Touch, f: &Func) -> bool {
        self.open.iter().any(|t| t.meets(touch, f))
    }

    /// Returns whether the first accesses of a loop body wait for what was before.
    pub(crate) fn needs_before(&self, body: &Self, f: &Func) -> bool {
        body.lead.iter().any(|t| self.needs(t, f))
    }

    /// Returns whether the next iteration of this body has to wait for the last one.
    /// `varies` tells whether an index is another in each iteration.
    pub(crate) fn needs_again(&self, f: &Func, varies: impl Fn(Val) -> bool) -> bool {
        self.lead.iter().any(|first| {
            let first = Touch {
                own: first.own.filter(|&v| !varies(v)),
                ..*first
            };

            self.needs(&first, f)
        })
    }

    /// Goes on after a loop, which may not have run at all.
    pub(crate) fn follow(&mut self, body: &Self) {
        body.open.iter().for_each(|&t| insert(&mut self.open, t));

        if !self.sealed {
            body.lead.iter().for_each(|&t| insert(&mut self.lead, t));
        }
    }

    /// Goes on after either of two arms.
    pub(crate) fn either(mut self, other: &Self) -> Self {
        self.sealed &= other.sealed;
        other.open.iter().for_each(|&t| insert(&mut self.open, t));
        other.lead.iter().for_each(|&t| insert(&mut self.lead, t));

        self
    }
}

/// Adds an access to a list, unless it is there.
fn insert(list: &mut Vec<Touch>, touch: Touch) {
    if !list.contains(&touch) {
        list.push(touch);
    }
}
