//! What is known about an element.

use yo_yl::Scalar;

use crate::Real;

/// What is known about every element of a value.
///
/// For integers these are bits and both ranges, each kept as tight as the others
/// allow. For floating-point numbers it is the set of classes they may be in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fact {
    /// The type of the element.
    pub elem: Scalar,

    /// The classes of a floating-point number.
    pub real: Real,

    /// Bits that are certainly zero.
    pub zero: u64,

    /// Bits that are certainly one.
    pub one: u64,

    /// The least value without sign.
    pub min: u64,

    /// The greatest value without sign.
    pub max: u64,

    /// The least value with sign.
    pub smin: i64,

    /// The greatest value with sign.
    pub smax: i64,
}

impl Fact {
    /// Returns that nothing is known.
    pub fn any(elem: Scalar) -> Self {
        let mask = elem.mask();

        Self {
            elem,
            real: Real::ANY,
            zero: 0,
            one: 0,
            min: 0,
            max: mask,
            smin: !(mask >> 1) as i64,
            smax: (mask >> 1) as i64,
        }
    }

    /// Returns that the value is a constant.
    pub fn exact(elem: Scalar, bits: u64) -> Self {
        let bits = bits & elem.mask();
        let mut out = Self::any(elem);

        if elem.is_float() {
            out.real = Real::of(elem, bits);
            return out;
        }

        // Every part is known, so there is nothing to tighten.
        (out.zero, out.one) = (!bits & elem.mask(), bits);
        (out.min, out.max) = (bits, bits);
        out.smin = out.extend(bits);
        out.smax = out.smin;

        out
    }

    /// Returns that a Boolean has a value, if there is one.
    pub fn truth(v: Option<bool>) -> Self {
        match v {
            Some(v) => Self::exact(Scalar::BOOL, u64::from(v)),
            None => Self::any(Scalar::BOOL),
        }
    }

    /// Returns that an integer lies between two values without sign.
    pub fn range(elem: Scalar, min: u64, max: u64) -> Self {
        let mut out = Self::any(elem);
        (out.min, out.max) = (min, max.min(elem.mask()));

        out.tighten()
    }

    /// Returns that an integer lies between two values with sign.
    pub fn srange(elem: Scalar, min: i64, max: i64) -> Self {
        let mut out = Self::any(elem);
        (out.smin, out.smax) = (min.max(out.smin), max.min(out.smax));

        out.tighten()
    }

    /// Returns that certain bits of an integer are zero, and others one.
    pub fn bits(elem: Scalar, zero: u64, one: u64) -> Self {
        let mut out = Self::any(elem);
        (out.zero, out.one) = (zero & elem.mask(), one & elem.mask());

        out.tighten()
    }

    /// Returns the value of an integer, if it is known.
    pub fn known(&self) -> Option<u64> {
        (self.elem.is_int() && self.min == self.max).then_some(self.min)
    }

    /// Returns whether this contradicts itself. No execution gets here.
    pub fn is_empty(&self) -> bool {
        self.min > self.max || self.smin > self.smax || self.zero & self.one != 0
    }

    /// Returns whether a value agrees with this.
    pub fn admits(&self, bits: u64) -> bool {
        if self.elem.is_float() {
            return self.real.join(Real::of(self.elem, bits)) == self.real;
        }

        bits & self.zero == 0
            && !bits & self.one == 0
            && (self.min..=self.max).contains(&bits)
            && (self.smin..=self.smax).contains(&self.extend(bits))
    }

    /// Returns what holds in either case.
    pub fn join(&self, other: &Self) -> Self {
        Self {
            elem: self.elem,
            real: self.real.join(other.real),
            zero: self.zero & other.zero,
            one: self.one & other.one,
            min: self.min.min(other.min),
            max: self.max.max(other.max),
            smin: self.smin.min(other.smin),
            smax: self.smax.max(other.smax),
        }
    }

    /// Returns what both together tell.
    pub fn meet(&self, other: &Self) -> Self {
        let out = Self {
            elem: self.elem,
            real: self.real.meet(other.real),
            zero: self.zero | other.zero,
            one: self.one | other.one,
            min: self.min.max(other.min),
            max: self.max.min(other.max),
            smin: self.smin.max(other.smin),
            smax: self.smax.min(other.smax),
        };

        // A contradiction means that the code never runs. Any answer is right
        // there, but later steps are simpler if facts stay consistent.
        if out.is_empty() { *self } else { out.tighten() }
    }

    /// Returns whether an integer is certainly not negative.
    pub(crate) fn is_nonneg(&self) -> bool {
        self.smin >= 0
    }

    /// Returns how many of the lowest bits are certainly zero.
    pub fn trailing(&self) -> u32 {
        self.zero.trailing_ones().min(self.elem.bits())
    }

    /// Returns the value with sign that has the given bits.
    fn extend(&self, bits: u64) -> i64 {
        let shift = 64 - self.elem.bits();

        (bits as i64) << shift >> shift
    }

    /// Derives each part from the others.
    pub(crate) fn tighten(mut self) -> Self {
        if !self.elem.is_int() || self.is_empty() {
            return self;
        }

        let mask = self.elem.mask();
        let sign = 1 << (self.elem.bits() - 1);

        // Two rounds settle everything that one part tells the others.
        for _ in 0..2 {
            self.min = self.min.max(self.one);
            self.max = self.max.min(!self.zero & mask);

            // If the sign is known, both orders agree.
            if self.min & sign == self.max & sign {
                self.smin = self.smin.max(self.extend(self.min));
                self.smax = self.smax.min(self.extend(self.max));
            }

            if (self.smin < 0) == (self.smax < 0) {
                self.min = self.min.max(self.smin as u64 & mask);
                self.max = self.max.min(self.smax as u64 & mask);
            }

            if self.is_empty() {
                return self;
            }

            // The bits above the first difference of the bounds are common.
            let same = match self.min ^ self.max {
                0 => mask,
                d => !(u64::MAX >> d.leading_zeros()) & mask,
            };

            self.one |= self.min & same;
            self.zero |= !self.min & same;
        }

        self
    }
}
