//! Types, packed into four bytes.

use std::fmt;

use crate::half::{narrow, widen};

/// The largest number of dimensions of a tile.
pub const MAX_RANK: usize = 4;

/// The memory a pointer points to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Space {
    /// Buffers of the device, visible to every grid point.
    Global,
    /// Memory of one group.
    Shared,
    /// Memory of one thread.
    Private,
}

/// The type of one element.
///
/// Codes 1 to 64 are integers of that many bits, so the width is the code. Then
/// come the floating-point types from 65 on, and one pointer for each [`Space`]
/// from 72 on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Scalar(u8);

impl Scalar {
    /// No value.
    pub const VOID: Self = Self(0);
    /// A Boolean, which is an integer of one bit.
    pub const BOOL: Self = Self(1);
    /// An integer of 8 bits.
    pub const I8: Self = Self(8);
    /// An integer of 16 bits.
    pub const I16: Self = Self(16);
    /// An integer of 32 bits.
    pub const I32: Self = Self(32);
    /// An integer of 64 bits.
    pub const I64: Self = Self(64);
    /// IEEE half precision.
    pub const F16: Self = Self(65);
    /// The upper half of single precision.
    pub const BF16: Self = Self(66);
    /// Single precision.
    pub const F32: Self = Self(67);
    /// Double precision.
    pub const F64: Self = Self(68);

    /// Returns the integer type of `bits` bits, from 1 to 64.
    pub const fn int(bits: u32) -> Self {
        assert!(bits >= 1 && bits <= 64, "integers have 1 to 64 bits");

        Self(bits as u8)
    }

    /// Returns the pointer type of a memory space.
    pub const fn ptr(space: Space) -> Self {
        Self(72 + space as u8)
    }

    /// Returns the code of the type, which fits [`Inst::sub`](crate::Inst::sub).
    pub const fn code(self) -> u8 {
        self.0
    }

    /// Returns the type with a code that [`code`](Self::code) gave.
    pub const fn from_code(code: u8) -> Self {
        Self(code)
    }

    /// Returns whether this is an integer or Boolean.
    pub const fn is_int(self) -> bool {
        self.0 >= 1 && self.0 <= 64
    }

    /// Returns whether this is a floating-point type.
    pub const fn is_float(self) -> bool {
        self.0 >= 65 && self.0 <= 68
    }

    /// Returns the space, if this is a pointer.
    pub const fn space(self) -> Option<Space> {
        match self.0 {
            72 => Some(Space::Global),
            73 => Some(Space::Shared),
            74 => Some(Space::Private),
            _ => None,
        }
    }

    /// Returns the width, which is also the distance of elements in memory.
    pub const fn bits(self) -> u32 {
        match self.0 {
            0..=64 => self.0 as u32,
            65 | 66 => 16,
            67 => 32,
            _ => 64,
        }
    }

    /// Returns the bits of a value that has every bit set.
    pub const fn mask(self) -> u64 {
        match self.bits() {
            0 => 0,
            n => u64::MAX >> (64 - n),
        }
    }

    /// Returns the bits of an integer as a number with sign.
    ///
    /// ```
    /// # use yo_yl::Scalar;
    /// assert_eq!(Scalar::I8.signed(0xFF), -1);
    /// ```
    pub const fn signed(self, bits: u64) -> i64 {
        let shift = 64 - self.bits();

        (bits as i64) << shift >> shift
    }

    /// Returns the floating-point number with the given bits, exactly.
    ///
    /// ```
    /// # use yo_yl::Scalar;
    /// assert_eq!(Scalar::F16.real(0x3C00), 1.0);
    /// ```
    pub fn real(self, bits: u64) -> f64 {
        match self {
            Self::F16 => widen(bits as u16),
            Self::BF16 => f64::from(f32::from_bits((bits as u32) << 16)),
            Self::F32 => f64::from(f32::from_bits(bits as u32)),
            _ => f64::from_bits(bits),
        }
    }

    /// Returns the bits of the number of this floating-point type that is nearest to
    /// `v`, and even if there are two.
    ///
    /// ```
    /// # use yo_yl::Scalar;
    /// assert_eq!(Scalar::BF16.round(1.0), 0x3F80);
    /// ```
    pub fn round(self, v: f64) -> u64 {
        match self {
            Self::F16 => narrow(v, 5, 10),
            Self::BF16 => narrow(v, 8, 7),
            Self::F32 => u64::from((v as f32).to_bits()),
            _ => v.to_bits(),
        }
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            0 => f.write_str("void"),
            65 => f.write_str("f16"),
            66 => f.write_str("bf16"),
            67 => f.write_str("f32"),
            68 => f.write_str("f64"),
            72 => f.write_str("ptr"),
            73 => f.write_str("ptr.shared"),
            74 => f.write_str("ptr.private"),
            n => write!(f, "i{n}"),
        }
    }
}

impl fmt::Debug for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// The type of a value: a scalar, a vector of lanes, or a tile.
///
/// The bits are, from the lowest: 8 for the element, 8 for the lanes, and 16 for the
/// index of a tile shape in the [`Func`](crate::Func).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ty(u32);

impl Ty {
    /// No value.
    pub const VOID: Self = Self::scalar(Scalar::VOID);
    /// A Boolean.
    pub const BOOL: Self = Self::scalar(Scalar::BOOL);
    /// An integer of 32 bits.
    pub const I32: Self = Self::scalar(Scalar::I32);
    /// An integer of 64 bits.
    pub const I64: Self = Self::scalar(Scalar::I64);
    /// Single precision.
    pub const F32: Self = Self::scalar(Scalar::F32);

    /// Returns the type of a single element.
    pub const fn scalar(elem: Scalar) -> Self {
        Self(elem.0 as u32 | 1 << 8)
    }

    /// Returns a vector of 1 to 127 lanes. One lane is a scalar.
    pub const fn vector(elem: Scalar, lanes: u32) -> Self {
        assert!(lanes >= 1 && lanes <= 127, "vectors have 1 to 127 lanes");

        Self(elem.0 as u32 | lanes << 8)
    }

    /// Returns a tile with the shape of an index that the function gave.
    pub const fn tile(elem: Scalar, shape: u16) -> Self {
        Self(Self::scalar(elem).0 | (shape as u32) << 16)
    }

    /// Returns the type of the elements.
    pub const fn elem(self) -> Scalar {
        Scalar(self.0 as u8)
    }

    /// Returns the number of lanes, which is 1 for scalars and tiles.
    pub const fn lanes(self) -> u32 {
        self.0 >> 8 & 0xFF
    }

    /// Returns the index of the shape, which is 0 for anything but a tile.
    pub const fn shape(self) -> u16 {
        (self.0 >> 16) as u16
    }

    /// Returns whether this is a tile.
    pub const fn is_tile(self) -> bool {
        self.shape() != 0
    }

    /// Returns whether this is a vector.
    pub const fn is_vector(self) -> bool {
        self.lanes() > 1
    }

    /// Returns whether this is neither a vector nor a tile.
    pub const fn is_scalar(self) -> bool {
        !self.is_tile() && !self.is_vector()
    }

    /// Returns the same lanes or shape with other elements.
    pub const fn with(self, elem: Scalar) -> Self {
        Self(self.0 & !0xFF | elem.0 as u32)
    }

    /// Returns whether both types have the same lanes or shape.
    pub(crate) const fn fits(self, other: Self) -> bool {
        self.0 >> 8 == other.0 >> 8
    }
}

impl fmt::Debug for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let elem = self.elem();

        match (self.shape(), self.lanes()) {
            (0, 1) => write!(f, "{elem}"),
            (0, n) => write!(f, "<{n} x {elem}>"),
            (s, _) => write!(f, "tile#{s}<{elem}>"),
        }
    }
}

/// The extents of a tile, outermost first.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Shape {
    rank: u8,

    /// The extents. Those from `rank` on are 0.
    dims: [u32; MAX_RANK],
}

impl Shape {
    /// Returns a shape of 1 to 4 positive dimensions, or `None`.
    pub fn new(dims: &[u32]) -> Option<Self> {
        let len = dims.iter().try_fold(1u32, |n, &d| n.checked_mul(d))?;

        if dims.is_empty() || dims.len() > MAX_RANK || len == 0 {
            return None;
        }

        let mut out = Self {
            rank: dims.len() as u8,
            dims: [0; MAX_RANK],
        };
        out.dims[..dims.len()].copy_from_slice(dims);

        Some(out)
    }

    /// Returns the extents.
    pub fn dims(&self) -> &[u32] {
        &self.dims[..self.rank as usize]
    }

    /// Returns the number of elements.
    pub fn len(&self) -> u32 {
        self.dims().iter().product()
    }

    /// Returns whether there are no elements, which no valid shape allows.
    pub fn is_empty(&self) -> bool {
        self.rank == 0
    }

    /// Returns the common shape under the broadcasting rules of NumPy.
    pub fn broadcast(&self, other: &Self) -> Option<Self> {
        let rank = self.dims().len().max(other.dims().len());

        // Missing outer dimensions count as extent 1.
        let extent = |s: &Self, k: usize| {
            let skip = rank - s.dims().len();

            if k < skip { 1 } else { s.dims[k - skip] }
        };

        let mut dims = [0; MAX_RANK];

        for (k, d) in dims[..rank].iter_mut().enumerate() {
            *d = match (extent(self, k), extent(other, k)) {
                (a, b) if a == b => a,
                (1, b) => b,
                (a, 1) => a,
                _ => return None,
            };
        }

        Self::new(&dims[..rank])
    }

    /// Returns the distance in elements between neighbors of each dimension.
    pub fn strides(&self) -> [u32; MAX_RANK] {
        let mut out = [0; MAX_RANK];
        let mut n = 1;

        for (k, &d) in self.dims().iter().enumerate().rev() {
            out[k] = n;
            n *= d;
        }

        out
    }

    /// For each dimension of `self`, returns the stride to read an operand of
    /// shape `from` that is broadcast to `self`. Repeated dimensions have 0.
    pub fn strides_from(&self, from: &Self) -> [u32; MAX_RANK] {
        let skip = self.dims().len() - from.dims().len();
        let inner = from.strides();

        let mut out = [0; MAX_RANK];

        for (k, &d) in from.dims().iter().enumerate() {
            out[k + skip] = if d == 1 { 0 } else { inner[k] };
        }

        out
    }
}
